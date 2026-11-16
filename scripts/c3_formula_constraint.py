"""Rang buoc giai ma theo cong thuc: cat bo moi token dua den mot cau truc khong the dung cong thuc.

Vi sao: do duoc rang bo sinh tao ~136 cau truc hop le moi truy van nhung chi 2/100 truy van co
cau truc dung CONG THUC. Tuc la mo hinh sinh ra phan tu o vung cong thuc sai, nen coverage@25
bang 0 khong phai vi xep hang kem ma vi khong co ung vien nao o dung khong gian dong phan.

Rang buoc nay la suy luan thuan tuy, khong phai hoc: no ap len bat ky checkpoint nao. Y tuong
la thu hep khong gian sinh tu "moi phan tu" xuong "cac dong phan cua mot cong thuc" — bai toan
nho hon nhieu, va la bai toan ma bo du doan cong thuc da giai duoc (msbuddy top-1 72,9%).

Cach lam: theo doi so nguyen tu da viet trong chuoi SMILES mot phan, va chan cac token lam
vuot qua cong thuc dich. Chi cat khi CHAC CHAN vuot — tha lot mot ung vien con hon cat nham
mot nhanh con di tiep duoc.
"""

from __future__ import annotations

import re

import numpy as np

# Token hoa hoc trong tu vung SMILES: nguyen tu, hoa tuong, vong, lien ket.
_ATOM = re.compile(r"^(\[[^\]]+\]|Cl|Br|Si|Se|[BCNOPSFIbcnops])$")
_BRACKET_ELEM = re.compile(r"^\[(?:(\d+))?([A-Z][a-z]?|se|as|te)")
_ORGANIC = {"B": "B", "C": "C", "N": "N", "O": "O", "P": "P", "S": "S", "F": "F",
            "I": "I", "b": "B", "c": "C", "n": "N", "o": "O", "p": "P", "s": "S"}
_TWO = {"Cl": "Cl", "Br": "Br", "Si": "Si", "Se": "Se"}
_SKIP = set("()=#%+-@/\\.") | set("0123456789") | set("23456789")


def parse_formula(text: str) -> dict[str, int]:
    """Doi 'C18H30N4O2' thanh {C:18, H:30, N:4, O:2}."""
    out: dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(text)):
        if el:
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def atoms_in_partial(tokens: list[str]) -> dict[str, int]:
    """Dem nguyen tu trong chuoi SMILES mot phan. Hydro khong dem (an)."""
    out: dict[str, int] = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "[":
            # gom den dau ]
            buf = ""
            while i < len(tokens) and tokens[i] != "]":
                buf += tokens[i]
                i += 1
            i += 1
            m = _BRACKET_ELEM.match("[" + buf + "]")
            if m:
                el = m.group(2)
                el = _TWO.get(el, _ORGANIC.get(el, el))
                out[el] = out.get(el, 0) + 1
            continue
        if t in _TWO:
            out[_TWO[t]] = out.get(_TWO[t], 0) + 1
        elif t in _ORGANIC:
            el = _ORGANIC[t]
            out[el] = out.get(el, 0) + 1
        i += 1
    return out


def token_allowed(token: str, used: dict[str, int], target: dict[str, int]) -> bool:
    """Token nay co dua so nguyen tu vuot qua cong thuc dich khong."""
    if token in _SKIP or token in ("<pad>", "<bos>", "<eos>"):
        return True
    if token == "[":
        return True          # xu ly o buoc sau, khi da gom dieu kien
    if token in _TWO:
        el = _TWO[token]
    elif token in _ORGANIC:
        el = _ORGANIC[token]
    else:
        return True
    return used.get(el, 0) + 1 <= target.get(el, 0)


def feasible_mask(vocab_items, used: dict[str, int], target: dict[str, int],
                  device, torch):
    """Vector bool theo tu vung: True = token duoc phep."""
    import numpy as _np
    ok = _np.ones(len(vocab_items), dtype=bool)
    for tok, idx in vocab_items:
        ok[idx] = token_allowed(tok, used, target)
    return torch.as_tensor(ok, device=device)


def is_complete(used: dict, target: dict) -> bool:
    """Da ghep du tung nguyen to theo cong thuc dich chua."""
    return all(used.get(el, 0) >= n for el, n in target.items())


def prefix_allowed_mask(sequences, itos, vocab_size):
    """Mat na [B, L, V] cho huan luyen co rang buoc.

    Voi moi vi tri t, tien to la `tokens[:t+1]` (teacher forcing dung tien to THAT), va cong
    thuc dich la thanh phan cua chinh chuoi do. Tra ve True o nhung token con dung duoc.
    Chi tinh cho cac token la NGUYEN TO; moi token khac luon duoc phep.
    """
    import numpy as _np

    B = len(sequences)
    L = max(len(s) for s in sequences)
    mask = _np.ones((B, L, vocab_size), dtype=bool)
    elem_idx = [(i, t) for t, i in itos.items() if t in _ORGANIC or t in _TWO]
    for r, seq in enumerate(sequences):
        toks = [itos.get(t, "") for t in seq]
        target = atoms_in_partial(toks)
        used: dict[str, int] = {}
        buf = ""
        in_br = False
        for t in range(min(L, len(toks))):
            # cap nhat `used` bang token t TRUOC, vi logits o vi tri t du doan token t+1
            cur = toks[t]
            if cur == "[":
                in_br, buf = True, ""
            elif cur == "]":
                m = _BRACKET_ELEM.match("[" + buf + "]")
                if m:
                    el = _TWO.get(m.group(2), _ORGANIC.get(m.group(2), m.group(2)))
                    used[el] = used.get(el, 0) + 1
                in_br = False
            elif in_br:
                buf += cur
            elif cur in _TWO:
                el = _TWO[cur]
                used[el] = used.get(el, 0) + 1
            elif cur in _ORGANIC:
                el = _ORGANIC[cur]
                used[el] = used.get(el, 0) + 1
            for tok, idx in elem_idx:
                el = _TWO.get(tok, _ORGANIC.get(tok))
                mask[r, t, idx] = used.get(el, 0) + 1 <= target.get(el, 0)
            # chi duoc ket thuc khi da ghep du cong thuc; neu khong, dung som la duong re
            # nhat de khong vi pham, va mo hinh se khong bao gio hoc cach hoan thanh.
            eos_idx = itos.get("<eos>")
            end_idx = itos.get("</s>")
            for cand in (eos_idx, end_idx):
                if cand is not None:
                    mask[r, t, cand] = is_complete(used, target)
    return mask

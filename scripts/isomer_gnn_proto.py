"""Nguyên mẫu bộ chấm ĐỒNG PHÂN bằng GNN + transformer đỉnh phổ (chạy CPU ở máy).

Mục đích: kiểm tính đúng của việc sinh mảnh và của vòng huấn luyện TRƯỚC khi tiêu GPU.
Câu hỏi duy nhất: mô hình có học được không (loss giảm VÀ trọng số đổi), và mỗi bước tốn bao lâu.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as RDM

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "kaggle/rrpack")
import rr_features_runtime as RR  # noqa: E402

ELEMS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Na", "K"]
EIDX = {e: i for i, e in enumerate(ELEMS)}
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def atom_feat(a):
    v = np.zeros(len(ELEMS) + 5, np.float32)
    v[EIDX.get(a.GetSymbol(), len(ELEMS))] = 1.0
    v[len(ELEMS) + 0] = a.GetDegree() / 4.0
    v[len(ELEMS) + 1] = float(a.GetIsAromatic())
    v[len(ELEMS) + 2] = a.GetFormalCharge() / 2.0
    v[len(ELEMS) + 3] = float(a.IsInRing())
    v[len(ELEMS) + 4] = a.GetTotalNumHs() / 4.0
    return v


def mol_pack(smi):
    """Đồ thị phân tử + danh sách mảnh cắt 1 liên kết (mặt nạ nguyên tử, khối lượng)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    x = np.stack([atom_feat(a) for a in m.GetAtoms()]).astype(np.float32)
    ei, eb = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        t = [k for k, bt in enumerate(BONDS) if b.GetBondType() == bt]
        t = t[0] if t else 0
        ei += [(i, j), (j, i)]
        eb += [t, t]
    frag_masks, frag_mass = [], []
    ring = m.GetRingInfo()
    for b in m.GetBonds():
        if ring.NumBondRings(b.GetIdx()) > 0 or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        frag = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
        try:
            groups = list(Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False))
            masks = list(Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False))
        except Exception:
            continue
        for g, mk in zip(groups, masks):
            mk = tuple(int(i) for i in mk)
            if len(mk) < 2 or len(mk) == m.GetNumAtoms():
                continue
            frag_masks.append(mk)
            try:
                # FragmentOnBonds tự thêm 1 H vào mỗi đầu bị cắt; khối lượng mảnh ion
                # không có H đó (đối chiếu RR.frag_info: 45,03 chứ không phải 46,04).
                frag_mass.append(float(RDM.CalcExactMolWt(g)) - 1.007825)
            except Exception:
                frag_mass.append(0.0)
    if not frag_masks:
        frag_masks = [tuple(range(min(3, m.GetNumAtoms())))]
        frag_mass = [float(RDM.CalcExactMolWt(m))]
    return dict(x=x, ei=np.asarray(ei, np.int64).reshape(-1, 2),
                eb=np.asarray(eb, np.int64), fm=frag_masks,
                fz=np.asarray(frag_mass, np.float32))



class ScorerBig(nn.Module):
    """Bản lớn: d=128, 3 lớp GNN có residual + LayerNorm, tương tác đỉnh-mảnh bằng
    attention nhân-tích vô hướng có cổng khối lượng, thay cho tích sigmoid cố định."""

    def __init__(self, d=128, layers=3, tol=0.35, heads=1):
        super().__init__()
        self.d, self.tol = d, tol
        nf = len(ELEMS) + 5
        self.atom = nn.Sequential(nn.Linear(nf, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.bond = nn.Embedding(4, d)
        self.msg = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(layers)])
        self.nrm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.peak = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.frag = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, d))
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def encode(self, p):
        h = self.atom(p["x"])
        src, dst = p["ei"][:, 0], p["ei"][:, 1]
        be = self.bond(p["eb"])
        for lin, nrm in zip(self.msg, self.nrm):
            m = torch.zeros_like(h).index_add_(0, dst, lin(torch.cat([h[src], h[dst], be], -1)))
            h = nrm(h + F.gelu(m))
        dev = h.device
        fidx, aidx = [], []
        for fi, mk in enumerate(p["fm"]):
            for a in mk:
                fidx.append(fi); aidx.append(a)
        fidx = torch.tensor(fidx, dtype=torch.long, device=dev)
        aidx = torch.tensor(aidx, dtype=torch.long, device=dev)
        acc = torch.zeros((len(p["fm"]), self.d), device=dev).index_add_(0, fidx, h[aidx])
        cnt = torch.zeros(len(p["fm"]), device=dev).index_add_(0, fidx, torch.ones(len(aidx), device=dev))
        fv = acc / cnt.clamp(min=1.0).unsqueeze(-1)
        return self.frag(torch.cat([fv, p["fz"].to(dev).unsqueeze(-1)], -1))

    def forward(self, p, peaks):
        fv = self.encode(p)
        pv = self.peak(peaks)
        dm = peaks[:, 0].unsqueeze(1) - p["fz"].to(fv.device).unsqueeze(0)
        gate = torch.exp(-(dm / self.tol) ** 2)
        sim = (self.q(pv) @ self.k(fv).t()) / (self.d ** 0.5)
        att = gate * torch.softmax(sim, dim=1)
        att = att / (att.sum(1, keepdim=True) + 1e-6)
        ctx = att @ fv
        gmax = gate.max(dim=1).values.unsqueeze(-1)
        per_peak = torch.sigmoid(self.head(torch.cat([pv, ctx, gmax * pv], -1)).squeeze(-1))
        expl = (peaks[:, 1] * per_peak).sum()
        unexp = (peaks[:, 1] * (1.0 - gmax.squeeze(-1).clamp(0.0, 1.0))).sum()
        return expl - 0.5 * unexp

def to_torch(p):
    return dict(x=torch.from_numpy(p["x"]), ei=torch.from_numpy(p["ei"]),
                eb=torch.from_numpy(p["eb"]), fm=p["fm"], fz=torch.from_numpy(p["fz"]))


class Scorer(nn.Module):
    """Điểm = tổng trên các đỉnh phổ của max trên các mảnh (khớp khối lượng × tương đồng học)."""

    def __init__(self, d=64, tol=0.35):
        super().__init__()
        self.d = d
        self.tol = tol
        self.atom = nn.Linear(len(ELEMS) + 5, d)
        self.bond = nn.Embedding(4, d)
        self.gnn = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(2)])
        self.peak = nn.Sequential(nn.Linear(3, d), nn.Tanh(), nn.Linear(d, d))
        self.frag = nn.Linear(d + 1, d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Linear(d, 1))

    def encode(self, p):
        h = self.atom(p["x"])
        src, dst = p["ei"][:, 0], p["ei"][:, 1]
        for lin in self.gnn:
            msg = torch.zeros_like(h).index_add_(0, dst, lin(torch.cat([h[src], h[dst]], -1)))
            h = F.relu(h + msg)
        # mỗi mảnh = trung bình embedding nguyên tử của nó + khối lượng
        fm = torch.zeros((len(p["fm"]),), dtype=torch.long)
        fidx, aidx = [], []
        for fi, mk in enumerate(p["fm"]):
            for a in mk:
                fidx.append(fi)
                aidx.append(a)
        dev = h.device                       # CPU-only thì vô hại, nhưng trên GPU mà để CPU là nổ
        fidx = torch.tensor(fidx, dtype=torch.long, device=dev)
        aidx = torch.tensor(aidx, dtype=torch.long, device=dev)
        acc = torch.zeros((len(p["fm"]), self.d), device=dev).index_add_(0, fidx, h[aidx])
        cnt = torch.zeros(len(p["fm"]), device=dev).index_add_(0, fidx, torch.ones(len(aidx), device=dev))
        fv = acc / cnt.clamp(min=1.0).unsqueeze(-1)
        return self.frag(torch.cat([fv, p["fz"].to(dev).unsqueeze(-1)], -1))

    def forward(self, p, peaks):
        """peaks: (P,3) gồm mz, cường độ đã chuẩn hoá, |mz - precursor|/500."""
        fv = self.encode(p)                       # (F,d)
        pv = self.peak(peaks)                     # (P,d)
        dm = peaks[:, 0].unsqueeze(1) - p["fz"].unsqueeze(0)
        gate = torch.exp(-(dm / self.tol) ** 2)                      # (P,F) khớp khối lượng
        sim = torch.sigmoid((pv.unsqueeze(1) * fv.unsqueeze(0)).sum(-1))
        att = gate * sim                                             # (P,F)
        w = att / (att.sum(1, keepdim=True) + 1e-6)
        ctx = w @ fv                                                 # (P,d) ngữ cảnh mảnh
        per_peak = torch.sigmoid(self.head(torch.cat([pv, ctx], -1)).squeeze(-1))
        expl = (peaks[:, 1] * per_peak).sum()
        unexp = (peaks[:, 1] * (1.0 - att.max(dim=1).values.clamp(0.0, 1.0))).sum()
        return expl - 0.5 * unexp


def batch_loss(model, groups):
    """groups: list of (peaks_tensor, [pack...], label_index)."""
    out, lab = [], []
    for peaks, packs, y in groups:
        out.append(torch.stack([model(to_torch(p), peaks) for p in packs]))
        lab.append(y)
    return F.cross_entropy(torch.stack(out), torch.tensor(lab)), torch.stack(out)


def check_fragments():
    smi = "CCOc1ccccc1"
    p = mol_pack(smi)
    ref = sorted(np.round(np.asarray(RR.frag_info(smi)[0], float), 2))
    ours = sorted(np.round(p["fz"], 2))
    print(f"mảnh tham chiếu {ref[:8]}")
    print(f"mảnh của ta   {ours[:8]}")
    common = set(ref) & set(ours)
    print(f"trùng {len(common)}/{len(ref)}")


if __name__ == "__main__":
    check_fragments()
    torch.manual_seed(0)
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
            "C1=CC=C(C=C1)C=O", "CCCCOC(=O)c1ccccc1O"]
    packs = [mol_pack(s) for s in smis]
    peaks = torch.tensor([[43.02, 0.9, 0.1], [77.04, 0.6, 0.3], [105.03, 0.4, 0.5],
                          [121.03, 0.7, 0.6], [163.04, 0.3, 0.8]], dtype=torch.float32)
    groups = [(peaks, packs, 0)]
    model = ScorerBig() if __import__("os").environ.get("BIG") else Scorer()
    snap = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.time()
    for step in range(20):
        opt.zero_grad()
        loss, _ = batch_loss(model, groups)
        loss.backward()
        opt.step()
        if step % 5 == 0:
            print(f"bước {step:2d} loss {loss.item():.4f}")
    dt = (time.time() - t0) / 20
    moved = max(float((p.detach() - snap[n]).abs().max()) for n, p in model.named_parameters())
    print(f"giây/bước (CPU, 1 nhóm 5 ứng viên): {dt*1000:.1f} ms")
    print(f"max|Δw| sau 20 bước: {moved:.3e}  -> {'TRỌNG SỐ ĐÃ ĐỔI' if moved > 1e-6 else 'KHÔNG ĐỔI — LỖI'}")

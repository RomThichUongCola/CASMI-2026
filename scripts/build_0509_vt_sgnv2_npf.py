"""Build 0.509 NIST-clean + NPF + VT (c1=1.25 + SpecGraphNet-v2 as 3rd orthogonal neural scorer)."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

VT_SGN_V2_PY = r'''"""Compact inference-only SpecGraphNet-v2 scorer for VT neural_rerank."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

_MORGAN_GEN = GetMorganGenerator(radius=2, fpSize=4096)
MAX_PEAKS = 128
PEAK_RAW_DIM = 6
META_DIM = 6
FP_DIM = 4096
MACCS_DIM = 167
DESC_DIM = 20
MOL_FEAT_DIM = FP_DIM + MACCS_DIM + DESC_DIM
ELEM_DIM = 11
ELEM_BIN_DIM = 6
ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
ADDUCT_ALIASES = {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+H-H2O]+": "[M-H2O+H]+"}
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}
_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")


def adduct_to_id(adduct):
    if not adduct:
        return 0
    s = ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip())
    return ADDUCT_TO_ID.get(s, 0)


def featurize_spectrum_compact(mzs, intensities, precursor_mz, neutral_mass, adduct, ce_ev=None, polarity=None):
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    peaks_mz_it = np.zeros((MAX_PEAKS, 2), dtype=np.float32)
    peak_len = min(n_peaks, MAX_PEAKS)
    prec = float(precursor_mz) if precursor_mz is not None and np.isfinite(precursor_mz) else 0.0
    nm = float(neutral_mass) if neutral_mass is not None and np.isfinite(neutral_mass) else prec
    if peak_len > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_idx], it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[order], it_arr[order]
        max_it = float(np.max(it_arr))
        it_norm = np.clip(it_arr / max_it, 0.0, 1.0) if max_it > 0.0 else np.zeros_like(it_arr)
        peaks_mz_it[:peak_len, 0] = mz_arr
        peaks_mz_it[:peak_len, 1] = it_norm
    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0
    pol = 1.0
    if polarity is not None:
        if isinstance(polarity, str):
            if polarity.strip().lower() in ("n", "neg", "negative", "-", "-1"):
                pol = -1.0
        elif float(polarity) < 0:
            pol = -1.0
    elif adduct and str(adduct).strip().endswith("-"):
        pol = -1.0
    meta = np.array([nm / 1000.0, prec / 1000.0, ce_val, ce_known, pol, math.log1p(n_peaks) / 6.0], dtype=np.float32)
    return {"peaks_mz_it": peaks_mz_it, "meta": meta, "adduct_id": adduct_to_id(adduct), "peak_len": peak_len}


def featurize_molecule(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        mol = None
    if mol is None:
        return None
    count_fp = _MORGAN_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    fp4096_bin = (count_fp > 0.0).astype(np.float32)
    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[:MACCS_DIM]
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        counts["H"] += atom.GetTotalNumHs()
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    dbe = nC - (nH + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0 + nN / 2.0 + 1.0
    chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    desc20 = np.array([
        Descriptors.ExactMolWt(mol) / 1000.0, Descriptors.MolLogP(mol) / 10.0, Descriptors.TPSA(mol) / 200.0,
        rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRings(mol) / 10.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0, rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
        rdMolDescriptors.CalcNumHBD(mol) / 10.0, rdMolDescriptors.CalcNumHBA(mol) / 15.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0, dbe / 20.0,
        nO / max(nC, 1), nN / max(nC, 1), 1.0 if nN > 0 else 0.0, 1.0 if counts["S"] > 0 else 0.0,
        1.0 if counts["P"] > 0 else 0.0, 1.0 if counts["F"] > 0 else 0.0,
        1.0 if counts["Cl"] > 0 else 0.0, chiral / 15.0,
    ], dtype=np.float32)
    mol_feat = np.empty(MOL_FEAT_DIM, dtype=np.float32)
    mol_feat[:FP_DIM] = np.log1p(count_fp)
    mol_feat[FP_DIM : FP_DIM + MACCS_DIM] = maccs
    mol_feat[FP_DIM + MACCS_DIM :] = desc20
    np.nan_to_num(mol_feat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return mol_feat, fp4096_bin


def expand_peaks_torch(peaks_mz_it, meta, peak_len):
    mz = peaks_mz_it[..., 0].float()
    it = peaks_mz_it[..., 1].float()
    prec = torch.clamp(meta[..., 1:2].float() * 1000.0, min=1.0)
    log101 = math.log(101.0)
    out = torch.stack([
        mz / 1000.0, torch.sqrt(torch.clamp(it, min=0.0)),
        torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101,
        (meta[..., 1:2].float() * 1000.0 - mz) / 1000.0, mz / prec, it,
    ], dim=-1)
    pos = torch.arange(MAX_PEAKS, device=out.device).view(1, 1, MAX_PEAKS)
    return torch.where((pos < peak_len.unsqueeze(-1)).unsqueeze(-1), out, torch.zeros_like(out))


class PreLNBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))


class ResMLPBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + self.drop(h)


class SpecGraphNet(nn.Module):
    def __init__(self, d_model=512, nhead=8, peak_layers=6, fusion_layers=2, mol_hidden=1024, mol_blocks=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 7.0, 16)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 64, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = nn.LayerNorm(d_model)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = nn.LayerNorm(d_model)
        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(d_model, 256), nn.GELU())
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)
        self.mol_in = nn.Sequential(nn.Linear(MOL_FEAT_DIM, mol_hidden), nn.LayerNorm(mol_hidden), nn.GELU())
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        pk = peaks.view(bs, p, PEAK_RAW_DIM)
        ang_mz = pk[..., 0:1] * self.fourier_freqs
        ang_nl = pk[..., 3:4] * self.fourier_freqs
        peak_emb = self.peak_in(torch.cat([pk, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        tok_valid = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), pos < peak_len.view(bs).unsqueeze(1)], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        h_spec = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        h_mol = self.fusion_norm(y)[:, 0, :]
        return F.normalize(self.spec_proj(h_mol.float()), dim=-1), torch.sigmoid(self.fp_head(h_mol))

    def encode_molecules(self, mol_feat):
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)


def load_sgn_v2(ckpt_path, dev):
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    net = SpecGraphNet().to(dev)
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    net.eval()
    return net


def _zs(x):
    ok = np.isfinite(x)
    out = np.full(len(x), -5.0, dtype=np.float64)
    if ok.sum() > 1:
        sd = float(x[ok].std()) or 1.0
        out[ok] = (x[ok] - float(x[ok].mean())) / sd
    return out


def score_mol_sgn_v2(net, spectra_recs, smiles_list, dev):
    if not spectra_recs or not smiles_list:
        return None
    recs = spectra_recs[:16]
    s = len(recs)
    mz_it = np.zeros((1, s, MAX_PEAKS, 2), dtype=np.float32)
    meta = np.zeros((1, s, META_DIM), dtype=np.float32)
    add_id = np.zeros((1, s), dtype=np.int64)
    plen = np.zeros((1, s), dtype=np.int64)
    sval = np.ones((1, s), dtype=bool)
    for i, (mz, it, prec, nm, add, ce, pol) in enumerate(recs):
        f = featurize_spectrum_compact(mz, it, prec, nm, add, ce_ev=ce, polarity=pol)
        mz_it[0, i] = f["peaks_mz_it"]
        meta[0, i] = f["meta"]
        add_id[0, i] = f["adduct_id"]
        plen[0, i] = f["peak_len"]

    feats, fps, okm = [], [], []
    for smi in smiles_list:
        r = featurize_molecule(smi)
        if r is None:
            feats.append(np.zeros(MOL_FEAT_DIM, dtype=np.float32))
            fps.append(np.zeros(FP_DIM, dtype=np.float32))
            okm.append(False)
        else:
            feats.append(r[0]); fps.append(r[1]); okm.append(True)
    ok_arr = np.asarray(okm, dtype=bool)
    if ok_arr.sum() < 2:
        return None

    with torch.inference_mode():
        t_mz = torch.from_numpy(mz_it).to(dev)
        t_mt = torch.from_numpy(meta).to(dev)
        t_ad = torch.from_numpy(add_id).to(dev)
        t_pl = torch.from_numpy(plen).to(dev)
        t_sv = torch.from_numpy(sval).to(dev)
        t_pk = expand_peaks_torch(t_mz, t_mt, t_pl)
        z_spec, fp_prob = net.encode_spectra(t_pk, t_mt, t_ad, t_pl, t_sv)
        z_cand = net.encode_molecules(torch.from_numpy(np.stack(feats)).to(dev))
        fp_bin = torch.from_numpy(np.stack(fps)).to(dev)
        s_cos = (z_cand @ z_spec[0]).cpu().numpy().astype(np.float64)
        inter = (fp_bin * fp_prob[0:1]).sum(dim=-1)
        s_fp = (inter / (fp_bin.sum(dim=-1) + fp_prob[0:1].sum() - inter + 1e-6)).cpu().numpy().astype(np.float64)

    s_cos[~ok_arr] = np.nan
    s_fp[~ok_arr] = np.nan
    sc = _zs(s_cos) + 0.5 * _zs(s_fp)
    sc[~ok_arr] = np.nan
    return sc
'''


def patch_vt_cell(vt_src: str) -> str:
    # 1. c1 1.5 -> 1.25 and add SGN to VT_CFG
    vt_src = vt_src.replace("'c1': 1.5", "'c1': 1.25")
    vt_src = vt_src.replace(
        "'LP': 'vt_lp_e1.npy'}",
        "'LP': 'vt_lp_e1.npy', 'SGN': ['casmi26-specgraphnet-v2/**/specgraphnet_v2_fold0.pt', 0.25]}",
    )

    # 2. Resolve SGN path in notebook cell
    anchor = "    if cfg.get('LP'):"
    assert anchor in vt_src
    vt_src = vt_src.replace(
        anchor,
        "    if cfg.get('SGN'):\n"
        "        cfg['SGN'] = [_vt_find(cfg['SGN'][0]), float(cfg['SGN'][1])]; print('[vt] sgn', cfg['SGN'], flush=True)\n"
        + anchor,
    )

    # 3. Decode _VT_FILES and patch vt_runner.py
    m = re.search(r"_VT_FILES\s*=\s*(\{.*?\})\n", vt_src, re.S)
    assert m is not None
    vt_files = eval(m.group(1))
    vt_files["vt_sgn_v2.py"] = base64.b64encode(VT_SGN_V2_PY.encode("utf-8")).decode("ascii")

    runner = base64.b64decode(vt_files["vt_runner.py"]).decode("utf-8")
    runner = runner.replace(
        "    tasks, extra, KREC = [], {}, {}",
        "    SGN_CFG = CFG.pop('SGN', None)\n    tasks, extra, KREC, SREC = [], {}, {}, {}",
    )
    runner = runner.replace(
        "            KREC[str(mid)] = recs[:64]",
        "            KREC[str(mid)] = recs[:64]\n"
        "            if SGN_CFG:\n"
        "                SREC[str(mid)] = [(s['mz'], s['it'], s['prec'], target, s['adduct'], s['ce'], s['mode']) for s in spectra]",
    )
    old_block = (
        "            tn = time.time(); nets = []\n"
        "            for path, w in NEURAL:\n"
        "                cdir = os.path.dirname(path)\n"
        "                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))\n"
        "                net = SpectrumCandidateModel(kc).to(dev)\n"
        "                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()\n"
        "                nets.append((net, kc, float(w)))"
    )
    assert old_block in runner
    runner = runner.replace(
        old_block,
        old_block
        + "\n            sgn_net, sgn_w, sgn_scored, sgn_dev, sgn_t0 = None, 0.0, 0, torch.device('cpu'), time.time()\n"
        "            if SGN_CFG:\n"
        "                try:\n"
        "                    import vt_sgn_v2 as vs2\n"
        "                    try:\n"
        "                        sgn_dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "                        sgn_net = vs2.load_sgn_v2(SGN_CFG[0], sgn_dev)\n"
        "                    except Exception:\n"
        "                        sgn_dev = torch.device('cpu')\n"
        "                        sgn_net = vs2.load_sgn_v2(SGN_CFG[0], sgn_dev)\n"
        "                    sgn_w = float(SGN_CFG[1])\n"
        "                except Exception:\n"
        "                    import traceback; traceback.print_exc()\n"
        "                    if MAXM:\n"
        "                        raise\n"
        "                    sgn_net = None",
    )
    old_wts = "                    first = d['smiles'][0]; wts = [w for _, _, w in nets]"
    assert old_wts in runner
    runner = runner.replace(
        old_wts,
        "                    first = d['smiles'][0]; wts = [w for _, _, w in nets]\n"
        "                    if sgn_net is not None and SREC.get(m) and (time.time() - sgn_t0 <= 480.0):\n"
        "                        try:\n"
        "                            sc_sgn = vs2.score_mol_sgn_v2(sgn_net, SREC[m], d['smiles'][:NEURAL_K], sgn_dev)\n"
        "                            if sc_sgn is not None:\n"
        "                                scores.append(sc_sgn); wts = wts + [sgn_w]; sgn_scored += 1\n"
        "                        except Exception:\n"
        "                            if MAXM:\n"
        "                                raise",
    )
    old_print = "print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)} scorers, {time.time()-tn:.0f}s on {dev}', flush=True)"
    assert old_print in runner
    runner = runner.replace(
        old_print,
        "print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)}+{int(sgn_net is not None)} scorers (sgn {sgn_scored} on {sgn_dev}), {time.time()-tn:.0f}s on {dev}', flush=True)",
    )
    vt_files["vt_runner.py"] = base64.b64encode(runner.encode("utf-8")).decode("ascii")

    vt_src = vt_src[: m.start(1)] + repr(vt_files) + vt_src[m.end(1) :]
    return vt_src


def main() -> None:
    base_nb = Path("kaggle/submit-0509-nistclean/enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb")
    base_meta = Path("kaggle/submit-0509-nistclean/kernel-metadata.json")
    pub_audit = json.loads(Path("artifacts/pub509_audit.json").read_text(encoding="utf-8"))
    npf_src = next(x["source"] for x in pub_audit["kozy"]["new_or_changed"] if x["idx"] == 43)

    nb = json.loads(base_nb.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # 1. Strip Cell 0 readers-only matplotlib figure for 1 MiB headroom
    assert "Figure:" in "".join(cells[0]["source"])
    cells[0]["source"] = ["# figure removed for 1 MiB notebook size limit\n"]

    # 2. Insert NPF cell right after NPX and before E180X 1.1
    e180x_idx = next(i for i, c in enumerate(cells) if "_EX_ON" in "".join(c.get("source", [])))
    npf_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in npf_src.splitlines()],
    }
    npf_cell["source"][-1] = npf_cell["source"][-1].rstrip("\n")
    cells.insert(e180x_idx, npf_cell)

    # 3. Patch VT cell
    vt_idx = next(i for i, c in enumerate(cells) if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))
    vt_patched = patch_vt_cell("".join(cells[vt_idx]["source"]))
    cells[vt_idx]["source"] = [line + "\n" for line in vt_patched.splitlines()]
    cells[vt_idx]["source"][-1] = cells[vt_idx]["source"][-1].rstrip("\n")

    for c in cells:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None

    out_dir = Path("kaggle/submit-0509-vt-sgnv2-npf")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi26-0509-vt-sgnv2-npf.ipynb"
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook too large: {len(nb_bytes)} bytes"
    out_nb.write_bytes(nb_bytes)

    meta = json.loads(base_meta.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-0509-vt-sgnv2-npf"
    meta["title"] = "CASMI26 0509 VT SGNv2 NPF"
    meta["code_file"] = out_nb.name
    if "nguynhucng/casmi26-specgraphnet-v2" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("nguynhucng/casmi26-specgraphnet-v2")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[build_0509_vt_sgnv2_npf] {out_nb} ({len(nb_bytes):,} bytes < 1 MiB) | NPF@{e180x_idx} | VT@{vt_idx}")


if __name__ == "__main__":
    main()

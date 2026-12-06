"""Build 3 orthogonal Tầng 2 submission notebooks (Slots 3, 4, 5) with SpecGraphNet-v2 & NIST-clean guarantees."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from scripts.build_0509_vt_sgnv2_npf import VT_SGN_V2_PY, patch_vt_cell


def _validate_vt_files(vt_src: str, label: str) -> None:
    m = re.search(r"_VT_FILES\s*=\s*(\{.*?\})\n", vt_src, re.S)
    assert m is not None, f"Missing _VT_FILES in {label}"
    vt_files = eval(m.group(1))
    for fname, b64 in vt_files.items():
        code = base64.b64decode(b64).decode("utf-8")
        compile(code, f"{label}:{fname}", "exec")


def _update_vt_cfg_and_rule(vt_src: str, new_rule: str, new_cfg: str, patch_pool_scale: bool = False) -> str:
    vt_src = re.sub(r"^VT_RULE\s*=.*$", new_rule, vt_src, count=1, flags=re.M)
    vt_src = re.sub(r"^VT_CFG\s*=.*$", new_cfg, vt_src, count=1, flags=re.M)

    m = re.search(r"_VT_FILES\s*=\s*(\{.*?\})\n", vt_src, re.S)
    assert m is not None
    vt_files = eval(m.group(1))
    core = base64.b64decode(vt_files["vt_core.py"]).decode("utf-8")

    # Allow CFG['K'] to override default K=50
    if "K = int(c.get('K', K))" not in core and "c = _W['cfg'] =" in core:
        core = core.replace(
            "    _W['tiers'] =",
            "    _W['K_CFG'] = int(c.get('K', K))\n    _W['tiers'] =",
        )
        core = core.replace("len(out['smiles']) >= c['K']", "len(out['smiles']) >= _W.get('K_CFG', c['K'])")

    if patch_pool_scale:
        old_tz = "        tz = [((f - d['fz_mean']) / sd if f is not None else -50.0) for f in d['tower_fz']]"
        new_tz = (
            "        if rule.get('scale') == 'pool' and d.get('pool_fz_mean') is not None:\n"
            "            _tf = [f for f in d['tower_fz'] if f is not None]\n"
            "            if len(_tf) >= 2:\n"
            "                _mu = float(d['pool_fz_mean'])\n"
            "                _sd = float((max(_tf) - _mu)) or 1.0\n"
            "                tz = [((f - _mu) / _sd if f is not None else -50.0) for f in d['tower_fz']]\n"
            "            else:\n"
            "                tz = [((f - d['fz_mean']) / sd if f is not None else -50.0) for f in d['tower_fz']]\n"
            "        else:\n"
            "            tz = [((f - d['fz_mean']) / sd if f is not None else -50.0) for f in d['tower_fz']]"
        )
        assert old_tz in core
        core = core.replace(old_tz, new_tz)

    vt_files["vt_core.py"] = base64.b64encode(core.encode("utf-8")).decode("ascii")
    vt_src = vt_src[: m.start(1)] + repr(vt_files) + vt_src[m.end(1) :]
    return vt_src


def _finalize(nb: dict, meta: dict, out_dir: Path, slug: str, title: str, nb_name: str, extra_ds: list[str] | None = None) -> Path:
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"{out_nb} too large: {len(nb_bytes):,} bytes"
    out_nb.write_bytes(nb_bytes)

    meta.pop("id_no", None)
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = nb_name
    meta["is_private"] = True
    meta["enable_gpu"] = True
    meta["enable_internet"] = False
    meta["machine_shape"] = "NvidiaTeslaT4"
    for d in extra_ds or []:
        if d not in meta["dataset_sources"]:
            meta["dataset_sources"].append(d)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return out_nb


def build_slot3_deep4() -> None:
    base_dir = Path("kaggle/submit-0509-vt-sgnv2-npf")
    nb = json.loads((base_dir / "casmi26-0509-vt-sgnv2-npf.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

    vt_idx = next(i for i, c in enumerate(nb["cells"]) if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))
    vt_src = "".join(nb["cells"][vt_idx]["source"])
    new_rule = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.25, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [2, 10], 'cmp1': True}"
    new_cfg = (
        "VT_CFG = {'BUDGET_S': 6000, 'K': 90, 'NEURAL_K': 80, 'DEVICE': 'cuda', "
        "'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], "
        "['casmi-scorer-x1full/**/final_model.pt', 0.375], "
        "['casmi26-scorer-train-v80/**/final_model.pt', 0.15]], "
        "'SGN': ['casmi26-specgraphnet-v2/**/specgraphnet_v2_fold0.pt', 0.30], "
        "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}"
    )
    vt_src = _update_vt_cfg_and_rule(vt_src, new_rule, new_cfg, patch_pool_scale=False)
    _validate_vt_files(vt_src, "slot3_deep4")
    nb["cells"][vt_idx]["source"] = [line + "\n" for line in vt_src.splitlines()]
    nb["cells"][vt_idx]["source"][-1] = nb["cells"][vt_idx]["source"][-1].rstrip("\n")

    out_nb = _finalize(nb, meta, Path("kaggle/submit-t2-deep4-sgnv2"), "nguynhucng/casmi26-t2-deep4-sgnv2", "CASMI26 T2 Deep4 SGNv2", "casmi26-t2-deep4-sgnv2.ipynb")
    print(f"[slot3] {out_nb} ({out_nb.stat().st_size:,} B < 1 MiB)")


def build_slot4_ozertuu() -> None:
    oz_dir = Path("kaggle/submit-t2-ozertuu-sgnv2")
    oz_nb_path = oz_dir / "0-509-casmi26-dual-neural-physical-isomer.ipynb"
    nb = json.loads(oz_nb_path.read_text(encoding="utf-8"))
    meta = json.loads((oz_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    deep4_meta = json.loads(Path("kaggle/submit-t2-deep4-sgnv2/kernel-metadata.json").read_text(encoding="utf-8"))

    # 1. Belt-and-suspenders NIST-clean provenance filter in ExtLib cell (scan all non-SMILES text columns)
    ext_idx = next(i for i, c in enumerate(nb["cells"]) if "EXTLIB_NIST_CLEAN" in "".join(c.get("source", [])) and "meta_df['exact_mass']" in "".join(c.get("source", [])))
    ext_src = "".join(nb["cells"][ext_idx]["source"])
    old_nist = (
        "      if globals().get('EXTLIB_NIST_CLEAN', True) and 'source_library' in meta_df.columns:\n"
        "        _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)\n"
        "        print(f'[apex-extlib] compliance (rule 750330): excluded_rows={int(_nist.sum())} matched_rows_from_excluded=0')\n"
        "        meta_df = meta_df[~_nist].copy()"
    )
    new_nist = (
        "      if globals().get('EXTLIB_NIST_CLEAN', True):\n"
        "        _nist = pd.Series(False, index=meta_df.index)\n"
        "        for _col in meta_df.columns:\n"
        "          if 'smiles' not in str(_col).lower() and (meta_df[_col].dtype == object or str(meta_df[_col].dtype).startswith(('str', 'string'))):\n"
        "            _nist = _nist | meta_df[_col].astype(str).str.contains('NIST', case=False, na=False)\n"
        "        print(f'[apex-extlib] compliance (rule 750330): excluded_rows={int(_nist.sum())} matched_rows_from_excluded=0')\n"
        "        meta_df = meta_df[~_nist].copy()"
    )
    if old_nist in ext_src:
        ext_src = ext_src.replace(old_nist, new_nist)
        nb["cells"][ext_idx]["source"] = [line + "\n" for line in ext_src.splitlines()]
        nb["cells"][ext_idx]["source"][-1] = nb["cells"][ext_idx]["source"][-1].rstrip("\n")
    else:
        assert "for _col in meta_df.columns:" in ext_src, "Unexpected ExtLib NIST block"

    # 2. Strip Tufte figure-only cells to stay comfortably under 1 MiB
    for c in nb["cells"]:
        s = "".join(c.get("source", []))
        if c.get("cell_type") == "code" and ("# ── Figure " in s or "# ── Figures " in s):
            c["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]

    # 3. Insert NPF cell right before E180X if not already present (idempotent)
    if not any("np_pathway" in "".join(c.get("source", [])) for c in nb["cells"]):
        t2_audit = json.loads(Path("artifacts/t2_audit.json").read_text(encoding="utf-8"))
        npf_src = next(x["source"] for x in t2_audit["gov_v5"]["changed"] if x["idx"] == 36)
        assert "npf_run(" in npf_src and "np_pathway" in npf_src
        e180x_idx = next(i for i, c in enumerate(nb["cells"]) if "_EX_ON" in "".join(c.get("source", [])))
        npf_cell = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in npf_src.splitlines()],
        }
        npf_cell["source"][-1] = npf_cell["source"][-1].rstrip("\n")
        nb["cells"].insert(e180x_idx, npf_cell)

    # 4. Upgrade E180X 1.0.1 -> goodpjw E180X 1.1
    goodpjw_nb = json.loads(Path("kaggle/submit-0509-nistclean/enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb").read_text(encoding="utf-8"))
    e180x_11_src = "".join(next(c for c in goodpjw_nb["cells"] if "_EX_ON" in "".join(c.get("source", [])) and "1.1" in "".join(c.get("source", [])))["source"])
    assert "pluskal_ms2" in e180x_11_src and "ex_run(" in e180x_11_src
    e180x_idx = next(i for i, c in enumerate(nb["cells"]) if "_EX_ON" in "".join(c.get("source", [])))
    nb["cells"][e180x_idx]["source"] = [line + "\n" for line in e180x_11_src.splitlines()]
    nb["cells"][e180x_idx]["source"][-1] = nb["cells"][e180x_idx]["source"][-1].rstrip("\n")

    # 5. Reuse our verified SGN-v2 VT cell from submit-0509-vt-sgnv2-npf and upgrade to 4 scorers (K=80, NK=70, c1=1.25, fill=[2,10])
    base_vt_nb = json.loads(Path("kaggle/submit-0509-vt-sgnv2-npf/casmi26-0509-vt-sgnv2-npf.ipynb").read_text(encoding="utf-8"))
    base_vt_src = "".join(next(c for c in base_vt_nb["cells"] if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))["source"])
    new_rule = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.25, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [2, 10], 'cmp1': True}"
    new_cfg = (
        "VT_CFG = {'BUDGET_S': 6000, 'K': 80, 'NEURAL_K': 70, 'DEVICE': 'cuda', "
        "'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], "
        "['casmi-scorer-x1full/**/final_model.pt', 0.375], "
        "['casmi26-scorer-train-v80/**/final_model.pt', 0.15]], "
        "'SGN': ['casmi26-specgraphnet-v2/**/specgraphnet_v2_fold0.pt', 0.25], "
        "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}"
    )
    vt_src = _update_vt_cfg_and_rule(base_vt_src, new_rule, new_cfg, patch_pool_scale=False)
    _validate_vt_files(vt_src, "slot4_ozertuu")

    vt_idx = next(i for i, c in enumerate(nb["cells"]) if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))
    nb["cells"][vt_idx]["source"] = [line + "\n" for line in vt_src.splitlines()]
    nb["cells"][vt_idx]["source"][-1] = nb["cells"][vt_idx]["source"][-1].rstrip("\n")

    # 6. Fix docker_image from working deep4 metadata (fixes nvidia-smi exit code 12)
    meta["docker_image"] = deep4_meta["docker_image"]

    out_nb = _finalize(
        nb, meta, oz_dir,
        "nguynhucng/casmi26-t2-ozertuu-sgnv2", "CASMI26 T2 Ozertuu SGNv2",
        "0-509-casmi26-dual-neural-physical-isomer.ipynb",
        extra_ds=["nguynhucng/casmi26-specgraphnet-v2"],
    )
    print(f"[slot4] {out_nb} ({out_nb.stat().st_size:,} B < 1 MiB)")


def build_slot5_poolscale() -> None:
    base_dir = Path("kaggle/submit-0509-vt-sgnv2-npf")
    nb = json.loads((base_dir / "casmi26-0509-vt-sgnv2-npf.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

    vt_idx = next(i for i, c in enumerate(nb["cells"]) if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))
    vt_src = "".join(nb["cells"][vt_idx]["source"])
    new_rule = "VT_RULE = {'mode': 'score', 'scale': 'pool', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}"
    new_cfg = (
        "VT_CFG = {'BUDGET_S': 6000, 'K': 70, 'NEURAL_K': 60, 'DEVICE': 'cuda', "
        "'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], "
        "['casmi-scorer-x1full/**/final_model.pt', 0.375], "
        "['casmi26-scorer-train-v80/**/final_model.pt', 0.15]], "
        "'SGN': ['casmi26-specgraphnet-v2/**/specgraphnet_v2_fold0.pt', 0.25], "
        "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}"
    )
    vt_src = _update_vt_cfg_and_rule(vt_src, new_rule, new_cfg, patch_pool_scale=True)
    _validate_vt_files(vt_src, "slot5_poolscale")
    nb["cells"][vt_idx]["source"] = [line + "\n" for line in vt_src.splitlines()]
    nb["cells"][vt_idx]["source"][-1] = nb["cells"][vt_idx]["source"][-1].rstrip("\n")

    out_nb = _finalize(nb, meta, Path("kaggle/submit-t2-poolscale-sgnv2"), "nguynhucng/casmi26-t2-poolscale-sgnv2", "CASMI26 T2 PoolScale SGNv2", "casmi26-t2-poolscale-sgnv2.ipynb")
    print(f"[slot5] {out_nb} ({out_nb.stat().st_size:,} B < 1 MiB)")


def main() -> None:
    build_slot3_deep4()
    build_slot4_ozertuu()
    build_slot5_poolscale()


if __name__ == "__main__":
    main()

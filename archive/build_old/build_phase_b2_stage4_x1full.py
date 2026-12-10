"""Build Phase B Arm 2: 0.509 NIST-clean + Stage 4 Core Neural Upgrade (0.25*v1 + 0.25*v80 + 0.50*x1full)."""

from __future__ import annotations

import json
from pathlib import Path

SWAP_X1FULL_CODE = """
def _swap_to_x1full(base_bundle):
    import shutil as _s, torch as _t
    from pathlib import Path as _P
    _hits = [p for p in _P('/kaggle/input').rglob('final_model.pt') if 'casmi-scorer-x1full' in str(p) and (p.parent / 'config_used.json').is_file()]
    assert _hits, 'X1FULL: casmi-scorer-x1full/final_model.pt not found under /kaggle/input'
    _src = _hits[0].parent
    _dst = _P('/kaggle/working/x1full_bundle'); _dst.mkdir(parents=True, exist_ok=True)
    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')
    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')
    _s.copy2(_src / 'config_used.json', _dst / 'config_used.json')
    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')
    _s.copy2(_src / 'final_model.pt', _dst / 'final_model.pt')
    _ckpt = _t.load(_dst / 'final_model.pt', map_location='cpu', weights_only=True)
    assert 'state_dict' in _ckpt, 'X1FULL checkpoint missing state_dict'
    print('X1FULL BUNDLE READY:', sorted(p.name for p in _dst.iterdir()), 'from', _src, flush=True)
    return str(_dst)
"""


def main() -> None:
    base_dir = Path("kaggle/submit-0509-nistclean")
    nb = json.loads((base_dir / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Strip Cell 0 readers-only figure to stay well below 1 MiB
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]

    c9_src = "".join(nb["cells"][9]["source"])
    old_init = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    assert old_init in c9_src
    c9_src = c9_src.replace(
        old_init,
        SWAP_X1FULL_CODE.lstrip("\n") + "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)\nX1FULL_BUNDLE = _swap_to_x1full(PUB_BUNDLE)",
    )

    old_ens = (
        "        _a['neural_score'] = 0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))\n"
        "        _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "        _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "        _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        "    BUNDLE = OURS_BUNDLE"
    )
    assert old_ens in c9_src
    new_ens = (
        "        _x1_ok = False\n"
        "        try:\n"
        "            BUNDLE = X1FULL_BUNDLE\n"
        "            if score_final_lists():\n"
        "                shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_x1full.parquet')\n"
        "                _c = _pd.read_parquet(ROOT / 'neural_x1full.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)\n"
        "                _a['neural_score'] = 0.25 * _z(_a['neural_score'].fillna(0.0)) + 0.25 * _z(_b['neural_score'].fillna(0.0)) + 0.50 * _z(_c['neural_score'].fillna(0.0))\n"
        "                _a['neural_cos'] = 0.25 * _a['neural_cos'] + 0.25 * _b['neural_cos'].fillna(0.0) + 0.50 * _c['neural_cos'].fillna(0.0)\n"
        "                _a['neural_fp'] = 0.25 * _a['neural_fp'] + 0.25 * _b['neural_fp'].fillna(0.0) + 0.50 * _c['neural_fp'].fillna(0.0)\n"
        "                _a['neural_std'] = 0.25 * _a['neural_std'] + 0.25 * _b['neural_std'].fillna(0.0) + 0.50 * _c['neural_std'].fillna(0.0)\n"
        "                _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool) & _c['neural_ok'].fillna(False).astype(bool)\n"
        "                _x1_ok = True\n"
        "                print('ENSEMBLE neural = 0.25*z(v1) + 0.25*z(v80) + 0.50*z(x1full)', flush=True)\n"
        "        except Exception as _xe:\n"
        "            print('X1FULL Stage4 fallback to 0.5*v1+0.5*v80:', repr(_xe), flush=True)\n"
        "        if not _x1_ok:\n"
        "            _a['neural_score'] = 0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))\n"
        "            _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "            _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "            _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "            _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "            print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        "        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    BUNDLE = X1FULL_BUNDLE"
    )
    c9_src = c9_src.replace(old_ens, new_ens)
    nb["cells"][9]["source"] = [line + "\n" for line in c9_src.splitlines()]
    nb["cells"][9]["source"][-1] = nb["cells"][9]["source"][-1].rstrip("\n")

    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            compile("".join(c["source"]), f"b2_cell_{i}", "exec")

    out_dir = Path("kaggle/submit-b2-0509-stage4-x1full")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi26-b2-0509-stage4-x1full.ipynb"
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook too large: {len(nb_bytes):,} B"
    out_nb.write_bytes(nb_bytes)

    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-b2-0509-stage4-x1full"
    meta["title"] = "CASMI26 B2 0509 Stage4 x1full"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta["enable_gpu"] = True
    meta["enable_internet"] = False
    meta["machine_shape"] = "NvidiaTeslaT4"
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[b2] {out_nb} ({len(nb_bytes):,} B < 1 MiB) | Stage4 3-scorer (v1+v80+x1full)")


if __name__ == "__main__":
    main()

"""Convert ANY full >10-cell Kaggle submission notebook (0.509 / 0.512 / G5 / H1) into an Offline 400-Mol Validation Notebook.

Points `COMP` inside the notebook to `nguynhucng/casmi26-offline-pipeline-val` (400 zero-leak C1/C2/C3 molecules
matching `test.parquet` schema), triggering full 400-molecule execution across ALL >10 pipeline cells (`APEX`,
`N-1c`, `P5 Tail`, `FR 3-25`, `APRIOR`, `UNIQ`, `NPX`, `E180X`, `VT`, `Stage 5`), and appends an official-metric
(tautomer-canonicalized InChIKey14 MRR@25) evaluation cell at the end reporting Overall / C1 / C2 / C3 scores!
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

VAL_EVAL_CELL = r'''# ── Offline 400-Mol Pipeline Validation Scorer (Overall / C1 / C2 / C3) ──────────────────────
import glob as _glob_ov, json as _json_ov, pandas as _pd_ov
from pathlib import Path as _P_ov
from rdkit import Chem as _Chem_ov, RDLogger as _RDL_ov
from rdkit.Chem.MolStandardize import rdMolStandardize as _rdMS_ov

_RDL_ov.DisableLog("rdApp.*")
_gt_hits = sorted(_glob_ov.glob("/kaggle/input/**/ground_truth.parquet", recursive=True), key=len)
assert _gt_hits, "ground_truth.parquet not found under /kaggle/input"
_gt_df = _pd_ov.read_parquet(_gt_hits[0])
_sub_df = _pd_ov.read_csv("/kaggle/working/submission.csv", dtype=str, keep_default_na=False)
_pred_map = dict(zip(_sub_df["molecule_id"].astype(str), _sub_df["smiles"].astype(str)))

_te = _rdMS_ov.TautomerEnumerator()
_ik_cache = {}
def _taut_ik14(smi: str) -> str:
    if smi in _ik_cache:
        return _ik_cache[smi]
    m = _Chem_ov.MolFromSmiles(smi)
    if m is None:
        _ik_cache[smi] = ""
        return ""
    _Chem_ov.RemoveStereochemistry(m)
    try:
        m = _te.Canonicalize(m)
    except Exception:
        pass
    ik = _Chem_ov.MolToInchiKey(m)[:14]
    _ik_cache[smi] = ik
    return ik

_rows = []
for _r in _gt_df.itertuples(index=False):
    _mid, _cls = str(_r.molecule_id), str(_r.class_label)
    _tik = _taut_ik14(str(_r.smiles))
    _cands = [s for s in _pred_map.get(_mid, "").split(";") if s][:25]
    _seen = []
    for _s in _cands:
        _cik = _taut_ik14(_s)
        if _cik and _cik not in _seen:
            _seen.append(_cik)
    _rank = (_seen.index(_tik) + 1) if _tik in _seen else 999
    _rows.append({"class_label": _cls, "rank": _rank, "mrr": (1.0 / _rank if _rank <= 25 else 0.0)})

_res_df = _pd_ov.DataFrame(_rows)
def _agg(_df):
    return {
        "n": int(len(_df)),
        "mrr25": round(float(_df["mrr"].mean()), 5),
        "top1": round(float((_df["rank"] == 1).mean()), 4),
        "top5": round(float((_df["rank"] <= 5).mean()), 4),
        "hit25": round(float((_df["rank"] <= 25).mean()), 4),
    }

_metrics = {"overall": _agg(_res_df), **{c: _agg(_res_df[_res_df["class_label"] == c]) for c in ("C1", "C2", "C3")}}
_P_ov("/kaggle/working/offline_val_metrics.json").write_text(_json_ov.dumps(_metrics, indent=2))
print("[OFFLINE-VAL-400] FULL PIPELINE METRICS:\n" + _json_ov.dumps(_metrics, indent=2), flush=True)
if "STAGES" in globals():
    print("[OFFLINE-VAL-400] FROZEN STAGES:", STAGES, flush=True)
'''

VAL_SETUP_SNIPPET = r'''# ── Offline 400-Mol Validation Redirect (competition train.parquet + val test.parquet) ──
import glob as _glob_vs
_val_gt_hits = sorted(_glob_vs.glob("/kaggle/input/**/ground_truth.parquet", recursive=True), key=len)
assert _val_gt_hits, "ground_truth.parquet not found under /kaggle/input"
_VAL_DIR = Path(_val_gt_hits[0]).parent
_COMP_TRAIN_HITS = sorted(_glob_vs.glob("/kaggle/input/**/enveda-CASMI26-molecule-id-mass-spectra/train.parquet", recursive=True), key=len)
if not _COMP_TRAIN_HITS:
    _COMP_TRAIN_HITS = sorted(_glob_vs.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)
assert _COMP_TRAIN_HITS, "competition train.parquet not found under /kaggle/input"
_VAL_COMP = ROOT / "val_comp"
_VAL_COMP.mkdir(parents=True, exist_ok=True)
for _name, _target in [
    ("train.parquet", Path(_COMP_TRAIN_HITS[0])),
    ("test.parquet", _VAL_DIR / "test.parquet"),
    ("sample_submission.csv", _VAL_DIR / "sample_submission.csv"),
]:
    _dst = _VAL_COMP / _name
    if _dst.exists() or _dst.is_symlink():
        _dst.unlink()
    _dst.symlink_to(_target.resolve())
os.environ["CASMI_TEST_PATH"] = str((_VAL_DIR / "test.parquet").resolve())
os.environ["CASMI_SAMPLE_PATH"] = str((_VAL_DIR / "sample_submission.csv").resolve())
os.environ["CASMI_VAL_COMP"] = str(_VAL_COMP.resolve())
'''


def convert_to_val_nb(
    src_nb: Path,
    src_meta: Path,
    out_dir: Path,
    slug: str,
    title: str,
    nb_name: str,
    val_ds: str = "nguynhucng/casmi26-offline-pipeline-val",
) -> Path:
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    meta = json.loads(src_meta.read_text(encoding="utf-8"))

    # Inject val_comp setup and point COMP to /kaggle/working/val_comp while keeping competition train.parquet mounted
    injected = False
    patched_runner = False
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "COMP = next(" in src and "sample_submission.csv" in src:
            target = "COMP = next("
            idx = src.index(target)
            end_assert = src.index("assert COMP is not None", idx)
            end_line = src.index("\n", end_assert) + 1
            src = (
                src[:idx]
                + VAL_SETUP_SNIPPET
                + "COMP = _VAL_COMP\n"
                + src[end_line:]
            )
            cell["source"] = [ln + "\n" for ln in src.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            injected = True
        elif "MODULES['runner.py']" in src and "MODULE_SHA256" in src:
            ns = {}
            exec(src.split("MODULE_SHA256")[0], ns)
            runner_src = ns["MODULES"]["runner.py"]
            old_exec = "exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)"
            assert old_exec in runner_src, "Expected exec line in decoded MODULES['runner.py']"
            new_runner = runner_src.replace(
                old_exec,
                old_exec
                + "\n        if i==26 and os.environ.get('CASMI_VAL_COMP'): scope['COMP']='/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'"
                + "\n        elif i==28 and os.environ.get('CASMI_VAL_COMP'): scope['COMP']=os.environ['CASMI_VAL_COMP']; scope['E004_PREFLIGHT']['input_ids']=sorted(set(__import__('pandas').read_parquet(os.path.join(scope['COMP'],'test.parquet'),columns=['molecule_id']).molecule_id.astype(str)))"
                + "\n        elif i==47 and 'ENG' in scope and 'te' in scope:\n            for _mid in scope['te'].molecule_id.astype(str).unique(): scope['ENG'].setdefault(_mid, {'smiles': [], 'keys': []})",
                1,
            )
            cache_hook = (
                "import os,sys,json,hashlib\n"
                "if os.environ.get('CASMI_STAGE_CACHE'):\n"
                "    import subprocess, shutil\n"
                "    from pathlib import Path\n"
                "    _orig_sub_run = subprocess.run\n"
                "    _sc = Path(os.environ['CASMI_STAGE_CACHE'])\n"
                "    def _cached_sub_run(cmd, *a, **kw):\n"
                "        s = ' '.join(str(x) for x in cmd)\n"
                "        hits = [\n"
                "            ('eng_runner.py', [(_sc/'eng_lists.json', Path('/kaggle/working/eng_lists.json'))]),\n"
                "            ('pc_runner.py', [(_sc/'pc_lists.json', Path('/kaggle/working/pc_lists.json'))]),\n"
                "            ('ice_out.json', [(_sc/'ice_work/ice_out.json', Path('/kaggle/working/ice_work/ice_out.json')), (_sc/'ice_work/ice_out.json.meta.json', Path('/kaggle/working/ice_work/ice_out.json.meta.json'))]),\n"
                "            ('gl_out.json', [(_sc/'gl_work/gl_out.json', Path('/kaggle/working/gl_work/gl_out.json')), (_sc/'gl_work/gl_out.json.meta.json', Path('/kaggle/working/gl_work/gl_out.json.meta.json'))]),\n"
                "            ('n1_out.json', [(_sc/'n1_work/n1_out.json', Path('/kaggle/working/n1_work/n1_out.json')), (_sc/'n1_work/n1_out.json.meta.json', Path('/kaggle/working/n1_work/n1_out.json.meta.json'))]),\n"
                "        ]\n"
                "        for key, pairs in hits:\n"
                "            if key in s and all(src.exists() for src, _ in pairs):\n"
                "                for src, dst in pairs:\n"
                "                    dst.parent.mkdir(parents=True, exist_ok=True)\n"
                "                    shutil.copy2(src, dst)\n"
                "                print(f'[STAGE_CACHE HIT] {key}', flush=True)\n"
                "                return subprocess.CompletedProcess(cmd, 0, stdout=f'[STAGE_CACHE HIT] {key}\\n', stderr='')\n"
                "        return _orig_sub_run(cmd, *a, **kw)\n"
                "    subprocess.run = _cached_sub_run\n"
            )
            new_runner = new_runner.replace("import os,sys,json,hashlib\n", cache_hook, 1)
            new_sha = hashlib.sha256(new_runner.encode("utf-8")).hexdigest()
            old_sha = "86b74f3b4cd5767a2cbe1d291735c292b66b4fbf286a705c6cb777a1865883db"
            assert old_sha in src, "Expected old runner.py sha256 in MODULE_SHA256"
            lines = src.splitlines()
            replaced_line = False
            for li, ln in enumerate(lines):
                if ln.startswith("MODULES['runner.py'] ="):
                    lines[li] = f"MODULES['runner.py'] = {repr(new_runner)}"
                    replaced_line = True
                    break
            assert replaced_line, "Expected MODULES['runner.py'] = line"
            src = "\n".join(lines).replace(old_sha, new_sha, 1)
            cell["source"] = [ln + "\n" for ln in src.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            patched_runner = True
    assert injected, f"Could not find COMP = next(...) cell in {src_nb}"
    assert patched_runner, f"Could not find MODULES['runner.py'] cell in {src_nb}"

    eval_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in VAL_EVAL_CELL.splitlines()],
    }
    if eval_cell["source"]:
        eval_cell["source"][-1] = eval_cell["source"][-1].rstrip("\n")
    last_code_idx = max(i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code")
    nb["cells"].insert(last_code_idx + 1, eval_cell)

    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            compile("".join(c["source"]), f"{slug}_cell_{i}", "exec")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"{out_nb} too large: {len(nb_bytes):,} B"
    out_nb.write_bytes(nb_bytes)

    meta.pop("id_no", None)
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = nb_name
    meta["is_private"] = True
    comp_src = list(meta.get("competition_sources", []))
    if "enveda-CASMI26-molecule-id-mass-spectra" not in comp_src:
        comp_src.append("enveda-CASMI26-molecule-id-mass-spectra")
    meta["competition_sources"] = comp_src
    ds = list(meta.get("dataset_sources", []))
    if val_ds not in ds:
        ds.append(val_ds)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[val-nb] Built {out_nb} ({len(nb_bytes):,} B) -> val_ds={val_ds}", flush=True)
    return out_nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-nb", default="kaggle/ref_0512_ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
    ap.add_argument("--src-meta", default="kaggle/ref_0512_ishankarnick/kernel-metadata.json")
    ap.add_argument("--out-dir", default="kaggle/val-0512-400mol")
    ap.add_argument("--slug", default="nguynhucng/casmi26-val-0512-400mol")
    ap.add_argument("--title", default="Casmi26 Val 0512 400mol")
    ap.add_argument("--nb-name", default="casmi26-val-0512-400mol.ipynb")
    ap.add_argument("--val-ds", default="nguynhucng/casmi26-offline-pipeline-val")
    args = ap.parse_args()
    convert_to_val_nb(
        Path(args.src_nb), Path(args.src_meta), Path(args.out_dir),
        args.slug, args.title, args.nb_name, args.val_ds,
    )


if __name__ == "__main__":
    main()

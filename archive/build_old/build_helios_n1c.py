"""Fork notebook 0,494 cua heliosli, va bien the cong o N-1c.

Vi sao co script nay
--------------------
Ngay 2026-11-16 07:54 UTC notebook ``heliosli/casmi26-0-494-new-public-dataset``
chiem 0,494 — tren tran 0,492 cua ta. Do la MOT dong khac: no khong co o N-1c,
ma la busyaprime 0,477 + chong overlay cua heliosli (FRIGID+E1, CV-JOINT, M5
phan xu trong danh sach). N-1c da do duoc +0,004 tren nen 0,488, nen cau hoi
dang tien la hai co che nay co cong duoc khong.

Che do:
  --mode verbatim  : ban sao nguyen van (doi khi chay tren tai khoan ta)
  --mode n1c       : nguyen van + o N-1c dat CUOI CUNG, LAM=0.35

O N-1c lay tu chinh notebook 0,492 cua ta (artifacts/pull-l4-lam035), nen no la
dung doan ma da cho 0,492, khong phai ban chep lai.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N1C_MARK = "# ===== N-1c (Fable EK-18)"
TRIM_CELL = r"""
# ===== don output: chi giu submission.csv (output cua notebook goc phinh to hang GB) =====
import os
W = '/kaggle/working'
kept = []
for root, dirs, files in os.walk(W, topdown=False):
    for f in files:
        p = os.path.join(root, f)
        rel = os.path.relpath(p, W)
        if rel == 'submission.csv':
            kept.append(rel)
            continue
        try:
            os.remove(p)
        except Exception:
            pass
    for d in dirs:
        try:
            os.rmdir(os.path.join(root, d))
        except Exception:
            pass
print('[trim] giu lai:', kept, flush=True)
"""
DIAG_CELL = r"""
# ===== chan doan: kiem tra submission.csv co ton tai khong, va ghi lai toan bo tep =====
import os, json, shutil
W = '/kaggle/working'
inv = {}
for root, _dirs, files in os.walk(W):
    for f in files:
        if f.endswith(('.csv', '.json')):
            p = os.path.join(root, f)
            try:
                inv[os.path.relpath(p, W)] = os.path.getsize(p)
            except Exception:
                pass
sp = os.path.join(W, 'submission.csv')
diag = dict(has_submission=os.path.exists(sp), inventory=inv, fallback_from=None)
if not diag['has_submission']:
    for name in ('submission_pre_m5b.csv', 'submission_pre_cvjoint.csv', 'submission_pre_rr3.csv',
                 'submission_control_V2.csv', 'submission_baseline0465.csv', 'baseline_submission.csv'):
        cand = os.path.join(W, name)
        if os.path.exists(cand):
            shutil.copy2(cand, sp)
            diag['fallback_from'] = name
            break
open(os.path.join(W, 'n1c_diag.json'), 'w').write(json.dumps(diag, indent=1))
print('[diag] has_submission=%s fallback=%s files=%d' % (diag['has_submission'], diag['fallback_from'], len(inv)), flush=True)
"""



def find_cell(nb: dict, mark: str) -> dict:
    hits = [c for c in nb["cells"]
            if c.get("cell_type") == "code" and "".join(c["source"]).lstrip().startswith(mark)]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one cell starting {mark!r}, found {len(hits)}")
    return hits[0]


def build(source: Path, donor: Path, output: Path, kernel_id: str, mode: str) -> None:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    nbs = sorted(output.glob("*.ipynb"))
    if len(nbs) != 1:
        raise ValueError(f"expected one notebook in {output}, found {len(nbs)}")
    nb_path = nbs[0]
    if nb_path.name != "notebook.ipynb":
        nb_path.replace(output / "notebook.ipynb")
        nb_path = output / "notebook.ipynb"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    texts = ["".join(c["source"]) for c in nb["cells"]]
    if any(t.lstrip().startswith(N1C_MARK) for t in texts):
        raise ValueError("source already carries the N-1c cell")

    if mode == "diag":
        nb["cells"].append({"cell_type": "code", "metadata": {}, "outputs": [],
                            "execution_count": None,
                            "source": DIAG_CELL.strip("\n").splitlines(keepends=True)})
        print(f"  appended diag cell as cell {len(nb['cells']) - 1}")
    if mode in ("n1c", "n1c_protect", "n1c_trim"):
        donor_nb = json.loads(Path(donor).read_text(encoding="utf-8"))
        cell = json.loads(json.dumps(find_cell(donor_nb, N1C_MARK)))
        src = "".join(cell["source"])
        if src.count("LAM=0.35, TAU=0.6") != 1:
            raise ValueError("donor N-1c cell must carry exactly one LAM=0.35 call")
        if mode == "n1c_protect":
            old = "o = np.argsort(-(z(base) + LAM * z(N)), kind='stable'); nl = [lst[i] for i in o]"
            new = ("sc = z(base) + LAM * z(N); "
                   "o = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind='stable')]).astype(int); "
                   "nl = [lst[i] for i in o]")
            if src.count(old) != 1:
                raise ValueError(f"protect anchor must occur exactly once, found {src.count(old)}")
            src = src.replace(old, new)
            cell["source"] = src.splitlines(keepends=True)
            print("  patched: hạng 1 bị ghim, chỉ xếp lại hạng 2-25")
        nb["cells"].append(cell)
        print(f"  appended N-1c as cell {len(nb['cells']) - 1} (LAM=0.35, TAU=0.6)")
    if mode in ("n1c_trim", "trim"):
        nb["cells"].append({"cell_type": "code", "metadata": {}, "outputs": [],
                            "execution_count": None,
                            "source": TRIM_CELL.strip("\n").splitlines(keepends=True)})
        print(f"  appended trim cell as cell {len(nb['cells']) - 1}")
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    meta_path = output / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["id"] = kernel_id
    meta.pop("id_no", None)
    meta["title"] = kernel_id.split("/")[-1]
    meta["code_file"] = "notebook.ipynb"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {output}\n  id      : {kernel_id}\n  mode    : {mode}"
          f"\n  datasets: {len(meta.get('dataset_sources') or [])} (ke thua nguyen)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="artifacts/pull-helios494")
    ap.add_argument("--donor", default="artifacts/pull-l4-lam035/casmi26-l4-lam035.ipynb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernel-id", required=True)
    ap.add_argument("--mode", choices=("verbatim", "n1c", "n1c_protect", "n1c_trim", "trim", "diag"), required=True)
    args = ap.parse_args()
    build(ROOT / args.source, ROOT / args.donor, ROOT / args.out, args.kernel_id, args.mode)


if __name__ == "__main__":
    main()

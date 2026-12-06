"""Kernel train mô hình spectrum→structure trên TPU.

Lấy nguyên công thức công khai `bgunshui/casmi26-scorer-train-public` (kit
`sanpier/casmi-spectrum-model-v1`), chỉ sửa ĐÚNG ba chỗ gắn CUDA trong `train.py`:

  1. `device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')` → device TPU tự dò
  2. check `require_gpu and device.type!='cuda': raise` → bỏ
  3. `GradScaler('cuda')` → no-op scaler khi không có CUDA (trên TPU AMP tắt)

Mọi thứ khác giữ nguyên, vì thứ duy nhất LB xác nhận là *tích hợp* mô hình mới ở hạng 2–25
(alexchilton 0,479→0,480), không phải thay thế mô hình công khai (thay thế → 0,460).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PY = os.path.join(ROOT, "artifacts", "public_nb", "bgunshui_scorer_train",
                      "casmi26-scorer-train-public.py")
OUT = os.path.join(ROOT, "kaggle", "tpu-train")
KID = os.environ.get("TPUT_ID", "cngnguynhuuz/casmi26-tpu-train")
EPOCHS = os.environ.get("TPUT_EPOCHS", "80")
HOLD = os.environ.get("TPUT_HOLD_H", "5.0")
REFIT = os.environ.get("TPUT_REFIT_H", "6.0")

SETUP = '''
def _pick_dev():
    import torch as _t
    try:
        _d = _t.device("tpu")
        (_t.ones(8, device=_d) + 1).to("cpu")
        print("DEVICE tpu OK", flush=True)
        return _d
    except Exception as _e:
        print("DEVICE tpu FAIL", repr(_e), flush=True)
    try:
        import torch_xla.core.xla_model as _xm
        _d = _xm.xla_device()
        (_t.ones(8, device=_d) + 1).to("cpu")
        print("DEVICE xla OK", flush=True)
        return _d
    except Exception as _e:
        print("DEVICE xla FAIL", repr(_e), flush=True)
    raise RuntimeError("khong co TPU: ca torchtpu lan torch_xla deu that bai")


class _NScaler:
    def scale(self, x):
        return x
    def unscale_(self, opt):
        pass
    def step(self, opt):
        opt.step()
    def update(self):
        pass


_TPU_DEV = _pick_dev()
'''

PATCH = '''
# ---- [tput] sua dung 3 cho gan CUDA trong train.py cua kit ----
_tr = stage / "train.py"
_s = _tr.read_text()
_rep = [
    ("device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
     "device=_TPU_DEV"),
    ("if cfg['require_gpu'] and device.type!='cuda':raise RuntimeError('Enable a Kaggle GPU accelerator before training')",
     "pass  # [tput] bo check GPU"),
    ("use_amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=use_amp)",
     "use_amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda') if use_amp else _NScaler()"),
]
for _a, _b in _rep:
    assert _a in _s, "khong thay doan can sua: " + _a[:60]
    _s = _s.replace(_a, _b)
_tr.write_text(SETUP + _s)
print("[tput] da sua 3 cho CUDA trong train.py", flush=True)
'''


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    src = open(SRC_PY, encoding="utf-8").read()

    # chen SETUP+PATCH ngay truoc `import prepare, train`
    anchor = "sys.path.insert(0, str(stage))\nimport prepare, train"
    assert src.count(anchor) == 1, "anchor import khong xuat hien dung 1 lan"
    src = src.replace(anchor, PATCH + "\n" + anchor)

    src = src.replace("cfg['epochs'] = 80", f"cfg['epochs'] = {EPOCHS}")
    src = src.replace("cfg['holdout_hours'] = 5.0", f"cfg['holdout_hours'] = {HOLD}")
    src = src.replace("cfg['refit_hours'] = 6.0", f"cfg['refit_hours'] = {REFIT}")
    src = src.replace("'casmi_spectrum_model_ours_v2'", "'casmi_spectrum_model_tpu_v1'")
    src = src.replace("'casmi_training_cache_ours_v2'", "'casmi_training_cache_tpu_v1'")
    src = src.replace("SCORER_OURS_V2_DONE", "SCORER_TPU_DONE")
    compile(src, "<train>", "exec")

    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": src.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    p = os.path.join(OUT, "notebook.ipynb")
    json.dump(nb, open(p, "w", encoding="utf-8"), indent=1)

    meta = {"id": KID, "title": "casmi26 tpu train", "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": True, "enable_internet": False,
            "keywords": [],
            "dataset_sources": ["sanpier/casmi-spectrum-model-v1",
                                "prvsiyan/rdkit-wheel-offline"],
            "kernel_sources": [],
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            "model_sources": []}
    json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
    print(f"-> {OUT} | {KID} | epochs {EPOCHS} hold {HOLD}h refit {REFIT}h | "
          f"{os.path.getsize(p)/1e3:.1f} KB")


if __name__ == "__main__":
    main()

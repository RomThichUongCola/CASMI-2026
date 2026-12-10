"""Stage s00: materialise p2s_code/ từ MODULES + FROZEN_B64, verify pin SHA-256.

Nguồn: outer cell 8 blob (MODULES + FROZEN_B64 + pins) — decode, verify, ghi file.
Thân hàm chuyển từ cell 8/33 nguyên văn, chỉ đổi đường dẫn đích.
"""

from __future__ import annotations

import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

from pipeline_sim import registry


def _unquote(quote: str, s: str) -> str:
    """Decode Python string literal (' hoặc " quanh, escape chuẩn)."""
    import ast

    return ast.literal_eval(quote + s + quote)


NOTEBOOK = Path("kaggle/phase-h20d-0531-pillar2/notebook.ipynb")


def materialise_modules(pins: dict[str, dict], out_dir: Path) -> dict:
    """Decode các blob {sha, blob}, verify pin, ghi file + PINVERIFIED.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    module_pins = {}
    for name, pin in pins.items():
        body = lzma.decompress(base64.b85decode(pin["blob"])).decode()
        sha = hashlib.sha256(pin["kind"] if False else body.encode()).hexdigest()
        if sha != pin["sha"]:
            raise AssertionError(f"Pin mismatch cho {name}: {sha} != {pin['sha']}")
        (out_dir / name).write_text(body)
        written.append(name)
        module_pins[name] = pin["sha"]
    (out_dir / "PINVERIFIED.json").write_text(
        json.dumps(module_pins, indent=2, sort_keys=True)
    )
    return {"files": written}


def extract_from_cell8() -> tuple[dict[str, dict], str]:
    """Extract {tên: {sha, blob}} + FROZEN_SHA256 từ outer cell 8 của notebook."""
    nb = json.loads(NOTEBOOK.read_text())
    src8 = "".join(nb["cells"][8]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", src8)
    if not m:
        raise RuntimeError("cell 8 blob not found")
    b8 = lzma.decompress(base64.b85decode(m.group(1))).decode()
    pin_m = re.search(r"hexdigest\(\) == '([a-f0-9]{64})'", src8)
    if not pin_m:
        raise RuntimeError("cell 8 pin not found")
    sha_actual = hashlib.sha256(b8.encode()).hexdigest()
    assert sha_actual == pin_m.group(1), (
        f"cell 8 pin mismatch: {sha_actual} != {pin_m.group(1)}"
    )
    # MODULES entries — hỗ trợ cả single/double-quoted literal (bundle.py dùng ")
    pins = {}
    for name, _q, blob in re.findall(
        r"""MODULES\['([^']+)'\] = (["'])(.*?)\2(?=\nMODULES\[|\nFROZEN|\nMODULE_SHA256)""",
        b8,
        re.DOTALL,
    ):
        pins[name] = {"sha": None, "blob": blob, "kind": "modules"}
    # FROZEN_B64 + pin
    fb = re.search(r"FROZEN_B64 = '([^']+)'", b8)
    fs = re.search(r"FROZEN_SHA256 = '([a-f0-9]{64})'", b8)
    if fb and fs:
        pins["frozen_0465.ipynb"] = {
            "sha": fs.group(1),
            "blob": None,
            "kind": "frozen-b64",
        }
    return pins, (fs.group(1) if fs else None)


@registry.register("s00_materialise")
def s00(ctx: dict) -> dict:
    """Ghi p2s_code/ (8 module) + frozen_0465.ipynb, verify pin, vào cache dir."""
    out = Path(ctx["cache_dir"]) / "p2s_code"
    _pins, frozen_sha = extract_from_cell8()
    # frozen notebook: decode b64 (khác scheme lzma+b85 của module)
    nb = json.loads(NOTEBOOK.read_text())
    src8 = "".join(nb["cells"][8]["source"])
    m8 = re.search(r"b85decode\('([^']+)'\)", src8)
    b8 = lzma.decompress(base64.b85decode(m8.group(1))).decode()
    fb = re.search(r"FROZEN_B64 = '([^']+)'", b8)
    frozen_bytes = base64.b64decode(fb.group(1))
    sha_f = hashlib.sha256(frozen_bytes).hexdigest()
    assert sha_f == frozen_sha, f"frozen pin mismatch: {sha_f} != {frozen_sha}"
    out.mkdir(parents=True, exist_ok=True)
    # Ghi 8 module từ MODULES dict (giá trị là source text nguyên văn, không blob)
    for name, _q, blob in re.findall(
        r"""MODULES\['([^']+)\'] = (["'])(.*?)\2(?=\nMODULES\[|\nFROZEN|\nMODULE_SHA256)""",
        b8,
        re.DOTALL,
    ):
        (out / name).write_text(_unquote(_q, blob))
    # Verify per-module pin bằng MODULE_SHA256 dict (orchestrator assert từng cái)
    blk = b8[b8.find("MODULE_SHA256 = {") :]
    blk = blk[: blk.find("}") + 1]
    module_pins = dict(re.findall(r'"([a-z_.]+)": "([a-f0-9]{64})"', blk))
    for name, pin in module_pins.items():
        actual = hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert actual == pin, f"module pin mismatch {name}: {actual[:12]} != {pin[:12]}"
    (out / "frozen_0465.ipynb").write_bytes(frozen_bytes)
    (out / "PINVERIFIED.json").write_text(
        json.dumps({"frozen_0465.ipynb": frozen_sha, **module_pins}, indent=2)
    )
    ctx["engine_path"] = str(out)
    ctx["frozen_sha"] = frozen_sha
    return ctx

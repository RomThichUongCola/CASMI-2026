#!/usr/bin/env bash
# Push một dataset dir lên Kaggle: create (lần đầu) hoặc version (đã tồn tại).
# Usage: push_dataset.sh <dir> [--dry-run]
set -euo pipefail

DIR="${1:?Usage: push_dataset.sh <dir> [--dry-run]}"; shift || true
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1

META="$DIR/dataset-metadata.json"
[[ -f "$META" ]] || { echo "Thiếu $META" >&2; exit 1; }

# Assert metadata hợp lệ: id + license (Kaggle chặn dataset không license).
.venv/bin/python - "$META" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1]))
assert m.get("id"), "dataset-metadata thiếu 'id'"
assert m.get("license"), "dataset-metadata thiếu 'license'"
assert str(m.get("version", "")).strip(), "dataset-metadata thiếu 'version' (Kaggle yêu cầu khi version-ing)"
assert "/" in m["id"], "id phải dạng <owner>/<slug>"
print(f"[push] metadata OK: id={m['id']} license={m.get('license')}")
PYEOF

# Xác định create vs version: dataset đã tồn tại?
SLUG=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$META")
if kaggle datasets status "$SLUG" >/dev/null 2>&1; then
  CMD=(kaggle datasets version -p "$DIR" -m "${MSG:-update}")
else
  CMD=(kaggle datasets create -p "$DIR")
fi
if [[ $DRY == 1 ]]; then
  echo "[dry-run] ${CMD[*]}"
else
  "${CMD[@]}"
fi

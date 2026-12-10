#!/usr/bin/env bash
# rsync code lên vastai + pull cache stage về. Usage: sync_vast1.sh up|down|status
set -euo pipefail

REMOTE_HOST="vast1"
EXPECTED_HOSTNAME="24e84c47a5dc"
REMOTE_DIR="/workspace/repo"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

preflight() {
  local got
  got=$(ssh -o ConnectTimeout=10 "$REMOTE_HOST" hostname)
  if [[ "$got" != "$EXPECTED_HOSTNAME" ]]; then
    echo "SAI HOST: $REMOTE_HOST resolve ra '$got', kỳ vọng '$EXPECTED_HOSTNAME'" >&2
    exit 1
  fi
  ssh "$REMOTE_HOST" "df -h /workspace 2>/dev/null | tail -1"
}

case "${1:-}" in
  up)
    preflight
        for d in experiments pipeline_sim analysis tools; do
      rsync -az --exclude '__pycache__' --exclude '*.pyc' \
        --exclude 'pipeline_sim/cache/' --exclude 'cache/' \
        "$ROOT/$d/" "$REMOTE_HOST:$REMOTE_DIR/$d/"
    done
    rsync -az --exclude '__pycache__' "$ROOT/src/" "$REMOTE_HOST:$REMOTE_DIR/src/"
    echo "[up] code pushed to $REMOTE_DIR"
    ;;
  down)
    preflight
    mkdir -p "$ROOT/artifacts/pipeline_cache" "$ROOT/artifacts/experiment_outputs"
    rsync -az "$REMOTE_HOST:$REMOTE_DIR/pipeline_sim/cache/" "$ROOT/artifacts/pipeline_cache/" || true
    rsync -az "$REMOTE_HOST:$REMOTE_DIR/experiments/" "$ROOT/artifacts/experiment_outputs/" \
      --include '*/outputs/**' --include '*/' --exclude '*'
    n_cache=$(find "$ROOT/artifacts/pipeline_cache" -type f 2>/dev/null | wc -l)
    n_out=$(find "$ROOT/artifacts/experiment_outputs" -type f 2>/dev/null | wc -l)
    echo "[down] cache files=$n_cache experiment_output files=$n_out"
    ;;
  status)
    preflight
    for d in experiments pipeline_sim analysis tools; do
      n=$(rsync -azn --stats "$ROOT/$d/" "$REMOTE_HOST:$REMOTE_DIR/$d/" 2>/dev/null | grep -E '^-?[a-zA-Z].*' | grep -v 'files' | grep -vc '^$' || true)
      echo "$d: $n files chênh"
    done
    ;;
  *)
    echo "Usage: $0 up|down|status" >&2
    exit 1
    ;;
esac

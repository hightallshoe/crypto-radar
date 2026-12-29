#!/bin/bash
# Nightly batch backfill for crypto-radar (sampling mode).
#
# Triggered daily by nightly_scheduler.py (user-space daemon so it inherits
# normal filesystem access to mounted volumes).
# Lifecycle:
#   1. Ensures the target model is running on PORT (stops an idle other model,
#      or runs RADAR_MODEL_START_CMD if configured).
#   2. Runs batch_analyze.py for up to MAX_HOURS.
#
# Optional environment variables:
#   RADAR_PROJ              Project root directory (defaults to script directory)
#   RADAR_REQUIRED_VOLUME   Optional mount path that must exist before running
#   RADAR_MODEL_START_CMD   Optional command to launch the local model server
#   RADAR_PORT              Local model server port (default: 8000)
#   RADAR_TARGET_MODEL      Expected model identifier (default: local/qwen)
#   NIGHTLY_BATCH_MAX_HOURS Max batch runtime window in hours (default: 8)
set -u
export PATH="/usr/local/bin:/opt/homebrew/bin:${HOME}/.local/bin:${PATH:-/usr/bin:/bin}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${RADAR_PROJ:-$SCRIPT_DIR}"
LOG="$PROJ/data/batch.log"
LOCKDIR="$PROJ/data/.nightly_batch.lock"
MAX_HOURS="${NIGHTLY_BATCH_MAX_HOURS:-8}"
PORT="${RADAR_PORT:-8000}"
TARGET_MODEL="${RADAR_TARGET_MODEL:-local/qwen}"
REQUIRED_VOL="${RADAR_REQUIRED_VOLUME:-}"
MODEL_START_CMD="${RADAR_MODEL_START_CMD:-}"

mkdir -p "$PROJ/data"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }

# --- lock: never overlap a still-running batch (clear stale locks > 10h old) ---
if [[ -d "$LOCKDIR" ]]; then
    age=$(( $(date +%s) - $(stat -f %m "$LOCKDIR" 2>/dev/null || stat -c %Y "$LOCKDIR" 2>/dev/null || echo 0) ))
    if [[ $age -gt 36000 ]]; then
        log "removing stale lock (age ${age}s)"
        rmdir "$LOCKDIR" 2>/dev/null
    fi
fi
if ! mkdir "$LOCKDIR" 2>/dev/null; then
    log "SKIP: another nightly batch holds the lock"
    exit 0
fi
trap 'rmdir "$LOCKDIR" 2>/dev/null' EXIT

# --- optional mounted volume check ---
if [[ -n "$REQUIRED_VOL" && ! -d "$REQUIRED_VOL" ]]; then
    log "SKIP: required volume $REQUIRED_VOL not mounted"
    exit 0
fi

model_ready() {
    local expected="${1:-$TARGET_MODEL}"
    local status_json
    status_json=$(curl --noproxy '*' -sf --max-time 5 "http://127.0.0.1:${PORT}/status" 2>/dev/null) || return 1
    printf '%s' "$status_json" | EXPECTED_MODEL="$expected" python3 -c '
import json, os, sys
try:
    s = json.load(sys.stdin)
except Exception:
    sys.exit(1)
ready = s.get("ready") is True
model = (s.get("instance") or {}).get("model")
sys.exit(0 if ready and model == os.environ["EXPECTED_MODEL"] else 1)
'
}

stop_other_idle_model() {
    local expected="${1:-$TARGET_MODEL}"
    local status_json info status pid model
    status_json=$(curl --noproxy '*' -sf --max-time 5 "http://127.0.0.1:${PORT}/status" 2>/dev/null) || return 0
    info=$(printf '%s' "$status_json" | EXPECTED_MODEL="$expected" python3 -c '
import json, os, sys
try:
    s = json.load(sys.stdin)
except Exception:
    sys.exit(0)
inst = s.get("instance") or {}
model = inst.get("model") or ""
if not model or model == os.environ["EXPECTED_MODEL"]:
    sys.exit(0)
active_raw = s.get("active_requests")
active = len(active_raw) if isinstance(active_raw, list) else (active_raw or 0)
pid = inst.get("pid") or ""
if active > 0:
    print(f"BUSY {pid} {model} {active}")
else:
    print(f"IDLE {pid} {model} 0")
')
    [[ -z "$info" ]] && return 0
    read -r status pid model _ <<< "$info"
    if [[ "$status" == "BUSY" ]]; then
        log "port ${PORT} is busy serving ${model} (pid ${pid}); not interrupting active requests"
        return 1
    fi
    if [[ -n "$pid" ]]; then
        log "stopping idle ${model} (pid ${pid}) on port ${PORT} before starting ${expected}"
        kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 15); do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 1
        done
    fi
    return 0
}

# --- model: use it if up, else best-effort auto-start when configured ---
if ! model_ready "$TARGET_MODEL"; then
    if ! stop_other_idle_model "$TARGET_MODEL"; then
        log "SKIP tonight: port ${PORT} busy with another model"
        exit 0
    fi
    if [[ -n "$MODEL_START_CMD" ]] && { command -v "$MODEL_START_CMD" >/dev/null 2>&1 || [[ -x "$MODEL_START_CMD" ]]; }; then
        log "model ${TARGET_MODEL} not up; attempting auto-start via configured command"
        nohup "$MODEL_START_CMD" </dev/null >> "$LOG" 2>&1 &
        MODEL_PID=$!
        for _ in $(seq 1 60); do
            sleep 10
            if model_ready "$TARGET_MODEL"; then log "model ready (auto-start)"; break; fi
            if ! kill -0 "$MODEL_PID" 2>/dev/null; then
                log "auto-start command exited before model became ready"
                break
            fi
        done
    else
        log "SKIP tonight: model ${TARGET_MODEL} not reachable and RADAR_MODEL_START_CMD not configured"
        exit 0
    fi
fi

if ! model_ready "$TARGET_MODEL"; then
    log "SKIP tonight: model not reachable — batch will run on a later night"
    exit 0
fi

# --- run the batch within the nightly window ---
cd "$PROJ" || exit 0
unset PYTHONPATH PYTHONHOME
log "START nightly batch (--max-hours $MAX_HOURS)"
"$PROJ/.venv/bin/python" batch_analyze.py --max-hours "$MAX_HOURS" >> "$LOG" 2>&1
BATCH_RC=$?
log "DONE nightly batch (exit $BATCH_RC)"

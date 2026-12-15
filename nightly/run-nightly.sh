#!/bin/sh
# Nightly QLoRA entry point — serves BOTH the 1 AM ET cron and the trainer
# panel's Run Now button (same script, same guards, same logs).
#
# Usage:  run-nightly.sh              (full run)
#         run-nightly.sh --dry-run    (guards + dataset plan only, no GPU)
#         run-nightly.sh --max-steps 2
#
# Arguments are passed straight through to qlora_runner.py.

NIGHTLY="$HOME/rook/nightly-lora"
cd "$NIGHTLY" || { echo "missing $NIGHTLY" >&2; exit 1; }

# Prefer the training venv created by setup-qlora.sh.
if [ -x "$NIGHTLY/venv/bin/python" ]; then
    PY="$NIGHTLY/venv/bin/python"
else
    PY="python3"
fi

# Let the builtin fallback grader import the trainer's exact grader if present.
TRAINER_DIR="$HOME/Desktop/ollama-trainer"
if [ -d "$TRAINER_DIR" ]; then
    PYTHONPATH="$TRAINER_DIR${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONPATH
fi

exec "$PY" "$NIGHTLY/qlora_runner.py" "$@"

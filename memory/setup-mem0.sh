#!/usr/bin/env bash
# One-time setup for hearth-memory on the Hearth.
# Uses the internet exactly once (pip install + ollama pull);
# everything after runs fully local on this machine.
set -e

DATA_DIR="$HOME/.config/hearth-memory"
VENV="$DATA_DIR/venv"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$DATA_DIR"

if ! python3 -c "import ensurepip" 2>/dev/null; then
    echo "python3-venv is missing. Install it with:"
    echo "  sudo apt install -y python3-venv"
    echo "Then remove the broken venv (if one exists) and re-run:"
    echo "  rm -rf $VENV"
    echo "  bash $0"
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating Python environment at $VENV..."
    python3 -m venv "$VENV"
fi

echo "Installing mem0 + qdrant-client + ollama (one-time download)..."
"$VENV/bin/pip" install --upgrade pip -q
"$VENV/bin/pip" install -q mem0ai qdrant-client ollama

echo "Pulling the embedding model (one-time download)..."
ollama pull nomic-embed-text

echo "Running setup check..."
python3 "$SCRIPT_DIR/hearth_memory.py" setup-check

echo
echo "Done. Usage:"
echo "  python3 $SCRIPT_DIR/hearth_memory.py add \"text to remember\""
echo "  python3 $SCRIPT_DIR/hearth_memory.py search \"query\""
echo "  python3 $SCRIPT_DIR/hearth_memory.py ingest FILE.md [--dry-run] [--infer]"
echo "  python3 $SCRIPT_DIR/hearth_memory.py context \"query\""
echo "  python3 $SCRIPT_DIR/hearth_memory.py stats"
echo
echo "Tip: add an alias to ~/.bashrc:"
echo "  alias hearth-memory='python3 $SCRIPT_DIR/hearth_memory.py'"

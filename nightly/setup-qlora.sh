#!/bin/sh
# One-time setup for the local QLoRA runner.
#
#   ./setup-qlora.sh
#
# What it does:
#   1. backs up the existing stub run-nightly.sh -> run-nightly.sh.stub-backup
#      (only once; never overwrites the backup)
#   2. installs qlora_runner.py + run-nightly.sh into ~/rook/nightly-lora/
#   3. creates a venv and installs the training stack (ONE-TIME internet:
#      torch, transformers, peft, bitsandbytes, datasets, accelerate)
#   4. probes for the base model (HF cache and Ollama blobs) and reports disk
#
# After setup, the only network use is the base-model download (also once).
# From then on training is fully offline and local.

set -e

NIGHTLY="$HOME/rook/nightly-lora"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$NIGHTLY/venv"

echo "=== QLoRA setup ==="
echo "source: $SRC_DIR"
echo "target: $NIGHTLY"

mkdir -p "$NIGHTLY"

# --- 1. back up the stub runner -------------------------------------------
if [ -f "$NIGHTLY/run-nightly.sh" ] && [ ! -f "$NIGHTLY/run-nightly.sh.stub-backup" ]; then
    cp "$NIGHTLY/run-nightly.sh" "$NIGHTLY/run-nightly.sh.stub-backup"
    echo "backed up existing run-nightly.sh -> run-nightly.sh.stub-backup"
elif [ -f "$NIGHTLY/run-nightly.sh.stub-backup" ]; then
    echo "stub backup already exists: run-nightly.sh.stub-backup (leaving it alone)"
fi

# --- 2. install runner files ----------------------------------------------
cp "$SRC_DIR/qlora_runner.py" "$NIGHTLY/qlora_runner.py"
cp "$SRC_DIR/run-nightly.sh"  "$NIGHTLY/run-nightly.sh"
chmod +x "$NIGHTLY/run-nightly.sh" "$NIGHTLY/qlora_runner.py"
echo "installed qlora_runner.py + run-nightly.sh"

# --- 3. venv + training stack (one-time download) --------------------------
if python3 -c "import ensurepip" 2>/dev/null; then :; else
    echo "ERROR: python3-venv missing. Fix:"
    echo "    sudo apt install -y python3-venv"
    echo "    rm -rf $VENV"
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "creating venv at $VENV..."
    python3 -m venv "$VENV"
fi

echo "installing training stack (this downloads several GB, one time only)..."
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install torch transformers peft bitsandbytes datasets accelerate

# --- 4. probes -------------------------------------------------------------
echo
echo "=== disk ==="
df -h "$HOME" | sed -n '1,2p'

echo
echo "=== base model probe ==="
if [ -d "$HOME/.cache/huggingface" ]; then
    HF_SIZE=$(du -sh "$HOME/.cache/huggingface" 2>/dev/null | cut -f1)
    echo "HF cache: $HOME/.cache/huggingface ($HF_SIZE)"
    if find "$HOME/.cache/huggingface" -maxdepth 3 -iname "*ministral*" 2>/dev/null | head -3 | grep -q .; then
        echo "  Ministral weights appear present (first full run will reuse them)."
    else
        echo "  no Ministral found in HF cache — first run downloads the 4-bit-loadable base (~16 GB download)."
    fi
else
    echo "no HF cache yet — first run downloads the base model (~16 GB download, one time)."
fi

if [ -d "$HOME/.ollama/models/blobs" ]; then
    echo "Ollama blobs: $(du -sh "$HOME/.ollama/models/blobs" 2>/dev/null | cut -f1)"
fi

echo
echo "=== llama.cpp probe ==="
if [ -x "$HOME/tools/llama.cpp/convert_hf_to_gguf.py" ]; then
    echo "llama.cpp tools found at ~/tools/llama.cpp (GGUF export enabled)."
elif [ -f "$HOME/tools/llama.cpp/convert_hf_to_gguf.py" ]; then
    echo "llama.cpp tools found at ~/tools/llama.cpp (GGUF export enabled)."
else
    echo "llama.cpp tools NOT found — adapter + merged HF still saved; GGUF export skipped"
    echo "until you install llama.cpp and/or set llama_cpp_dir in ~/.config/ollama-trainer/nightly.json."
fi

echo
echo "=== next steps ==="
echo "  $NIGHTLY/run-nightly.sh --dry-run      # guards + dataset plan, no GPU"
echo "  $NIGHTLY/run-nightly.sh --max-steps 2  # 2-step smoke test"
echo "  $NIGHTLY/run-nightly.sh                # full nightly run"
echo "Revert any time: delete candidates/<date>/ and restore run-nightly.sh.stub-backup."

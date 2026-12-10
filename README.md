# Ollama Tool-Use Trainer

A lean dark-themed desktop app for Lubuntu (or any Linux desktop) that trains
and evaluates local Ollama models on **tool use** — now with document/photo
learning, auto-generated quizzes, a persistent question bank, head-to-head
model duels, coding curricula and a dataset trainer.

Python standard library only — no pip packages required.

## Highlights

- **9 categories, 5 to 100 questions each** via the sidebar slider (up to 900):
  Math & Arithmetic, Text Analysis, Knowledge Lookup, File Sandbox, Unit
  Conversion, Date & Time, Number Bases & Sorting, **Python 3**, **CLI &
  Lubuntu**.
- **12 tools**: `calculator`, `python_eval` (safe Python expressions),
  `text_stats`, `lookup` (all datasets), `list_datasets`, `unit_convert`,
  `date_shift`, `base_convert`, `sort_numbers`, plus the file sandbox tools
  `list_files`, `read_file`, `count_lines`.
- **Learn tab**: load any document (txt, md, csv, json, py, pdf*) or photo.
  Every artifact is also saved as a lookup dataset (named after the file) so
  the `lookup` tool can read it live. The model absorbs it, then
  **auto-generates 5–200 questions** (default 100) from the content, ready to
  run immediately in the Trainer tab. *pdf needs
  `sudo apt install poppler-utils`; photos need a vision model (llava,
  llama3.2-vision, qwen2.5vl).
- **Question bank**: every generated set is saved to a local database
  (`~/.config/ollama-trainer/question_sets/`) and can be reloaded, previewed
  or deleted any time.
- **Head-to-head**: put two models on the same question, watch both agent
  transcripts side by side, get automatic grades and a winner.
- **Datasets tab**: the training area for new knowledge. Ships with coding
  datasets (`python_builtins`, `python_errors`, `python_stdlib`,
  `cli_commands`, `apt_cli`, `lubuntu`). Create, edit and delete your own —
  paste a JSON object or `key: value` lines, or import a `.json` file —
  the `lookup` tool reads them live.
- **Lifetime scoreboard** in the top corner: total correct and failed answers
  across the app's whole life, with pass rate.
- **Dark theme** in black, orange and yellow throughout.

## Requirements

1. Python 3 with Tkinter (Lubuntu / Debian / Ubuntu):

   ```sh
   sudo apt install python3 python3-tk
   ```

2. [Ollama](https://ollama.com) running with a tool-capable model:

   ```sh
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3.1
   ```

   Good choices: `llama3.1`, `qwen2.5`, `mistral-nemo`. For photos use a
   vision model: `ollama pull llama3.2-vision` or `qwen2.5vl`.

## Run

```sh
cd ollama-trainer
./run.sh
```

## Tabs

- **Trainer** — pick a category and question (or chat freely), run the agent
  loop with live tool-call logs, auto-grading (100 PASS with required tools,
  50 PARTIAL right answer without tools, 0 FAIL) and per-question progress.
- **Learn** — load a file, let the model learn it, ask follow-up questions in
  the same conversation, then auto-generate a question set. Generated sets are
  saved to the bank and loaded into the trainer instantly. Every loaded
  artifact is saved as a lookup dataset too (the model's summary becomes the
  `description` entry after 'Learn this').
- **Question bank** — all saved sets with preview, load and delete.
- **Phone / Android** — run `./run-web.sh` on the machine that runs Ollama and
  open the printed address in the phone's browser (same Wi-Fi or Tailscale).
  Same engine as the desktop app: chat, training with grading, Learn with photo
  upload from the phone, datasets, head-to-head, lifetime stats. Token-protected.
- **Head-to-head** — two models, one question, graded duel with verdict.
- **Datasets** — browse/edit the lookup datasets; paste a JSON object or
  `key: value` lines, or import a `.json` file; new datasets appear in the
  `lookup` tool immediately.
- **Progress** — lifetime totals plus best scores per question and pass rates
  per category. Progress lives in `~/.config/ollama-trainer/progress.json`.

## Harvesting training data (rejection sampling)

The exporter turns perfect runs into QLoRA training data: it runs the agent
over curriculum questions, grades every run, keeps only the ones the grader
scores 100 (correct answer AND all required tools used) and writes each full
tool-calling conversation as one JSONL chat example (`{"messages": [...]}`
with system / user / assistant `tool_calls` / tool / final assistant turns).

In the app: **Trainer tab -> "Harvest runs"** — pick questions per category
and a save location; progress streams into the chat log.

From the CLI:

```sh
# whole curriculum, 10 questions per category
python3 -m trainer.rejection --model rook:latest --count 10 --out qwen-tools.jsonl

# one category, appending over several sessions (already-seen prompts skipped)
python3 -m trainer.rejection --model rook:latest --count 50 \
    --category "Python 3" --category "CLI & Lubuntu" \
    --out coding.jsonl --append
```

Options: `--min-score` (100 default, 50 keeps toolless-but-correct runs),
`--limit`, `--sleep` (pause between questions), `--timeout` (seconds per Ollama
turn, default 180), `--host`. Every kept run is flushed to the file as it
happens, so an interrupted harvest keeps its work — re-run the same command
with `--append` to resume. Timed-out or overloaded questions are skipped and
the run continues; a dead Ollama stops the run cleanly. Feed the JSONL to
Unsloth/TRL/Axolotl by formatting each `messages` list with your tokenizer's
chat template, passing the tool schemas from `trainer/tools.py` (`TOOLS`).

## Hearth memory (Mem0)

`memory/` holds a persistent local memory layer for the Hearth: Mem0 OSS with
Ollama for fact extraction (`rook:latest`) and embeddings (`nomic-embed-text`),
and Qdrant in embedded local mode (no server, no Docker). Data lives in
`~/.config/hearth-memory/` on the machine — never copy it to a cloud or a
public repo. Mem0's PostHog telemetry is disabled by the script.

Setup (internet used exactly once: pip install + `ollama pull`):

```sh
bash memory/setup-mem0.sh
```

Then:

```sh
python3 memory/hearth_memory.py add "Cliff prefers plain, direct answers."
python3 memory/hearth_memory.py search "money rule"
python3 memory/hearth_memory.py ingest ~/rook/MEMORY.md --dry-run   # preview chunks
python3 memory/hearth_memory.py ingest ~/rook/MEMORY.md             # store raw chunks (no LLM)
python3 memory/hearth_memory.py ingest notes.md --infer             # LLM fact extraction (slow)
python3 memory/hearth_memory.py context "what is the money rule" --chars 2000
python3 memory/hearth_memory.py stats
```

Ingest defaults to raw chunk storage (fast, no LLM, predictable) — safe to run
while a harvest is using the GPU. `--infer` extracts facts through the LLM, so
run it when the GPU is free. Override the model, owner id, or data dir with
`HEARTH_LLM`, `HEARTH_USER`, `HEARTH_DATA_DIR`.

## Adding questions and datasets

Generated categories live in `trainer/curriculum.py` (one deterministic
question per index, so IDs and progress stay stable). Seed datasets are JSON
files in `trainer/datasets_seed/` (copied to `~/.config/ollama-trainer/datasets/`
on first run, where you can edit them in the app). To add a tool, extend
`TOOLS` and `_EXECUTE` in `trainer/tools.py`.

## Files

- `main.py` — entry point
- `trainer/app.py` — Tkinter interface (tabs, theme wiring)
- `trainer/theme.py` — dark orange/yellow/black theme
- `trainer/agent.py` — agent loop
- `trainer/ollama_client.py` — Ollama HTTP client (stdlib only)
- `trainer/tools.py` — tool schemas, safe `python_eval`, dispatch
- `trainer/curriculum.py` — 9 deterministic question generators
- `trainer/datasets.py` + `trainer/datasets_seed/` — dataset storage and
  seeded coding datasets
- `trainer/artifacts.py` — document/photo loading
- `trainer/question_gen.py` — model-driven quiz generation
- `trainer/question_bank.py` — saved question sets
- `trainer/rejection.py` — rejection-sampling dataset exporter (JSONL for QLoRA)
- `memory/` — hearth-memory: persistent local memory layer (Mem0 + Ollama + Qdrant)
- `trainer/grader.py`, `trainer/progress.py` — grading and lifetime stats
- `trainer/sandbox_files/` — the file sandbox the agent can read

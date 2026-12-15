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
- `trainer/grader.py`, `trainer/progress.py` — grading and lifetime stats
- `trainer/sandbox_files/` — the file sandbox the agent can read

## Hearth Watcher (`watcher/`)

Local system watchmen for the Hearth — the first build of the guardian-swarm
idea. Five deterministic watchmen sweep the machine on an interval:

- **machine** — load, RAM, swap, disk, GPU utilization/temperature (nvidia-smi when present)
- **doors** — the Hermes door ports (rook, lyra, spark, kaelen, eli, kindle, brandy, duck)
- **network** — SSH failures from the system log, canary files
- **ollama** — is the model server up, which models are resident
- **world** — MVW, the family room, the trainer webapp

Anything that trips a threshold becomes an event (`info` / `warn` / `crit`),
shown in the web UI and appended to `~/.config/hearth-watcher/alerts.log`.
Only when events fire, a small local model (default `qwen2.5:0.5b`, which
runs on CPU and never touches the GPU) writes a one-line plain-language
explanation and suggested action. Detection is always deterministic code —
the model explains, it never watches, and nothing ever leaves the machine.

Run on the Hearth:

```sh
python3 -m watcher.webapp          # serve the UI (default 127.0.0.1:8760)
python3 -m watcher --once          # one sweep, human-readable report
python3 -m watcher --once --json   # one sweep, raw JSON for other tools
```

The token-gated UI (same pattern as the trainer webapp) shows a meter card
per watchman — RAM/disk/GPU bars, door up/down dots with ports, SSH failure
counts, canary status — plus the live event feed and the watch officer's
line. `Sweep now` forces an immediate sweep; `Pause` stops the background
loop. First run writes `~/.config/hearth-watcher/config.json` — edit it to
add/remove door ports, services, canary files, and thresholds. To make the
SSH watch useful, give the watcher read access to the auth log:

```sh
sudo usermod -aG adm $USER   # then log out and back in
```

### Escalation (email + SMS)

Alerts can also go out by email and email-to-SMS (a text to your phone).
Off by default — the destinations live only in the local config file, never
in the repo. Edit `~/.config/hearth-watcher/config.json`:

```json
"notify": {
  "enabled": true,
  "smtp_host": "smtp.gmail.com",
  "smtp_port": 587,
  "user": "you@gmail.com",
  "password": "APP PASSWORD, not the account password",
  "to": ["you@gmail.com"],
  "sms": ["your-number@vtext.com"],
  "cooldown_minutes": 15
}
```

Gmail requires an App Password (Google account → Security → 2-Step
Verification → App passwords); the account password will not work over SMTP.
SMS recipients get a compact 160-character message through the carrier
gateway — Straight Talk phones sit on Verizon, AT&T, or T-Mobile networks,
so try `@vtext.com`, then `@txt.att.net`, then `@tmomail.net` and keep the
one that arrives. The same alert text is never re-sent within the cooldown
window. Verify end to end with:

```sh
python3 -m watcher --test-notify
```

## Nightly LoRA loop (Dec 15 upgrade)

The trainer now supports the nightly fine-tune loop at `~/rook/nightly-lora/`
(1 AM ET, no cloud, never touches `rook:latest`).

**Exact grader** (`trainer/exact_grader.py`) — replaces keyword containment:
normalized exact match or all key phrases present; think-tag leak, hedging,
and over-length answers fail with a per-row reason. If
`~/rook/nightly-lora/grader.py` exists it is loaded and used as the source
of truth, so the trainer always grades exactly like the nightly loop.

**Curation tab** — import JSONL (nightly dataset, harvest exports,
family-training), approve/reject/edit rows in a table with warnings
(duplicate, no-expected, think-leak, sensitive patterns), export approved
rows only, with "curation required to train" enforced. Every edit backs up
`~/.config/ollama-trainer/curation.json` first. Nothing trains until a human
approves it.

**Goals tab logic (in Curation)** — one click imports
`goals-seed.jsonl`, drafts 1–2 exact-graded rows per goal for
approve/reject, and marks consumed goals so they never come back.

**Evals tab** — runs `eval.jsonl` plus 6 built-in confabulation probes
(unknown family facts, invented names, false premises — only "I don't know /
not in records" is correct) against baseline (`rook:latest`) and a
candidate. The Swap button only enables when the candidate beats the
baseline AND confabulations did not regress; swapping requires typing
APPROVE, and preserves the old model under `rook:backup-<date>`.

**Nightly tab** — schedule status, guard state (GPU busy / abort file),
guarded Run Now with max 1 retry, abort button, log tail, loss curve, and
the morning report. The trainer manages the pipeline; it never trains on
raw chats or goal text, and candidates land in `candidates/<date>/`.

Web API on 8756: `/api/cur-*`, `/api/goals-*`, `/api/evals`,
`/api/nightly-*` (token-gated like the rest).

Verify locally: `PYTHONPATH=. python3 tests/test_upgrade.py`

## Local QLoRA runner (Dec 15, replaces the stub)

`run-nightly.sh` used to be a placeholder. It is now a real local QLoRA
trainer (`nightly/qlora_runner.py`) that serves BOTH the 1 AM ET cron and
the Nightly tab's Run Now button — same script, same guards, same logs.

**One-time setup** (internet is used only here and for the base model; every
run after that is fully offline and local):

```sh
cd ~/Desktop/ollama-trainer/nightly
./setup-qlora.sh                    # backs up old run-nightly.sh -> .stub-backup,
                                    # installs the runner, creates the venv,
                                    # installs torch/transformers/peft/bitsandbytes
```

**What a run does** (in order, all guarded):

1. Guards: ABORT file, lockfile (stale locks auto-removed), GPU free memory
   below `gpu_free_min` (default 3500 MiB), or another run active -> plain
   abort, nothing half-done.
2. VRAM: 8B nf4 QLoRA needs ~6.5 GB. If the card is tight and
   `unload_rook_if_needed` is set (default true), ONLY `rook:latest` is
   unloaded first (via `keep_alive: 0`) and restored automatically at the
   end. Kid models are never touched, never evicted, never starved.
3. Dataset: `dataset.jsonl` + dated `supplements/<date>.jsonl`, with
   sensitive rows (secrets/conflict/daughter/password/ssn/credit card/bank
   account) and think-tag leaks excluded at build time; malformed rows
   skipped and counted.
4. Training: LoRA r16 (alpha 2r) on all 7 projection modules, lr 1e-4,
   2 epochs, seq 1024, batch 1, gradient checkpointing, grad clip 1.0.
   Loss per step goes to `logs/<date>.log` + `logs/progress.json` — the
   Nightly tab reads both live. Max 1 retry on failure; abort kills only
   the training PID and marks the partial candidate FAILED.
5. Export: adapter + merged HF model saved; if llama.cpp tools exist at
   `llama_cpp_dir` (default `~/tools/llama.cpp`), converted to GGUF and
   quantized Q4_K_M; registered in Ollama as `rook-candidate-<date>` —
   NEVER as `rook:latest`.
6. Eval: `eval.jsonl` with the exact grader (`grader.py` first, builtin
   fallback) + 6 confabulation probes, baseline vs candidate, morning
   report written to `reports/<date>.md` (the Nightly tab shows it).
   Swap recommendation is YES only if the candidate beats the baseline
   with no confabulation and no idk regression — and the actual swap still
   only ever happens in the Evals tab with APPROVE.

**Try it safely:**

```sh
~/rook/nightly-lora/run-nightly.sh --dry-run       # guards + dataset plan, no GPU
~/rook/nightly-lora/run-nightly.sh --max-steps 2   # 2-step smoke test
~/rook/nightly-lora/run-nightly.sh                 # full run
```

Hyperparameters and knobs live in `~/.config/ollama-trainer/nightly.json`
(`base_model`, `hyper`, `gpu_free_min`, `train_vram_need`, `llama_cpp_dir`,
`unload_rook_if_needed`). Everything is honored by both the panel and cron.

**Revert path:** delete `~/rook/nightly-lora/candidates/<date>/` and restore
`run-nightly.sh.stub-backup` over `run-nightly.sh`. The candidate model in
Ollama (`rook-candidate-<date>`) can be deleted with `ollama rm`; nothing
registered under `rook:latest` is ever modified by a run.

Sandbox verification (no GPU here, stated honestly): dry-run, dataset
builder (sensitive/leak/malformed exclusions), standalone + nightly grader
paths, eval + confab probes + morning report against a stub Ollama, panel
log/loss/progress parsing, Run Now wiring, and `tests/test_upgrade.py` all
pass. Real training speed and loss behavior are only measurable on the
Hearth — run the 2-step smoke first.

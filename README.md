# Ollama Tool-Use Trainer

A lean desktop app for Lubuntu (or any Linux desktop) that lets you train and
evaluate a local Ollama model on **tool use**. You pick a question from a
training curriculum, the agent runs against your local Ollama server, calls the
bundled tools as needed, and the app grades the work and tracks progress.

Python standard library only — no pip packages required.

## Features

- **Training sandbox for tool use**: the agent gets 10 tools — `calculator`,
  `text_stats`, `lookup` (built-in capitals/planets/elements datasets),
  `unit_convert` (length/weight/temperature), `date_shift` (calendar
  arithmetic), `base_convert` (binary/octal/hex), `sort_numbers`, and
  `list_files`, `read_file`, `count_lines` (a bundled file sandbox with
  inventory, expenses, servers, meeting notes and team files).
- **4 categories, 20 questions**: Math & Arithmetic, Text Analysis,
  Knowledge Lookup, File Sandbox.
- **Sliding scale, 5 to 100 questions per category**: a slider in the sidebar
  rebuilds the curriculum on the fly — 7 categories means anywhere from 35 to
  700 questions. Questions are generated deterministically, so question IDs
  (and therefore your saved progress) stay stable across sessions and across
  slider positions.
- **Chat with the agent**: run curriculum questions or chat freely; every tool
  call and tool result is shown in the transcript.
- **Automatic grading**: the final answer is checked against the expected
  result, and required tool usage is enforced.
  - `100` PASS — correct answer and all required tools used
  - `50` PARTIAL — correct answer but the agent answered without the required tools
  - `0` FAIL — wrong answer
- **7 categories**: Math & Arithmetic, Text Analysis, Knowledge Lookup,
  File Sandbox, Unit Conversion, Date & Time, Number Bases & Sorting.
- **Progress tracking**: per-question and per-category scores saved to
  `~/.config/ollama-trainer/progress.json`, shown in the Progress tab.

## Requirements

1. Python 3 with Tkinter (on Lubuntu / Debian / Ubuntu):

   ```sh
   sudo apt install python3 python3-tk
   ```

2. [Ollama](https://ollama.com) installed and running, with a model that
   supports tool calling, e.g.:

   ```sh
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3.1
   ```

   Other good tool-capable choices: `qwen2.5`, `mistral-nemo`, `llama3.2`
   (3B and up recommended for reliable tool calls). The model list in the
   app's toolbar is populated from your local Ollama server.

## Run

```sh
cd ollama-trainer
./run.sh
```

or `python3 main.py`.

## How to use

1. Start Ollama (`ollama serve` runs automatically after install), pick a
   model in the toolbar.
2. Set the **Questions per category** slider (5-100) if you want a different
   curriculum size, then select a **category** and a **question**, and press
   **Run question**. The agent loop runs: model -> tool calls -> tool results
   -> final answer.
3. When the run finishes, the answer is **graded automatically** (you can also
   press **Grade** to re-grade the last answer against the selected question).
4. Use the **Send** box to chat with the agent freely (free chat is not
   graded).
5. Open the **Progress** tab to see best scores per question and pass rates
   per category. Press **Refresh** after runs (it also refreshes
   automatically after each graded run).
6. **New chat** clears the conversation history and starts fresh.

## Adding your own questions

Each category has a generator in `trainer/curriculum.py` (one question per
index, so the slider can scale from 5 to 100). The first five questions of the
four original categories are handcrafted in `_HANDCRAFTED`; the rest are
produced by `_{prefix}_gen` functions. A generated question looks like:

```python
{
    "id": "math-6",
    "category": "Math & Arithmetic",          # must be one of CATEGORIES
    "prompt": "What is 12 * 12?",
    "expected": [144],                        # number(s) or substring(s)
    "grader": "numeric",                      # "numeric", "exact" or "contains"
    "required_tools": ["calculator"],         # tools the agent must use
}
```

To extend the tool set, add a schema to `TOOLS` and an implementation to
`_EXECUTE` in `trainer/tools.py`, then write a generator (or extend an
existing one) in `trainer/curriculum.py`.

## Files

- `main.py` — entry point
- `trainer/app.py` — Tkinter interface
- `trainer/agent.py` — agent loop (model -> tools -> final answer)
- `trainer/ollama_client.py` — Ollama HTTP client (stdlib only)
- `trainer/tools.py` — tool schemas, implementations and sandbox files
- `trainer/curriculum.py` — categories and questions
- `trainer/grader.py` — grading logic
- `trainer/progress.py` — progress storage and summaries
- `trainer/sandbox_files/` — the file sandbox the agent can read
  (`inventory.csv`, `expenses.csv`, `servers.csv`, `meeting_notes.txt`,
  `team.txt`)

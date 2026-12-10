"""Rejection-sampling dataset exporter.

Runs the agent over curriculum questions, grades every run, keeps only the
perfect tool-using trajectories (default: score 100) and writes them as JSONL
chat examples ready for QLoRA training with Unsloth / TRL / Axolotl.

Each output line looks like:

    {"messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "What is 237 * 46?"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "237 * 46"}}}]},
        {"role": "tool", "content": "10902"},
        {"role": "assistant", "content": "237 * 46 = 10902."}
    ]}

Format the messages with the tokenizer's chat template (passing the tool
schemas from trainer.tools.TOOLS) before feeding them to the trainer.
"""

import argparse
import json
import os
import re
import sys
import time

from .agent import MAX_STEPS, SYSTEM_PROMPT, run_agent
from .curriculum import (
    CATEGORIES,
    DEFAULT_COUNT,
    MAX_COUNT,
    MIN_COUNT,
    build_questions,
)
from .grader import grade_answer
from .ollama_client import OllamaClient, OllamaError

MIN_SCORE = 100
VALID_SCORES = (0, 50, 100)


def _quiet(_kind, _text=None):
    pass


def sample_trajectory(client, model, question, max_steps=MAX_STEPS):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question["prompt"]},
    ]
    answer, tools_used = run_agent(client, model, messages, _quiet, max_steps=max_steps)
    result = grade_answer(question, answer, tools_used)
    return {
        "question_id": question["id"],
        "category": question["category"],
        "score": result["score"],
        "passed": result["passed"],
        "detail": result["detail"],
        "tools_used": list(tools_used),
        "answer": answer or "",
        "messages": messages,
    }


def keep(trajectory, min_score=MIN_SCORE):
    return bool(trajectory["answer"]) and trajectory["score"] >= min_score


def _clean_messages(messages):
    cleaned = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content")
        item = {
            "role": role,
            "content": content if isinstance(content, str) else ("" if content is None else str(content)),
        }
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if calls:
                fixed = []
                for call in calls:
                    function = call.get("function", {}) if isinstance(call, dict) else {}
                    arguments = function.get("arguments") or {}
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            arguments = {}
                    fixed.append({
                        "function": {
                            "name": function.get("name", ""),
                            "arguments": arguments,
                        }
                    })
                item["tool_calls"] = fixed
        cleaned.append(item)
    return cleaned


def to_example(trajectory):
    return {"messages": _clean_messages(trajectory["messages"])}


def _transient(exc):
    text = str(exc)
    return text.startswith("Request to Ollama timed out") or text.startswith("Ollama returned HTTP 5")


def collect(client, model, questions, min_score=MIN_SCORE, on_event=None, sleep=0.0,
            writer=None, limit=0):
    kept = []
    tried = 0
    total = len(questions)
    for index, question in enumerate(questions, 1):
        if limit and len(kept) >= limit:
            break
        try:
            trajectory = sample_trajectory(client, model, question)
        except OllamaError as exc:
            if _transient(exc):
                if on_event:
                    on_event("progress", f"[{index}/{total}] {question['id']}: {exc} (skipped)")
                continue
            raise
        except Exception as exc:
            if on_event:
                on_event("progress", f"[{index}/{total}] {question['id']}: error ({exc})")
            continue
        tried += 1
        good = keep(trajectory, min_score)
        if on_event:
            mark = "kept" if good else "skipped"
            on_event(
                "progress",
                f"[{index}/{total}] {trajectory['question_id']}: "
                f"score {trajectory['score']} ({mark})",
            )
        if good:
            kept.append(trajectory)
            if writer is not None:
                writer.add(trajectory)
        if sleep > 0:
            time.sleep(sleep)
    return kept, tried


def _norm(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _load_seen(path):
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for message in data.get("messages", []):
                    if message.get("role") == "user":
                        seen.add(_norm(message.get("content", "")))
    return seen


class JsonlWriter:
    """Incremental JSONL writer with prompt dedupe; safe against crashes mid-harvest."""

    def __init__(self, path, append=False):
        self.path = path
        self.seen = _load_seen(path) if append else set()
        self.handle = open(path, "a" if append else "w", encoding="utf-8")
        self.written = 0

    def add(self, trajectory):
        prompt = ""
        for message in trajectory["messages"]:
            if message.get("role") == "user":
                prompt = message.get("content", "")
                break
        key = _norm(prompt)
        if key in self.seen:
            return False
        self.seen.add(key)
        self.handle.write(json.dumps(to_example(trajectory), ensure_ascii=False) + "\n")
        self.handle.flush()
        self.written += 1
        return True

    def close(self):
        self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()


def write_jsonl(path, trajectories, append=False):
    with JsonlWriter(path, append=append) as writer:
        for trajectory in trajectories:
            writer.add(trajectory)
        return writer.written


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m trainer.rejection",
        description="Rejection-sampling dataset exporter: run the agent, keep perfect tool-using runs as JSONL training examples.",
    )
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama host URL.")
    parser.add_argument("--model", default=None, help="Ollama model tag (default: first available model).")
    parser.add_argument("--out", default=None, help="Output .jsonl path (default: rejection-<timestamp>.jsonl).")
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT,
        help=f"Questions per category, {MIN_COUNT}-{MAX_COUNT} (default: {DEFAULT_COUNT}).",
    )
    parser.add_argument(
        "--category", action="append", dest="categories",
        help="Only harvest this category (repeat the flag for several).",
    )
    parser.add_argument(
        "--min-score", type=int, default=MIN_SCORE, choices=VALID_SCORES,
        help="Minimum grade to keep a run (100 = perfect, 50 = correct but missing tools).",
    )
    parser.add_argument("--append", action="store_true", help="Append to the file, skipping prompts already in it.")
    parser.add_argument("--limit", type=int, default=0, help="Stop after keeping this many examples (0 = no limit).")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to pause between questions.")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds to wait for each Ollama turn (default 180).")
    args = parser.parse_args(argv)

    count = max(MIN_COUNT, min(MAX_COUNT, int(args.count)))
    client = OllamaClient(args.host, timeout=args.timeout)
    model = args.model
    if not model:
        names = client.list_models()
        if not names:
            sys.exit("No Ollama models found. Is 'ollama serve' running?")
        model = names[0]
        print(f"Using model: {model}")

    questions = build_questions(count)
    if args.categories:
        wanted = {c.strip() for c in args.categories}
        unknown = wanted - set(CATEGORIES)
        if unknown:
            sys.exit("Unknown category: " + ", ".join(sorted(unknown)))
        questions = [q for q in questions if q["category"] in wanted]
    if not questions:
        sys.exit("No questions matched the given filters.")

    print(f"Sampling {len(questions)} question(s) with {model}...")

    def on_event(kind, text):
        print(text)

    out = args.out or time.strftime("rejection-%Y%m%d-%H%M%S.jsonl")
    writer = JsonlWriter(out, append=args.append)
    try:
        kept, tried = collect(
            client, model, questions,
            min_score=args.min_score, on_event=on_event, sleep=args.sleep,
            writer=writer, limit=args.limit,
        )
    except OllamaError as exc:
        writer.close()
        print(f"Stopped after writing {writer.written} example(s) to {out}", file=sys.stderr)
        sys.exit(str(exc))
    written = writer.written
    writer.close()

    print(f"Graded {tried} run(s), kept {len(kept)}; wrote {written} example(s) to {out}")
    per_category = {}
    for trajectory in kept:
        per_category[trajectory["category"]] = per_category.get(trajectory["category"], 0) + 1
    for category in CATEGORIES:
        if per_category.get(category):
            print(f"  {category}: {per_category[category]}")


if __name__ == "__main__":
    main()

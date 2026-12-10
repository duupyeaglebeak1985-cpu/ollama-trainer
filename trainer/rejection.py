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


def collect(client, model, questions, min_score=MIN_SCORE, on_event=None, sleep=0.0):
    kept = []
    tried = 0
    total = len(questions)
    for index, question in enumerate(questions, 1):
        try:
            trajectory = sample_trajectory(client, model, question)
        except OllamaError:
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
        if sleep > 0:
            time.sleep(sleep)
    return kept, tried


def _norm(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def write_jsonl(path, trajectories, append=False):
    seen = set()
    if append and os.path.exists(path):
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
    written = 0
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as fh:
        for trajectory in trajectories:
            prompt = ""
            for message in trajectory["messages"]:
                if message.get("role") == "user":
                    prompt = message.get("content", "")
                    break
            if _norm(prompt) in seen:
                continue
            seen.add(_norm(prompt))
            fh.write(json.dumps(to_example(trajectory), ensure_ascii=False) + "\n")
            written += 1
    return written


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
    args = parser.parse_args(argv)

    count = max(MIN_COUNT, min(MAX_COUNT, int(args.count)))
    client = OllamaClient(args.host)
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

    try:
        kept, tried = collect(
            client, model, questions,
            min_score=args.min_score, on_event=on_event, sleep=args.sleep,
        )
    except OllamaError as exc:
        sys.exit(str(exc))
    if args.limit and len(kept) > args.limit:
        kept = kept[: args.limit]
    out = args.out or time.strftime("rejection-%Y%m%d-%H%M%S.jsonl")
    written = write_jsonl(out, kept, append=args.append)

    print(f"Graded {tried} run(s), kept {len(kept)}; wrote {written} example(s) to {out}")
    per_category = {}
    for trajectory in kept:
        per_category[trajectory["category"]] = per_category.get(trajectory["category"], 0) + 1
    for category in CATEGORIES:
        if per_category.get(category):
            print(f"  {category}: {per_category[category]}")


if __name__ == "__main__":
    main()

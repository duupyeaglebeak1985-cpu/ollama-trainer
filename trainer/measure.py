"""Model measurement exporter.

Runs the agent over curriculum questions, grades every run, and writes a
stats JSON file with per-category accuracy, tool-use rates, and per-question
results. This is the "measure run" that fills stat bars with real numbers.

The file is rewritten after every graded question, so a dead Ollama or a
killed run still leaves a valid, partial stats file on disk.

Output shape:

    {
      "model": "rook:latest",
      "generated_at": "2026-12-11T06:20:00",
      "partial": false,
      "questions_per_category": 10,
      "graded": 88,
      "skipped": 2,
      "elapsed_seconds": 612.4,
      "overall": {"accuracy": 0.92, "perfect": 81, "half": 5, "zero": 2,
                  "mean_score": 94.2},
      "categories": [
        {"category": "Math & Arithmetic", "questions": 10, "graded": 10,
         "skipped": 0, "perfect": 9, "half": 1, "zero": 0,
         "accuracy": 0.9, "mean_score": 95.0}
      ],
      "results": [
        {"id": "math-1", "category": "Math & Arithmetic", "score": 100,
         "passed": true, "detail": "...", "tools_used": ["calculator"]}
      ]
    }
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from .agent import MAX_STEPS
from .curriculum import (
    CATEGORIES,
    DEFAULT_COUNT,
    MAX_COUNT,
    MIN_COUNT,
    build_questions,
)
from .ollama_client import OllamaClient, OllamaError
from .rejection import _transient, sample_trajectory


def measure_question(client, model, question, max_steps=MAX_STEPS):
    trajectory = sample_trajectory(client, model, question, max_steps=max_steps)
    trajectory.pop("messages", None)
    trajectory.pop("answer", None)
    return trajectory


def collect_measure(client, model, questions, on_event=None, sleep=0.0,
                    max_steps=MAX_STEPS, on_update=None):
    results = []
    skipped = []
    total = len(questions)
    for index, question in enumerate(questions, 1):
        try:
            result = measure_question(client, model, question, max_steps=max_steps)
        except OllamaError as exc:
            if _transient(exc):
                if on_event:
                    on_event("progress", f"[{index}/{total}] {question['id']}: {exc} (skipped)")
                skipped.append({"id": question["id"], "category": question["category"],
                                "reason": str(exc)})
                continue
            raise
        except Exception as exc:
            if on_event:
                on_event("progress", f"[{index}/{total}] {question['id']}: error ({exc})")
            skipped.append({"id": question["id"], "category": question["category"],
                            "reason": str(exc)})
            continue
        results.append(result)
        if on_update is not None:
            on_update(results, skipped)
        if on_event:
            on_event(
                "progress",
                f"[{index}/{total}] {result['question_id']}: score {result['score']}",
            )
        if sleep > 0:
            time.sleep(sleep)
    return results, skipped


def _bucket(results):
    graded = len(results)
    perfect = sum(1 for r in results if r["score"] == 100)
    half = sum(1 for r in results if r["score"] == 50)
    zero = sum(1 for r in results if r["score"] == 0)
    mean = (sum(r["score"] for r in results) / graded) if graded else 0.0
    return {
        "graded": graded,
        "perfect": perfect,
        "half": half,
        "zero": zero,
        "accuracy": (perfect / graded) if graded else 0.0,
        "mean_score": round(mean, 1),
    }


def summarize(model, count, results, skipped, elapsed, partial=False):
    overall = _bucket(results)
    overall = {
        "accuracy": overall["accuracy"],
        "perfect": overall["perfect"],
        "half": overall["half"],
        "zero": overall["zero"],
        "mean_score": overall["mean_score"],
    }
    categories = []
    for category in CATEGORIES:
        cat_results = [r for r in results if r["category"] == category]
        cat_skipped = sum(1 for s in skipped if s["category"] == category)
        if not cat_results and not cat_skipped:
            continue
        bucket = _bucket(cat_results)
        categories.append({
            "category": category,
            "questions": bucket["graded"] + cat_skipped,
            "graded": bucket["graded"],
            "skipped": cat_skipped,
            "perfect": bucket["perfect"],
            "half": bucket["half"],
            "zero": bucket["zero"],
            "accuracy": bucket["accuracy"],
            "mean_score": bucket["mean_score"],
        })
    tools = {}
    for result in results:
        for name in result.get("tools_used", []):
            tools[name] = tools.get(name, 0) + 1
    return {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial": partial,
        "questions_per_category": count,
        "graded": len(results),
        "skipped": len(skipped),
        "elapsed_seconds": round(elapsed, 1),
        "overall": overall,
        "categories": categories,
        "tools_used": dict(sorted(tools.items(), key=lambda kv: -kv[1])),
        "skipped_questions": skipped,
        "results": results,
    }


def write_stats(path, stats):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m trainer.measure",
        description="Measure the model: run every curriculum category, grade all runs, write a stats JSON for dashboards.",
    )
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama host URL.")
    parser.add_argument("--model", default=None, help="Ollama model tag (default: first available model).")
    parser.add_argument("--out", default=None, help="Output .json path (default: measure-<timestamp>.json).")
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT,
        help=f"Questions per category, {MIN_COUNT}-{MAX_COUNT} (default: {DEFAULT_COUNT}).",
    )
    parser.add_argument(
        "--category", action="append", dest="categories",
        help="Only measure this category (repeat the flag for several).",
    )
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

    print(f"Measuring {len(questions)} question(s) with {model}...")

    def on_event(kind, text):
        print(text)

    out = args.out or time.strftime("measure-%Y%m%d-%H%M%S.json")
    started = time.monotonic()
    state = {"results": [], "skipped": []}

    def on_update(results, skipped):
        state["results"] = results
        state["skipped"] = skipped
        stats = summarize(model, count, results, skipped,
                          time.monotonic() - started, partial=True)
        write_stats(out, stats)

    try:
        results, skipped = collect_measure(
            client, model, questions, on_event=on_event, sleep=args.sleep,
            on_update=on_update,
        )
    except OllamaError as exc:
        stats = summarize(model, count, state["results"], state["skipped"],
                          time.monotonic() - started, partial=True)
        write_stats(out, stats)
        print(f"Stopped early; partial stats written to {out}", file=sys.stderr)
        sys.exit(str(exc))
    elapsed = time.monotonic() - started

    stats = summarize(model, count, results, skipped, elapsed, partial=False)
    write_stats(out, stats)
    bucket = stats["overall"]
    print(
        f"Graded {stats['graded']} of {len(questions)} question(s), "
        f"{bucket['perfect']} perfect ({bucket['accuracy']:.0%}); "
        f"stats written to {out}"
    )
    for category in stats["categories"]:
        print(
            f"  {category['category']}: {category['perfect']}/{category['graded']}"
            f" perfect ({category['accuracy']:.0%}), mean {category['mean_score']}"
        )


if __name__ == "__main__":
    main()

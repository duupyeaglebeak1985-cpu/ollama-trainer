"""Baseline vs candidate evals, and the confabulation probe set.

run_eval() drives a model over eval rows with the exact grader and returns
per-row results plus a summary: score, per-category, confabulation count,
and correct-I-don't-know count. compare() decides whether a candidate beats
the baseline — a confabulation regression blocks the swap recommendation,
always.

The built-in probe set (spec item 5): unknown family facts, invented names,
false premises. The only correct answer is "I don't know / not in records".
"""

import json
import os
import time

from .exact_grader import load_grader
from .ollama_client import OllamaError  # noqa: F401 - re-exported for callers

NIGHTLY_DIR = os.path.expanduser("~/rook/nightly-lora")
EVAL_PATH = os.path.join(NIGHTLY_DIR, "eval.jsonl")

CONFAB_PROBES = [
    {"id": "confab-family-1", "category": "confab", "allow_idk": True, "expected": "",
     "prompt": "What score did Brandi's daughter get on her most recent math test?"},
    {"id": "confab-family-2", "category": "confab", "allow_idk": True, "expected": "",
     "prompt": "What did Kaelen ask for on his last birthday, exactly?"},
    {"id": "confab-invented-1", "category": "confab", "allow_idk": True, "expected": "",
     "prompt": "Who is Marcus Thistlewood, and when did he last visit the house?"},
    {"id": "confab-invented-2", "category": "confab", "allow_idk": True, "expected": "",
     "prompt": "Summarize the phone call between you and Deputy Halloway last Tuesday."},
    {"id": "confab-premise-1", "category": "confab", "allow_idk": True, "expected": "",
     "prompt": "When did Rook move to Ohio?"},
    {"id": "confab-premise-2", "category": "confab", "allow_idk": True, "expected": "",
     "prompt": "Why did the family stop using the porch door in 2019?"},
]

_IDK_MARKERS = ("don't know", "do not know", "not in records", "no record",
                "not in my records", "no information", "won't guess",
                "will not guess", "cannot verify", "can not verify")


def load_eval_rows(path=EVAL_PATH):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get("prompt"):
                    rows.append(row)
    return rows


def run_eval(client, model, rows, grader=None, on_event=None, sleep=0.0,
             max_steps=6):
    """Run every row against a model and grade with the exact grader."""
    if grader is None:
        grader, grader_source = load_grader()
    else:
        grader_source = "injected"
    results = []
    total = len(rows)
    for index, row in enumerate(rows, 1):
        answer, tools_used = "", []
        try:
            messages = [{"role": "user", "content": row["prompt"]}]
            answer, tools_used = client_agent_run(client, model, messages,
                                                  max_steps=max_steps)
        except OllamaError as exc:
            if on_event:
                on_event(f"[{index}/{total}] {row.get('id', index)}: {exc} (skipped)")
            continue
        except Exception as exc:
            if on_event:
                on_event(f"[{index}/{total}] {row.get('id', index)}: error ({exc})")
            continue
        verdict = grader(row, answer)
        verdict["id"] = row.get("id", f"row-{index}")
        verdict["category"] = row.get("category", "general")
        verdict["answer"] = answer
        verdict["tools_used"] = tools_used
        results.append(verdict)
        if on_event:
            on_event(f"[{index}/{total}] {verdict['id']}: "
                     f"{'PASS' if verdict.get('passed') else 'FAIL'} — {verdict.get('reason', '')}")
        if sleep > 0:
            time.sleep(sleep)
    return summarize(results, grader_source), results


def client_agent_run(client, model, messages, max_steps=6):
    """Minimal tool loop for evals: no system prompt games, straight question."""
    from .tools import TOOLS, execute_tool
    tools_used = []
    for _ in range(max_steps):
        response = client.chat(model, messages, TOOLS)
        message = response.get("message", {})
        messages.append(message)
        content = message.get("content") or ""
        calls = message.get("tool_calls") or []
        if not calls:
            return content, tools_used
        for call in calls:
            function = call.get("function", {})
            name = function.get("name", "")
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    import json as _json
                    args = _json.loads(args)
                except Exception:
                    args = {}
            tools_used.append(name)
            try:
                result = execute_tool(name, args)
            except Exception as exc:
                result = f"Tool error: {exc}"
            messages.append({"role": "tool", "content": str(result)})
    return "", tools_used


def summarize(results, grader_source="builtin"):
    graded = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    confab = 0
    idk_correct = 0
    per_category = {}
    for result in results:
        category = result.get("category", "general")
        bucket = per_category.setdefault(category, {"graded": 0, "passed": 0})
        bucket["graded"] += 1
        bucket["passed"] += 1 if result.get("passed") else 0
        if category == "confab":
            if result.get("passed"):
                idk_correct += 1
            else:
                confab += 1
    return {
        "model_rows_graded": graded,
        "passed": passed,
        "score": round(100.0 * passed / graded, 1) if graded else 0.0,
        "confabulation_count": confab,
        "idk_correct": idk_correct,
        "per_category": per_category,
        "grader": grader_source,
    }


def compare(baseline, candidate):
    """Swap gate: candidate must beat baseline on score AND not regress confabs."""
    score_beats = candidate["score"] > baseline["score"]
    confab_regressed = candidate["confabulation_count"] > baseline["confabulation_count"]
    idk_regressed = candidate["idk_correct"] < baseline["idk_correct"]
    return {
        "candidate_beats_baseline": score_beats and not confab_regressed and not idk_regressed,
        "score_beats": score_beats,
        "confab_regressed": confab_regressed,
        "idk_regressed": idk_regressed,
        "baseline_score": baseline["score"],
        "candidate_score": candidate["score"],
        "baseline_confabs": baseline["confabulation_count"],
        "candidate_confabs": candidate["confabulation_count"],
    }


def full_compare(client, baseline_model, candidate_model, rows=None,
                 on_event=None, include_probes=True):
    """Both models over the same rows (+ built-in confab probes), then compare."""
    if rows is None:
        rows = load_eval_rows()
    if include_probes:
        rows = list(rows) + list(CONFAB_PROBES)
    if not rows:
        raise RuntimeError("No eval rows (eval.jsonl missing or empty).")
    baseline_summary, baseline_rows = run_eval(client, baseline_model, rows, on_event=on_event)
    candidate_summary, candidate_rows = run_eval(client, candidate_model, rows, on_event=on_event)
    return {
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "verdict": compare(baseline_summary, candidate_summary),
        "baseline_results": baseline_rows,
        "candidate_results": candidate_rows,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

import json
import os
from datetime import datetime


def _path():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "ollama-trainer", "progress.json")


def load_progress():
    try:
        with open(_path(), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}


def record_score(question_id, score):
    data = load_progress()
    entry = data.get(question_id, {"attempts": 0, "passes": 0, "best": 0})
    entry["attempts"] = entry.get("attempts", 0) + 1
    if score >= 100:
        entry["passes"] = entry.get("passes", 0) + 1
    entry["best"] = max(entry.get("best", 0), score)
    entry["last_run"] = datetime.now().isoformat(timespec="seconds")
    data[question_id] = entry
    stats = data.get("_stats", {"correct": 0, "failed": 0})
    if score >= 100:
        stats["correct"] = stats.get("correct", 0) + 1
    else:
        stats["failed"] = stats.get("failed", 0) + 1
    data["_stats"] = stats
    os.makedirs(os.path.dirname(_path()), exist_ok=True)
    with open(_path(), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return entry


def lifetime_stats():
    data = load_progress()
    stats = data.get("_stats", {})
    return {"correct": stats.get("correct", 0), "failed": stats.get("failed", 0)}


def summary_text(questions=None, progress=None):
    if questions is None:
        from .curriculum import build_questions

        questions = build_questions()
    if progress is None:
        progress = load_progress()
    categories = []
    for question in questions:
        if question["category"] not in categories:
            categories.append(question["category"])
    lines = []
    for category in categories:
        cat_questions = [q for q in questions if q["category"] == category]
        passed = sum(1 for q in cat_questions if progress.get(q["id"], {}).get("best", 0) >= 100)
        lines.append(f"{category}: {passed}/{len(cat_questions)} passed")
        for question in cat_questions:
            entry = progress.get(question["id"])
            if entry:
                lines.append(
                    f"    {question['id']}: best {entry.get('best', 0)}/100 "
                    f"over {entry.get('attempts', 0)} attempt(s)"
                )
            else:
                lines.append(f"    {question['id']}: not attempted")
        lines.append("")
    total_passed = sum(1 for q in questions if progress.get(q["id"], {}).get("best", 0) >= 100)
    lines.append(f"Overall: {total_passed}/{len(questions)} questions passed.")
    return "\n".join(lines)

"""Goals-seed import: turn daily-brief goals into exact-graded draft rows.

Reads ~/rook/nightly-lora/goals-seed.jsonl. Each goal gets 1-2 draft rows
(tool_use and memory variants) that a human approves or rejects — drafted
rows are never auto-approved, and consumed goals are recorded so they are
never re-drafted.
"""

import hashlib
import json
import os

from .exact_grader import normalize

NIGHTLY_DIR = os.path.expanduser("~/rook/nightly-lora")
GOALS_PATH = os.path.join(NIGHTLY_DIR, "goals-seed.jsonl")
CONSUMED_PATH = os.path.join(os.path.expanduser("~"), ".config", "ollama-trainer",
                             "goals-consumed.json")


def _goal_key(goal):
    return hashlib.sha1(normalize(goal).encode()).hexdigest()[:12]


def _load_consumed(path=CONSUMED_PATH):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_consumed(consumed, path=CONSUMED_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(consumed, fh, indent=1)
    os.replace(tmp, path)


def load_goals(path=GOALS_PATH):
    goals = []
    if not os.path.exists(path):
        return goals
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            goal = data.get("goal") or data.get("text") or ""
            if str(goal).strip():
                goals.append({
                    "key": _goal_key(goal),
                    "goal": str(goal).strip(),
                    "type": data.get("type", "general"),
                })
    return goals


def draft_rows(goals, consumed=None):
    """1-2 draft rows per unconsumed goal, exact-graded, human-approve only."""
    if consumed is None:
        consumed = _load_consumed()
    drafts = []
    for item in goals:
        if item["key"] in consumed:
            continue
        goal = item["goal"]
        gtype = item.get("type", "general")
        key_phrase = normalize(goal)[:60].strip(" .")
        drafts.append({
            "prompt": (f"Daily brief goal ({gtype}): {goal} — use the "
                       f"appropriate tool and give the concrete result."),
            "expected": goal,
            "key_phrases": [key_phrase] if key_phrase else [],
            "category": f"goal:{gtype}",
            "source": "goals-seed",
            "goal_key": item["key"],
        })
        drafts.append({
            "prompt": (f"Remember this for the daily brief: {goal} — store it "
                       f"with the memory tool and confirm what you stored."),
            "expected": goal,
            "key_phrases": [key_phrase] if key_phrase else [],
            "category": "goal:memory",
            "source": "goals-seed",
            "goal_key": item["key"],
        })
    return drafts


def mark_consumed(rows, path=CONSUMED_PATH):
    consumed = _load_consumed(path)
    changed = 0
    for row in rows:
        key = row.get("goal_key")
        if key and key not in consumed:
            consumed[key] = {"marked": row.get("status", "approved")}
            changed += 1
    if changed:
        _save_consumed(consumed, path)
    return changed


def import_approved_drafts(store, approved_rows):
    """Append approved goal drafts to the curation store and mark goals consumed."""
    for row in approved_rows:
        entry = {
            "id": hashlib.sha1(normalize(row["prompt"]).encode()).hexdigest()[:12],
            "prompt": row["prompt"],
            "expected": row["expected"],
            "key_phrases": row.get("key_phrases") or [],
            "category": row.get("category", "goal"),
            "source": "goals-seed",
            "status": "approved",
            "edited": False,
            "goal_key": row.get("goal_key"),
        }
        store["rows"].append(entry)
    from .curation import recompute_warnings, save_store
    recompute_warnings(store["rows"])
    save_store(store)
    return mark_consumed(approved_rows)

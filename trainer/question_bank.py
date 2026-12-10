import json
import os
import re
from datetime import datetime


def _dir():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    path = os.path.join(base, "ollama-trainer", "question_sets")
    os.makedirs(path, exist_ok=True)
    return path


def _slug(name):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return slug or "set"


def save_set(name, questions):
    base = _slug(name)
    path = os.path.join(_dir(), base + ".json")
    counter = 1
    while os.path.exists(path):
        counter += 1
        path = os.path.join(_dir(), f"{base}_{counter}.json")
    payload = {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "questions": questions,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return os.path.basename(path)[:-5]


def list_sets():
    sets = []
    try:
        names = sorted(os.listdir(_dir()))
    except OSError:
        return sets
    for fname in names:
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(_dir(), fname), encoding="utf-8") as fh:
                payload = json.load(fh)
            sets.append(
                {
                    "name": payload.get("name", fname[:-5]),
                    "created": payload.get("created", ""),
                    "questions": payload.get("questions", []),
                }
            )
        except (OSError, json.JSONDecodeError):
            continue
    return sets


def load_set(name):
    path = os.path.join(_dir(), _slug(name) + ".json")
    if not os.path.exists(path):
        for entry in list_sets():
            if entry["name"] == name:
                return entry["questions"]
        return []
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("questions", [])


def delete_set(name):
    path = os.path.join(_dir(), _slug(name) + ".json")
    if os.path.exists(path):
        os.remove(path)
        return True
    for entry in list_sets():
        if entry["name"] == name:
            delete_set(entry["name"])
            return True
    return False

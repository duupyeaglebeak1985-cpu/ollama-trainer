import json
import os
import shutil

SEED_DIR = os.path.join(os.path.dirname(__file__), "datasets_seed")


def user_dir():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "ollama-trainer", "datasets")


def ensure_seeded():
    os.makedirs(user_dir(), exist_ok=True)
    for fname in os.listdir(SEED_DIR):
        target = os.path.join(user_dir(), fname)
        if not os.path.exists(target):
            shutil.copyfile(os.path.join(SEED_DIR, fname), target)


def all_datasets():
    datasets = {}
    try:
        ensure_seeded()
    except OSError:
        pass
    for directory in (SEED_DIR, user_dir()):
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for fname in names:
            if not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(directory, fname), encoding="utf-8") as fh:
                    datasets[fname[:-5]] = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
    return datasets


def parse_text(text):
    """Parse dataset text: a full JSON object, or 'key: value' lines."""
    try:
        loaded = json.loads(text)
    except (ValueError, TypeError):
        loaded = None
    if isinstance(loaded, dict):
        mapping = {}
        for key, value in loaded.items():
            key = str(key).strip().lower()
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            value = str(value).strip()
            if key and value:
                mapping[key] = value
        return mapping
    mapping = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line in ("{", "}"):
            continue
        for separator in (":", "="):
            if separator in line:
                key, value = line.split(separator, 1)
                key = key.strip()
                if key.startswith("{"):
                    key = key[1:]
                key = key.strip().strip('"').strip("'").strip().lower()
                value = value.strip().rstrip(",;}").strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                    value = value[1:-1].strip()
                if key and value:
                    mapping[key] = value
                break
    return mapping


def is_user(name):
    return os.path.exists(os.path.join(user_dir(), name + ".json"))


def save_user(name, mapping):
    os.makedirs(user_dir(), exist_ok=True)
    path = os.path.join(user_dir(), name + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2, ensure_ascii=False)


def delete_user(name):
    path = os.path.join(user_dir(), name + ".json")
    if os.path.exists(path):
        os.remove(path)

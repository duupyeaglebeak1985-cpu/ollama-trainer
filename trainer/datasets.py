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

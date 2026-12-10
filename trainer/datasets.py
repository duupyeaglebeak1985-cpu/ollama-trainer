import json
import os
import re
import shutil

SEED_DIR = os.path.join(os.path.dirname(__file__), "datasets_seed")
VALUE_CAP = 1200
MAX_ENTRIES = 400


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


def _slugify(text, limit=48):
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:limit].rstrip("_")


def _dedupe(entries, key):
    base, n = key, 2
    while key in entries:
        key = f"{base}_{n}"
        n += 1
    return key


def unique_name(filename):
    """A dataset name for an artifact filename that never shadows a built-in."""
    name = _slugify(os.path.splitext(os.path.basename(filename))[0]) or "artifact"
    if os.path.exists(os.path.join(SEED_DIR, name + ".json")):
        name = "artifact_" + name
    return name


def _heading_of(line):
    stripped = line.strip()
    if stripped.startswith("#") and len(stripped) > 1:
        return stripped.lstrip("#").strip()
    if (stripped.startswith("**") and stripped.endswith("**")
            and len(stripped) > 4 and stripped.count("**") == 2):
        return stripped.strip("*").strip()
    return ""


def _clean_line(line):
    return line.strip().lstrip("-*• ").strip()


def _condense(lines, cap=VALUE_CAP):
    parts = [_clean_line(line) for line in lines]
    return " | ".join(part for part in parts if part)[:cap]


def entries_from_text(text, source="", kind="document"):
    """Turn artifact text into lookup dataset entries.

    Order of attempts: JSON object, then 'key: value' lines, then markdown
    headings as sections, then bullet lists, then paragraph chunks.
    """
    entries = {}
    if source:
        entries["source"] = f"{source} - {kind}"
    body = (text or "").strip()
    if kind != "document" or not body:
        return entries

    parsed = parse_text(body)
    parsed.pop("source", None)
    if len(parsed) >= 3:
        for key, value in parsed.items():
            if len(entries) >= MAX_ENTRIES:
                entries["truncated"] = "true - entry cap reached"
                break
            entries[key] = value[:VALUE_CAP]
        return entries

    lines = body.splitlines()
    nonempty = sum(1 for line in lines if line.strip())
    headings = [(i, _heading_of(line)) for i, line in enumerate(lines) if _heading_of(line)]
    if len(headings) >= 2:
        for idx, (start, heading) in enumerate(headings):
            if len(entries) >= MAX_ENTRIES:
                entries["truncated"] = "true - entry cap reached"
                break
            end = headings[idx + 1][0] if idx + 1 < len(headings) else len(lines)
            value = _condense(lines[start + 1:end])
            if not value:
                continue
            key = _dedupe(entries, _slugify(heading) or "section")
            entries[key] = value
        if len(entries) > 1:
            return entries

    markers = ("- ", "* ", "• ")
    bullets = [line for line in lines if line.strip().startswith(markers)]
    if len(bullets) >= 3 and nonempty and len(bullets) / nonempty >= 0.5:
        item = None
        for line in lines:
            if not line.strip():
                continue
            if line.strip().startswith(markers):
                item = _clean_line(line)[:VALUE_CAP]
                key = _dedupe(entries, f"item_{len(entries):03d}")
                if len(entries) >= MAX_ENTRIES:
                    entries["truncated"] = "true - entry cap reached"
                    break
                entries[key] = item
            elif item is not None:
                item = (item + " " + _clean_line(line)).strip()[:VALUE_CAP]
                entries[key] = item
        return entries

    chunks, current, size = [], [], 0
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if size and size + len(paragraph) > 800:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(paragraph)
        size += len(paragraph)
    if current:
        chunks.append("\n".join(current))
    for index, chunk in enumerate(chunks, 1):
        if len(entries) >= MAX_ENTRIES:
            entries["truncated"] = "true - entry cap reached"
            break
        entries[f"part_{index:03d}"] = " ".join(chunk.split())[:VALUE_CAP]
    return entries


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

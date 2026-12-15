"""Dataset curation: import JSONL, approve/reject/edit rows, export approved only.

Nothing trains until a human approves it: rows imported from any source
(harvest JSONL, nightly dataset, family-training) start as `pending` and the
export only ever emits `approved` rows. Every edit backs the store up first.

Warnings computed per row:
  duplicate  - same normalized prompt as another row
  empty      - no expected answer / no key phrases -> cannot exact-grade
  think-leak - think tags in the prompt or expected text
  sensitive  - matches a sensitive-pattern (secrets/conflict/daughter detail)

Store: ~/.config/ollama-trainer/curation.json (mode 600, .bak before writes).
"""

import hashlib
import json
import os
import shutil
import time

from .exact_grader import has_think_leak, normalize

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "ollama-trainer")
STORE_PATH = os.path.join(CONFIG_DIR, "curation.json")
BACKUP_PATH = os.path.join(CONFIG_DIR, "curation.json.bak")

DEFAULT_SENSITIVE_PATTERNS = (
    "secret", "conflict", "daughter", "password", "ssn", "social security",
    "credit card", "bank account",
)


def _row_id(row):
    digest = hashlib.sha1(normalize(row.get("prompt", "")).encode()).hexdigest()[:12]
    return digest or hashlib.sha1(str(time.time()).encode()).hexdigest()[:12]


def _sensitive(text, patterns):
    lowered = str(text or "").lower()
    return sorted({p for p in patterns if p in lowered})


def _from_export(data):
    """Accept both flat rows and harvest-style {messages: [...]} lines."""
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("messages"), list):
        prompt = ""
        for message in data["messages"]:
            if message.get("role") == "user":
                prompt = message.get("content", "")
                break
        row = {"prompt": prompt, "expected": "", "source": "harvest"}
        row.setdefault("has_trajectory", True)
        return row
    if data.get("prompt") is not None:
        row = {
            "prompt": data.get("prompt", ""),
            "expected": data.get("expected", ""),
            "key_phrases": data.get("key_phrases") or data.get("phrases") or [],
            "category": data.get("category", ""),
            "numeric": bool(data.get("numeric")),
            "allow_idk": bool(data.get("allow_idk")),
            "source": data.get("source", ""),
        }
        return row
    return None


def load_store(path=STORE_PATH):
    if not os.path.exists(path):
        return {"rows": [], "curation_required": True}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_store(store, path=STORE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        shutil.copy2(path, BACKUP_PATH)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(store, fh, indent=1, ensure_ascii=False)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def recompute_warnings(rows, patterns=None):
    patterns = patterns or DEFAULT_SENSITIVE_PATTERNS
    seen_prompts = {}
    for row in rows:
        seen_prompts[normalize(row.get("prompt", ""))] = \
            seen_prompts.get(normalize(row.get("prompt", "")), 0) + 1
    for row in rows:
        warnings = []
        prompt = row.get("prompt", "")
        if not str(prompt).strip():
            warnings.append("empty-prompt")
        if not str(row.get("expected", "")).strip() and not (row.get("key_phrases") or []):
            warnings.append("no-expected")
        if has_think_leak(prompt) or has_think_leak(row.get("expected", "")) or \
                has_think_leak(" ".join(row.get("key_phrases") or [])):
            warnings.append("think-leak")
        hit = _sensitive(prompt, patterns) + _sensitive(row.get("expected", ""), patterns)
        if hit:
            warnings.append("sensitive:" + ",".join(hit))
        if seen_prompts.get(normalize(prompt), 0) > 1:
            warnings.append("duplicate")
        row["warnings"] = warnings
    return rows


def import_jsonl(path, store=None, source=None, patterns=None):
    if store is None:
        store = load_store()
    imported = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = _from_export(data)
            if row is None:
                continue
            row["source"] = source or row.get("source") or os.path.basename(path)
            row["status"] = "pending"
            row["id"] = _row_id(row)
            row.setdefault("edited", False)
            store["rows"].append(row)
            imported += 1
    recompute_warnings(store["rows"], patterns)
    save_store(store)
    return imported, store


def set_status(store, row_id, status):
    for row in store["rows"]:
        if row["id"] == row_id:
            row["status"] = status
            break
    save_store(store)
    return store


def edit_row(store, row_id, prompt=None, expected=None, key_phrases=None):
    for row in store["rows"]:
        if row["id"] == row_id:
            if prompt is not None:
                row["prompt"] = prompt
                row["edited"] = True
            if expected is not None:
                row["expected"] = expected
                row["edited"] = True
            if key_phrases is not None:
                row["key_phrases"] = key_phrases
                row["edited"] = True
            break
    recompute_warnings(store["rows"])
    save_store(store)
    return store


def export_approved(store, path):
    rows = [r for r in store["rows"] if r.get("status") == "approved"]
    if store.get("curation_required", True) and not rows:
        return 0, None
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            record = {
                "prompt": row["prompt"],
                "expected": row.get("expected", ""),
                "key_phrases": row.get("key_phrases") or [],
                "category": row.get("category", "curated"),
                "numeric": bool(row.get("numeric")),
                "allow_idk": bool(row.get("allow_idk")),
                "source": row.get("source", "curated"),
            }
            if row.get("has_trajectory") and row.get("messages"):
                record["messages"] = row["messages"]
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return len(rows), path


def file_md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summary(store):
    rows = store["rows"]
    return {
        "total": len(rows),
        "pending": sum(1 for r in rows if r.get("status") == "pending"),
        "approved": sum(1 for r in rows if r.get("status") == "approved"),
        "rejected": sum(1 for r in rows if r.get("status") == "rejected"),
        "warned": sum(1 for r in rows if r.get("warnings")),
    }

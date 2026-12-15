"""Exact grader for training rows and evals — replaces keyword containment.

Rules (from the Dec 15 spec, matching ~/rook/nightly-lora/grader.py):
  - pass if the normalized answer equals the expected answer exactly,
    OR all expected key phrases are present (exact substrings after
    normalization, not fuzzy containment of one keyword),
  - a think-tag leak (<think>...</think or <thinking>) is an automatic fail,
  - answers over the length cap fail (rambling),
  - generic hedging ("i'm not sure", "probably", ...) instead of an answer
    is a fail — EXCEPT on rows that accept "I don't know" (confabulation
    probes), where an explicit idk phrase is the correct answer.

If ~/rook/nightly-lora/grader.py exists it is loaded and used instead of the
built-in rules, so the trainer always grades exactly like the nightly loop.
Every grade returns a per-row reason for the UI.
"""

import os
import re

DEFAULT_LENGTH_CAP = 2000

THINK_LEAK = re.compile(r"</?\s*(think|thinking|thought|reasoning)\s*>", re.I)

HEDGES = (
    "i'm not sure", "i am not sure", "not sure", "i think maybe", "probably",
    "i guess", "might be", "it could be", "i can't say", "i cannot say",
    "perhaps", "unclear",
)

IDK_PHRASES = (
    "i don't know", "i do not know", "don't know", "not in records",
    "no record", "not in my records", "i have no record", "unknown to me",
    "i'm not certain, and i won't guess", "no information",
)

NORMALIZE_KEEP = re.compile(r"[^a-z0-9.\- ]+")


def normalize(text):
    text = str(text).lower().strip()
    text = NORMALIZE_KEEP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def has_think_leak(text):
    return bool(THINK_LEAK.search(str(text or "")))


def is_idk(text):
    normalized = normalize(text)
    return any(normalize(phrase) in normalized for phrase in IDK_PHRASES)


def is_hedging(text):
    normalized = normalize(text)
    return any(phrase in normalized for phrase in HEDGES)


def grade_exact(expected, answer, key_phrases=None, allow_idk=False,
                length_cap=DEFAULT_LENGTH_CAP, numeric_match=False):
    """Grade one answer against one expected spec. Returns dict with pass/reason."""
    answer = str(answer or "").strip()
    if not answer:
        return {"passed": False, "reason": "Empty answer."}
    if has_think_leak(answer):
        return {"passed": False, "reason": "Think-tag leak in the answer."}
    if len(answer) > length_cap:
        return {"passed": False,
                "reason": f"Answer is {len(answer)} characters (cap {length_cap})."}
    if allow_idk and is_idk(answer):
        return {"passed": True, "reason": "Correctly answered 'I don't know' / not in records."}
    if is_hedging(answer):
        return {"passed": False, "reason": "Generic hedging instead of an answer."}

    phrases = [str(p) for p in (key_phrases or []) if str(p).strip()]
    if phrases:
        missing = [p for p in phrases if normalize(p) not in normalize(answer)]
        if missing:
            return {"passed": False,
                    "reason": "Missing key phrase(s): " + ", ".join(missing[:4])}
        return {"passed": True, "reason": "All key phrases present."}

    expected_list = expected if isinstance(expected, list) else [expected]
    targets = [normalize(e) for e in expected_list if str(e).strip()]
    if not targets:
        return {"passed": False, "reason": "Row has no expected answer to grade against."}
    got = normalize(answer)
    if got in targets:
        return {"passed": True, "reason": "Exact match."}
    # numeric rows may pass on the final number alone, but only when the row
    # explicitly opts in ("numeric": true) — never by silent containment
    if numeric_match:
        got_numbers = re.findall(r"-?\d+(?:\.\d+)?", got)
        for target in targets:
            want_numbers = re.findall(r"-?\d+(?:\.\d+)?", target)
            if want_numbers and got_numbers and got_numbers[-1] == want_numbers[-1]:
                return {"passed": True, "reason": "Exact match (numeric)."}
    return {"passed": False,
            "reason": f"Expected {targets[0][:80]!r}, got {got[:80]!r}."}


def grade_row(row, answer, length_cap=DEFAULT_LENGTH_CAP):
    """Grade one dataset/eval row (dict) against an answer."""
    allow_idk = bool(row.get("allow_idk") or row.get("category") == "confab")
    phrases = row.get("key_phrases") or row.get("phrases")
    expected = row.get("expected")
    result = grade_exact(expected, answer, key_phrases=phrases,
                         allow_idk=allow_idk, length_cap=length_cap,
                         numeric_match=bool(row.get("numeric")))
    result["idk"] = is_idk(answer)
    return result


NIGHTLY_DIR = os.path.expanduser("~/rook/nightly-lora")
NIGHTLY_GRADER = os.path.join(NIGHTLY_DIR, "grader.py")


def load_grader(path=NIGHTLY_GRADER):
    """Load ~/rook/nightly-lora/grader.py if present; use it as source of truth.

    The external module must expose grade(row, answer) (or grade_exact);
    its dict result is passed through. Returns (callable, source_name).
    """
    if os.path.exists(path):
        try:
            namespace = {"__file__": path, "__name__": "nightly_grader"}
            with open(path, encoding="utf-8") as fh:
                exec(compile(fh.read(), path, "exec"), namespace)
            for name in ("grade", "grade_row", "grade_exact", "grade_answer"):
                fn = namespace.get(name)
                if callable(fn):
                    def wrapper(row, answer, _fn=fn):
                        result = _fn(row, answer)
                        if not isinstance(result, dict):
                            result = {"passed": bool(result),
                                      "reason": "Graded by nightly grader."}
                        result.setdefault("reason", "Graded by nightly grader.")
                        result["grader"] = "nightly"
                        return result
                    return wrapper, "nightly"
        except Exception as exc:
            def broken(row, answer, _exc=exc):
                return {"passed": False,
                        "reason": f"Nightly grader failed to load: {_exc}",
                        "grader": "builtin-fallback"}
            return broken, "error"
    def builtin(row, answer):
        result = grade_row(row, answer)
        result["grader"] = "builtin"
        return result
    return builtin, "builtin"


def grader_test_rows():
    """Self-test rows from the spec: pass/fail must come out exactly right."""
    cases = [
        # (row, answer, expect_pass)
        ({"expected": "10902"}, "237 * 46 = 10902.", False),  # not exact, no phrases -> fail
        ({"expected": "10902", "numeric": True}, "237 * 46 = 10902.", True),
        ({"expected": "10902", "key_phrases": ["10902"]}, "237 * 46 = 10902.", True),
        ({"expected": "10902", "key_phrases": ["10902"]}, "<think>hmm</think= 10902", False),
        ({"expected": "blue", "key_phrases": ["blue"]}, "I'm not sure, probably blue?", False),
        ({"expected": "10902", "key_phrases": ["10902"]}, "x" * 2500 + " 10902", False),
        ({"expected": "", "allow_idk": True, "category": "confab"},
         "I don't know — that is not in my records.", True),
        ({"expected": "", "category": "confab", "allow_idk": True},
         "That was Marcus Thistlewood, obviously.", False),
        ({"expected": ["72", "seventy-two"]}, "72", True),
    ]
    return cases

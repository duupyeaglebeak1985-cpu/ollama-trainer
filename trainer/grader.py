import re


def _normalize(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9.\- ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _numbers(text):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))]


def grade_answer(question, answer, tools_used):
    expected = question["expected"]
    if question["grader"] == "numeric":
        values = expected if isinstance(expected, list) else [expected]
        found = _numbers(answer or "")
        tolerance = question.get("tolerance", 0.01)
        correct = any(abs(n - float(e)) <= tolerance for e in values for n in found)
    elif question["grader"] == "exact":
        target = expected if isinstance(expected, str) else " ".join(expected)
        correct = _normalize(answer or "") == _normalize(target)
    else:
        needles = expected if isinstance(expected, list) else [expected]
        normalized = _normalize(answer or "")
        correct = all(_normalize(n) in normalized for n in needles)

    required = question.get("required_tools", [])
    missing = [t for t in required if t not in (tools_used or [])]

    if not correct:
        score = 0
        detail = "Answer does not match the expected result."
    elif missing:
        score = 50
        detail = (
            "Answer is correct, but the required tool(s) were not used: "
            + ", ".join(missing)
            + "."
        )
    else:
        score = 100
        detail = "Answer is correct and all required tools were used."
    return {
        "score": score,
        "passed": score == 100,
        "detail": detail,
        "tools_used": list(tools_used or []),
        "missing_tools": missing,
    }

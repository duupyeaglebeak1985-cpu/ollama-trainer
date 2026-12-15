"""Verification for the Dec 15 upgrade spec (run: python3 tests/test_upgrade.py)."""
import json
import os
import tempfile

from trainer import curation as cur
from trainer.exact_grader import grader_test_rows, grade_row, load_grader
from trainer import goals as goals_mod


def write(tmpdir, name, rows):
    path = os.path.join(tmpdir, name)
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def test_grader_rows():
    for row, answer, want in grader_test_rows():
        result = grade_row(row, answer)
        assert result["passed"] == want, (row, answer, result)
    print("PASS  grader test rows (9/9 as specified) | source:", load_grader()[1])


def test_curation_roundtrip():
    tmpdir = tempfile.mkdtemp()
    rows = [
        {"prompt": "What is 237 * 46? Answer with just the number.",
         "expected": "10902", "key_phrases": ["10902"], "source": "nightly"},
        {"prompt": "What is 12 + 13? Answer with just the number.",
         "expected": "25", "key_phrases": ["25"], "source": "nightly"},
    ]
    src = write(tmpdir, "in.jsonl", rows)
    imported, _ = cur.import_jsonl(src, {"rows": [], "curation_required": True})
    assert imported == 2

    imported_dup, _ = cur.import_jsonl(src, cur.load_store())
    all_rows = cur.load_store()["rows"]
    flagged = {r["prompt"] for r in all_rows if "duplicate" in r["warnings"]}
    assert imported_dup == 2 and len(all_rows) == 4 and len(flagged) == 2

    bad = write(tmpdir, "bad.jsonl", [{
        "prompt": "Recall " + chr(60) + "think>" + "plan" + chr(60) + "/think>" + " hallway leak",
        "expected": "",
        "source": "family-training",
    }])
    cur.import_jsonl(bad, cur.load_store())
    last = cur.load_store()["rows"][-1]
    assert "think-leak" in last["warnings"] and "no-expected" in last["warnings"]

    sensitive = write(tmpdir, "sens.jsonl", [{
        "prompt": "Where does the daughter keep her secrets?",
        "expected": "the vault", "key_phrases": ["vault"], "source": "x",
    }])
    cur.import_jsonl(sensitive, cur.load_store())
    last = cur.load_store()["rows"][-1]
    assert any(w.startswith("sensitive:") for w in last["warnings"]), last["warnings"]

    store = cur.load_store()
    for row in store["rows"]:
        if row["prompt"].startswith("What is 237") and row["source"] == "nightly" \
                and row["status"] != "approved":
            cur.set_status(store, row["id"], "approved")
            break
    out = os.path.join(tmpdir, "out.jsonl")
    count, written = cur.export_approved(cur.load_store(), out)
    assert count == 1 and written == out

    cur.import_jsonl(out, cur.load_store())
    store3 = cur.load_store()
    for row in store3["rows"]:
        if row["prompt"].startswith("What is 237") and row["source"] == "nightly" \
                and row["status"] != "approved":
            cur.set_status(store3, row["id"], "approved")
    out2 = os.path.join(tmpdir, "out2.jsonl")
    cur.export_approved(cur.load_store(), out2)
    # roundtrip invariant: export -> import -> export is byte-identical,
    # and the exported rows carry the same prompt/expected/phrases as the source
    assert cur.file_md5(out) == cur.file_md5(out2)
    exported_rows = [json.loads(line) for line in open(out)]
    assert exported_rows[0]["prompt"] == rows[0]["prompt"]
    assert exported_rows[0]["expected"] == rows[0]["expected"]
    assert exported_rows[0]["key_phrases"] == rows[0]["key_phrases"]
    print("PASS  curation: import, duplicates, think-leak/sensitive warnings, "
          "approve-gated export, roundtrip md5 stable")


def test_goals():
    tmpdir = tempfile.mkdtemp()
    goals_path = os.path.join(tmpdir, "goals-seed.jsonl")
    with open(goals_path, "w") as fh:
        fh.write(json.dumps({"goal": "Check the disk space on the vault drive",
                             "type": "tool_use"}) + "\n")
        fh.write(json.dumps({"goal": "Remember Lyssara's next letter deadline",
                             "type": "memory"}) + "\n")
    goals = goals_mod.load_goals(goals_path)
    assert len(goals) == 2
    drafts = goals_mod.draft_rows(goals)
    assert len(drafts) == 4  # 2 rows per goal
    consumed = goals_mod.mark_consumed(drafts, os.path.join(tmpdir, "consumed.json"))
    assert consumed == 2
    again = goals_mod.draft_rows(goals, goals_mod._load_consumed(
        os.path.join(tmpdir, "consumed.json")))
    assert again == []
    print("PASS  goals-seed: 2 goals -> 4 drafts, consumed goals never re-drafted")


def test_nightly_status():
    from trainer import nightly
    report = nightly.status()
    assert report["schedule"] == "01:00"
    assert "next_run" in report and "guard" in report
    assert report["guard"]["blocked"] is not None
    print("PASS  nightly status: schedule", report["schedule"],
          "| next", report["next_run"], "| guard:", report["guard"]["reason"])


def test_confab_probes():
    from trainer.evals import CONFAB_PROBES
    assert all(p.get("allow_idk") for p in CONFAB_PROBES)
    assert len(CONFAB_PROBES) >= 6
    print(f"PASS  confabulation probes: {len(CONFAB_PROBES)} built in, all allow_idk")


if __name__ == "__main__":
    test_grader_rows()
    test_curation_roundtrip()
    test_goals()
    test_nightly_status()
    test_confab_probes()
    print("ALL UPGRADE CHECKS PASS")

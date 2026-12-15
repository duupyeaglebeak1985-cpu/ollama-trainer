"""Web endpoints for the Dec 15 upgrade, registered into trainer.webapp.

POST endpoints (all token-gated like the rest of the webapp):
  /api/cur-import      {path}                       -> import JSONL into curation
  /api/cur-status      {id, status}                 -> approve/reject one row
  /api/cur-edit        {id, prompt, expected}       -> edit one row
  /api/cur-export      {path}                       -> export approved rows
  /api/cur-list        {}                           -> rows + summary
  /api/goals-import    {}                           -> draft goal rows, returns drafts
  /api/evals           {baseline, candidate}        -> baseline vs candidate (+confab probes)
  /api/nightly-status  {}                           -> schedule/guards/log/loss
  /api/nightly-run     {}                           -> guarded Run Now
  /api/nightly-abort   {} / {clear: true}           -> abort or clear abort
"""

from . import curation as cur
from . import goals as goals_mod
from . import nightly
from .evals import full_compare


def _api_cur_list(_body, _handler):
    store = cur.load_store()
    return {"rows": store["rows"][-500:], "summary": cur.summary(store)}


def _api_cur_import(body, _handler):
    path = (body.get("path") or "").strip()
    if not path:
        raise ValueError("Give a JSONL path to import.")
    store = cur.load_store()
    imported, store = cur.import_jsonl(os.path.expanduser(path), store)
    return {"imported": imported, "summary": cur.summary(store)}


def _api_cur_status(body, _handler):
    row_id = (body.get("id") or "").strip()
    status = (body.get("status") or "").strip()
    if status not in ("approved", "rejected", "pending"):
        raise ValueError("Status must be approved, rejected or pending.")
    store = cur.set_status(cur.load_store(), row_id, status)
    return {"summary": cur.summary(store)}


def _api_cur_edit(body, _handler):
    row_id = (body.get("id") or "").strip()
    store = cur.load_store()
    cur.edit_row(store, row_id,
                 prompt=body.get("prompt"), expected=body.get("expected"))
    return {"summary": cur.summary(store)}


def _api_cur_export(body, _handler):
    path = (body.get("path") or "").strip()
    if not path:
        raise ValueError("Give an export path.")
    store = cur.load_store()
    store["curation_required"] = bool(body.get("curation_required", True))
    count, written = cur.export_approved(store, os.path.expanduser(path))
    result = {"exported": count, "path": written}
    if written:
        result["md5"] = cur.file_md5(written)
    return result


def _api_goals_import(_body, _handler):
    goals = goals_mod.load_goals()
    drafts = goals_mod.draft_rows(goals)
    return {"goals": len(goals), "drafts": drafts}


def _api_goals_approve(body, _handler):
    rows = body.get("rows") or []
    if not rows:
        raise ValueError("No approved rows given.")
    store = cur.load_store()
    consumed = goals_mod.import_approved_drafts(store, rows)
    return {"approved": len(rows), "goals_consumed": consumed, "summary": cur.summary(store)}


def _api_evals(body, _handler):
    from .ollama_client import OllamaClient
    baseline = (body.get("baseline") or "rook:latest").strip()
    candidate = (body.get("candidate") or "").strip()
    if not candidate:
        raise ValueError("Give a candidate model tag.")
    report = full_compare(OllamaClient(), baseline, candidate, on_event=None)
    return {
        "baseline": report["baseline"],
        "candidate": report["candidate"],
        "verdict": report["verdict"],
    }


def _api_nightly_status(_body, _handler):
    return nightly.status()


def _api_nightly_run(_body, _handler):
    thread = nightly.run_now()
    return {"started": thread is not None}


def _api_nightly_abort(body, _handler):
    if body.get("clear"):
        nightly.clear_abort()
        return {"cleared": True}
    nightly.request_abort()
    return {"aborted": True}


import os  # noqa: E402  (used by cur endpoints above)


API_POST_UPGRADES = {
    "/api/cur-list": _api_cur_list,
    "/api/cur-import": _api_cur_import,
    "/api/cur-status": _api_cur_status,
    "/api/cur-edit": _api_cur_edit,
    "/api/cur-export": _api_cur_export,
    "/api/goals-import": _api_goals_import,
    "/api/goals-approve": _api_goals_approve,
    "/api/evals": _api_evals,
    "/api/nightly-status": _api_nightly_status,
    "/api/nightly-run": _api_nightly_run,
    "/api/nightly-abort": _api_nightly_abort,
}

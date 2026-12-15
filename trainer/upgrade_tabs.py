"""GUI tabs for the Dec 15 upgrade: Curation, Evals, Nightly.

Built as functions taking the app instance so app.py stays lean:
    from .upgrade_tabs import build_curation_tab, build_evals_tab, build_nightly_tab
"""

import json
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from . import curation as cur
from . import goals as goals_mod
from . import nightly
from .evals import CONFAB_PROBES, full_compare, load_eval_rows
from .theme import make_log

NIGHTLY_DIR = os.path.expanduser("~/rook/nightly-lora")


def build_curation_tab(app):
    tab = ttk.Frame(app.notebook)
    app.notebook.add(tab, text="Curation")
    tab.rowconfigure(1, weight=1)
    tab.columnconfigure(0, weight=1)

    bar = ttk.Frame(tab, padding=(8, 6))
    bar.grid(row=0, column=0, sticky="ew")
    ttk.Button(bar, text="Import JSONL", style="Accent.TButton",
               command=lambda: _import_jsonl(app)).pack(side="left")
    ttk.Button(bar, text="Import goals-seed",
               command=lambda: _import_goals(app)).pack(side="left", padx=4)
    ttk.Button(bar, text="Approve", command=lambda: _set_status(app, "approved")).pack(side="left")
    ttk.Button(bar, text="Reject", command=lambda: _set_status(app, "rejected")).pack(side="left", padx=4)
    ttk.Button(bar, text="Edit row", command=lambda: _edit_row(app)).pack(side="left")
    ttk.Button(bar, text="Export approved", command=lambda: _export_approved(app)).pack(side="left", padx=4)
    app.curation_required_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(bar, text="Curation required to train",
                    variable=app.curation_required_var).pack(side="left", padx=(10, 0))
    app.curation_summary_var = tk.StringVar(value="No rows loaded.")
    ttk.Label(bar, textvariable=app.curation_summary_var).pack(side="left", padx=10)

    columns = ("id", "status", "category", "warnings", "prompt", "expected")
    app.curation_tree = ttk.Treeview(tab, columns=columns, show="headings", height=18)
    widths = {"id": 90, "status": 70, "category": 110, "warnings": 200,
              "prompt": 420, "expected": 260}
    for col in columns:
        app.curation_tree.heading(col, text=col.title())
        app.curation_tree.column(col, width=widths.get(col, 120), anchor="w")
    app.curation_tree.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 4))
    scroll = ttk.Scrollbar(tab, command=app.curation_tree.yview)
    app.curation_tree.configure(yscrollcommand=scroll.set)
    scroll.grid(row=1, column=1, sticky="ns", pady=(0, 4))
    _refresh_curation(app)


def _refresh_curation(app):
    store = cur.load_store()
    app.curation_store = store
    tree = getattr(app, "curation_tree", None)
    if tree is None:
        return
    tree.delete(*tree.get_children())
    for row in store["rows"]:
        tree.insert("", "end", iid=row["id"], values=(
            row["id"], row.get("status", "pending"), row.get("category", ""),
            ", ".join(row.get("warnings", []))[:60],
            str(row.get("prompt", ""))[:160], str(row.get("expected", ""))[:100],
        ))
    info = cur.summary(store)
    app.curation_summary_var.set(
        f"{info['total']} rows: {info['pending']} pending / "
        f"{info['approved']} approved / {info['rejected']} rejected "
        f"({info['warned']} with warnings)")


def _import_jsonl(app):
    path = filedialog.askopenfilename(
        title="Import dataset JSONL",
        filetypes=[("JSONL", "*.jsonl"), ("All files", "*")])
    if not path:
        return
    store = cur.load_store()
    imported, store = cur.import_jsonl(path, store)
    _refresh_curation(app)
    app.status_var.set(f"Imported {imported} row(s) from {os.path.basename(path)} as pending.")


def _import_goals(app):
    goals = goals_mod.load_goals()
    if not goals:
        messagebox.showinfo(
            "Goals seed",
            f"No goals found at {goals_mod.GOALS_PATH} (file missing or empty).")
        return
    drafts = goals_mod.draft_rows(goals)
    approved = []
    for draft in drafts:
        answer = messagebox.askyesno(
            "Approve goal row",
            f"Category: {draft['category']}\n\nPrompt:\n{draft['prompt'][:400]}\n\n"
            f"Expected: {draft['expected'][:200]}\n\nApprove this row?")
        if answer:
            approved.append(draft)
    if approved:
        store = cur.load_store()
        consumed = goals_mod.import_approved_drafts(store, approved)
        _refresh_curation(app)
        app.status_var.set(
            f"{len(approved)} goal row(s) approved into curation; {consumed} goal(s) marked consumed.")


def _set_status(app, status):
    selection = app.curation_tree.selection()
    if not selection:
        app.status_var.set("Select a row first.")
        return
    store = cur.load_store()
    for row_id in selection:
        cur.set_status(store, row_id, status)
    _refresh_curation(app)


def _edit_row(app):
    selection = app.curation_tree.selection()
    if not selection:
        app.status_var.set("Select a row first.")
        return
    store = cur.load_store()
    row = next((r for r in store["rows"] if r["id"] == selection[0]), None)
    if row is None:
        return
    prompt = simpledialog.askstring("Edit prompt", "Prompt:",
                                    initialvalue=row.get("prompt", ""))
    if prompt is None:
        return
    expected = simpledialog.askstring("Edit expected", "Expected answer:",
                                      initialvalue=row.get("expected", ""))
    if expected is None:
        return
    cur.edit_row(store, row["id"], prompt=prompt, expected=expected)
    _refresh_curation(app)


def _export_approved(app):
    app.curation_store["curation_required"] = bool(app.curation_required_var.get())
    path = filedialog.asksaveasfilename(
        title="Export approved rows as", defaultextension=".jsonl",
        initialfile="curated-dataset.jsonl")
    if not path:
        return
    count, written = cur.export_approved(app.curation_store, path)
    if count:
        app.status_var.set(
            f"Exported {count} approved row(s) to {path} "
            f"(md5 {cur.file_md5(path)[:8]}).")
    else:
        app.status_var.set("No approved rows to export (curation required).")


def build_evals_tab(app):
    tab = ttk.Frame(app.notebook)
    app.notebook.add(tab, text="Evals")
    tab.rowconfigure(2, weight=1)
    tab.columnconfigure(0, weight=1)

    bar = ttk.Frame(tab, padding=(8, 6))
    bar.grid(row=0, column=0, sticky="ew")
    ttk.Label(bar, text="Baseline:").pack(side="left")
    app.eval_baseline_var = tk.StringVar(value="rook:latest")
    ttk.Entry(bar, textvariable=app.eval_baseline_var, width=18).pack(side="left", padx=(4, 10))
    ttk.Label(bar, text="Candidate:").pack(side="left")
    app.eval_candidate_var = tk.StringVar(value="")
    ttk.Entry(bar, textvariable=app.eval_candidate_var, width=18).pack(side="left", padx=4)
    ttk.Button(bar, text="Run comparison", style="Accent.TButton",
               command=lambda: _run_comparison(app)).pack(side="left", padx=(10, 0))
    app.eval_swap_btn = ttk.Button(bar, text="Swap candidate in", state="disabled",
                                   command=lambda: _swap_candidate(app))
    app.eval_swap_btn.pack(side="left", padx=8)
    app.eval_summary_var = tk.StringVar(
        value=f"Eval rows: {len(load_eval_rows())} + {len(CONFAB_PROBES)} confab probes.")
    ttk.Label(bar, textvariable=app.eval_summary_var).pack(side="left", padx=10)

    app.eval_log = make_log(tab)
    app.eval_log.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
    app.eval_running = False


def _run_comparison(app):
    if app.eval_running:
        app.status_var.set("A comparison is already running.")
        return
    baseline = app.eval_baseline_var.get().strip()
    candidate = app.eval_candidate_var.get().strip()
    if not baseline or not candidate:
        app.status_var.set("Set both a baseline and a candidate model tag.")
        return
    app.eval_running = True
    app.eval_swap_btn.configure(state="disabled")
    app.status_var.set("Running baseline vs candidate evals...")

    def worker():
        def on_event(text):
            app._emit("tlog", ("eval", text))
        try:
            report = full_compare(app.client, baseline, candidate, on_event=on_event)
        except Exception as exc:
            app.eval_running = False
            app._emit("error", ("evals", f"{type(exc).__name__}: {exc}"))
            return
        app.eval_running = False
        verdict = report["verdict"]
        app.eval_verdict = report
        app._emit("status",
                  f"Baseline {verdict['baseline_score']} vs candidate "
                  f"{verdict['candidate_score']} | confabs {verdict['baseline_confabs']}->"
                  f"{verdict['candidate_confabs']} | "
                  f"swap recommended: {verdict['candidate_beats_baseline']}")
        if verdict["candidate_beats_baseline"]:
            app.root.after(0, lambda: app.eval_swap_btn.configure(state="normal"))

    threading.Thread(target=worker, daemon=True).start()


def _swap_candidate(app):
    candidate = app.eval_candidate_var.get().strip()
    baseline = app.eval_baseline_var.get().strip()
    if not candidate:
        return
    answer = messagebox.askyesno(
        "Swap approval required",
        f"This will make {candidate} the active model:\n\n"
        f"  1. Copy {baseline} -> {baseline.split(':')[0]}:backup-<date> (old model preserved)\n"
        f"  2. Tag {candidate} -> {baseline}\n\n"
        f"rook:latest is never silently overwritten — the old model keeps a backup tag.\n\n"
        f"Approve swap?")
    if not answer:
        app.status_var.set("Swap cancelled — nothing changed.")
        return
    confirm = simpledialog.askstring("Confirm swap", "Type APPROVE to confirm:")
    if confirm != "APPROVE":
        app.status_var.set("Swap cancelled — confirmation did not match.")
        return
    try:
        import datetime
        stamp = datetime.date.today().isoformat()
        backup_tag = baseline.split(":")[0] + ":backup-" + stamp
        app.client.host  # ensure client exists
        import urllib.request
        for source, dest in ((baseline, backup_tag), (candidate, baseline)):
            payload = json.dumps({"source": source, "destination": dest}).encode()
            req = urllib.request.Request(app.client.host + "/api/copy",
                                         data=payload,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            urllib.request.urlopen(req, timeout=300)
        app.status_var.set(
            f"Swap done: old model preserved as {backup_tag}; {candidate} now answers as {baseline}.")
    except Exception as exc:
        app.status_var.set(f"Swap failed: {exc}")


def build_nightly_tab(app):
    tab = ttk.Frame(app.notebook)
    app.notebook.add(tab, text="Nightly")
    tab.rowconfigure(1, weight=1)
    tab.columnconfigure(0, weight=1)

    bar = ttk.Frame(tab, padding=(8, 6))
    bar.grid(row=0, column=0, sticky="ew")
    ttk.Button(bar, text="Refresh", style="Accent.TButton",
               command=lambda: _refresh_nightly(app)).pack(side="left")
    ttk.Button(bar, text="Run now", command=lambda: _nightly_run_now(app)).pack(side="left", padx=4)
    ttk.Button(bar, text="Abort", command=lambda: _nightly_abort(app)).pack(side="left")
    ttk.Button(bar, text="Clear abort", command=lambda: _nightly_clear_abort(app)).pack(side="left", padx=4)

    app.nightly_summary_var = tk.StringVar(value="Nightly LoRA — press Refresh.")
    ttk.Label(tab, textvariable=app.nightly_summary_var,
              padding=(8, 2)).grid(row=2, column=0, sticky="ew")
    app.nightly_log = make_log(tab)
    app.nightly_log.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
    _refresh_nightly(app)


def _refresh_nightly(app):
    report = nightly.status()
    guard = report["guard"]
    lines = [
        f"Schedule: {report['schedule']} (local) | next run {report['next_run']}",
        f"Last run: {report.get('last_run') or 'never'} ({report.get('last_result') or '-'})"
        f" | running: {report['running']} | retries used: {report.get('retries_used', 0)}",
        f"Guard: {guard['reason']}",
        f"Dataset: {'OK' if report['dataset_exists'] else 'MISSING'} | "
        f"Eval: {'OK' if report['eval_exists'] else 'MISSING'} | "
        f"Script: {'OK' if report['script_exists'] else 'MISSING (nightly runs outside the app)'}",
        f"Candidate: {report['candidate']['dir'] if report['candidate'] else 'none yet'}",
    ]
    if report.get("progress_pct") is not None:
        lines.append(f"Progress: {report['progress_pct']}%")
    app.nightly_summary_var.set(" | ".join(lines[:3]))
    log = getattr(app, "nightly_log", None)
    if log is not None:
        log.configure(state="normal")
        log.delete("1.0", "end")
        log.insert("end", "\n".join(lines) + "\n\n--- log tail ---\n" + report["tail"])
        if report.get("morning_report"):
            log.insert("end", "\n\n--- morning report ---\n" + report["morning_report"])
        log.configure(state="disabled")
    if report.get("loss_points"):
        app.status_var.set(
            f"Nightly loss curve (last {len(report['loss_points'])} points): "
            f"{report['loss_points'][0]} -> {report['loss_points'][-1]}")


def _nightly_run_now(app):
    thread = nightly.run_now(on_event=lambda text: app._emit("status", str(text)))
    if thread is None:
        app.status_var.set("Nightly run already in progress.")
        return
    app.status_var.set("Nightly run started (guarded, max 1 retry).")
    app.root.after(2000, lambda: _refresh_nightly(app))


def _nightly_abort(app):
    nightly.request_abort()
    app.status_var.set("Abort requested (ABORT file written; running process signalled).")
    _refresh_nightly(app)


def _nightly_clear_abort(app):
    nightly.clear_abort()
    app.status_var.set("Abort cleared.")
    _refresh_nightly(app)

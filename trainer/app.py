import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .agent import SYSTEM_PROMPT, run_agent
from .artifacts import load_artifact
from .curriculum import (
    CATEGORIES,
    DEFAULT_COUNT,
    MAX_COUNT,
    MIN_COUNT,
    build_questions,
    refresh_datasets,
)
from .datasets import (
    all_datasets,
    delete_user,
    entries_from_text,
    ensure_seeded,
    is_user,
    parse_text,
    save_user,
    unique_name,
)
from .grader import grade_answer
from .measure import collect_measure, summarize, write_stats
from .ollama_client import OllamaClient, OllamaError
from .progress import lifetime_stats, load_progress, record_score, summary_text
from .question_bank import delete_set, list_sets, save_set
from .question_gen import generate_from_text
from .rejection import JsonlWriter
from .rejection import collect as rejection_collect
from .theme import append_log, apply_theme, make_log, set_text


class TrainerApp:
    def __init__(self, root):
        self.root = root
        root.title("Ollama Tool-Use Trainer")
        root.geometry("1180x760")
        apply_theme(root)
        self.client = OllamaClient()
        ensure_seeded()
        self.messages = []
        self.learn_messages = []
        self.learn_context = None
        self.artifact = None
        self.artifact_dataset = None
        self.artifact_entries = None
        self.questions = build_questions(DEFAULT_COUNT)
        self.source = None
        self.pending_question = None
        self.selected_question = None
        self.last_answer = ""
        self.running = False
        self.learn_running = False
        self.rejection_running = False
        self.measure_running = False
        self.h2h_running = False
        self.h2h_results = {}
        self.h2h_question = None
        self.ds_editing = None
        self.ds_datasets = {}
        self.bank_sets = []
        self.events = queue.Queue()
        self._build()
        self._update_stats()
        self.root.after(100, self._poll)
        self._refresh_models()

    def _build(self):
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(8, 2)).pack(
            fill="x", side="bottom"
        )

        top = ttk.Frame(self.root, padding=(8, 6, 8, 2))
        top.pack(fill="x")
        ttk.Label(top, text="Model:").pack(side="left")
        self.model_var = tk.StringVar()
        self.model_box = ttk.Combobox(top, textvariable=self.model_var, width=24)
        self.model_box.pack(side="left", padx=(4, 8))
        ttk.Button(top, text="Refresh models", command=self._refresh_models).pack(side="left")
        ttk.Label(top, text="Host:").pack(side="left", padx=(12, 0))
        self.host_var = tk.StringVar(value=self.client.host)
        ttk.Entry(top, textvariable=self.host_var, width=24).pack(side="left", padx=4)
        ttk.Button(top, text="Set host", command=self._set_host).pack(side="left")
        self.stats_var = tk.StringVar(value="Lifetime: no results yet")
        ttk.Label(top, textvariable=self.stats_var, style="Head.TLabel").pack(side="right")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=(2, 4))
        self._build_trainer_tab()
        self._build_learn_tab()
        self._build_bank_tab()
        self._build_h2h_tab()
        self._build_datasets_tab()
        self._build_progress_tab()
        self._build_upgrade_tabs()

    def _build_upgrade_tabs(self):
        from .upgrade_tabs import build_curation_tab, build_evals_tab, build_nightly_tab
        build_curation_tab(self)
        build_evals_tab(self)
        build_nightly_tab(self)

    def _build_trainer_tab(self):
        self._trainer_frame = ttk.Frame(self.notebook)
        self.notebook.add(self._trainer_frame, text="Trainer")
        main = ttk.Panedwindow(self._trainer_frame, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, padding=6)
        ttk.Label(left, text="Categories", style="Head.TLabel").pack(anchor="w")
        self.cat_list = tk.Listbox(
            left, height=5, exportselection=False,
            bg="#18181b", fg="#ececec", selectbackground="#ff9f1c",
            selectforeground="#000", relief="flat", highlightthickness=0,
        )
        self.cat_list.pack(fill="x")
        self.cat_list.bind("<<ListboxSelect>>", self._on_category)
        ttk.Label(left, text="Questions", style="Head.TLabel").pack(anchor="w", pady=(10, 0))
        self.q_list = tk.Listbox(
            left, exportselection=False,
            bg="#18181b", fg="#ececec", selectbackground="#ff9f1c",
            selectforeground="#000", relief="flat", highlightthickness=0,
        )
        self.q_list.pack(fill="both", expand=True, pady=(2, 0))
        self.q_list.bind("<<ListboxSelect>>", self._on_question)

        scale_frame = ttk.Frame(left, padding=(0, 8, 0, 0))
        scale_frame.pack(fill="x")
        self.count_label = ttk.Label(scale_frame, text=f"Questions per category: {DEFAULT_COUNT}")
        self.count_label.pack(anchor="w")
        self.count_var = tk.DoubleVar(value=DEFAULT_COUNT)
        self.count_scale = ttk.Scale(
            scale_frame, from_=MIN_COUNT, to=MAX_COUNT, orient="horizontal",
            variable=self.count_var, command=self._on_scale_moved,
        )
        self.count_scale.pack(fill="x")
        self.count_scale.bind("<ButtonRelease-1>", self._on_scale_released)
        self.curriculum_btn = ttk.Button(
            left, text="Back to full curriculum", command=self._use_full_curriculum,
            state="disabled",
        )
        self.curriculum_btn.pack(fill="x", pady=(4, 0))
        main.add(left, weight=1)

        chat = ttk.Frame(main)
        chat.rowconfigure(0, weight=1)
        chat.columnconfigure(0, weight=1)
        self.log = make_log(chat)
        scroll = ttk.Scrollbar(chat, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scroll.grid(row=0, column=1, sticky="ns", pady=8, padx=(0, 8))

        bar = ttk.Frame(chat, padding=(8, 0, 8, 8))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        ttk.Button(bar, text="Run question", style="Accent.TButton",
                   command=self._run_question).pack(side="left")
        ttk.Button(bar, text="Grade", command=self._manual_grade).pack(side="left", padx=4)
        ttk.Button(bar, text="New chat", command=self._new_chat).pack(side="left")
        ttk.Button(bar, text="Harvest runs", command=self._rejection_export).pack(side="left", padx=4)
        ttk.Button(bar, text="Measure model", command=self._measure_export).pack(side="left")
        self.entry = ttk.Entry(bar)
        self.entry.pack(side="left", fill="x", expand=True, padx=(10, 4))
        self.entry.bind("<Return>", lambda _event: self._send_free())
        ttk.Button(bar, text="Send", command=self._send_free).pack(side="left")
        main.add(chat, weight=4)
        self._refresh_left()

    def _build_learn_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Learn")
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)

        controls = ttk.Frame(tab, padding=(8, 6))
        controls.grid(row=0, column=0, sticky="ew")
        ttk.Button(controls, text="Load file (photo / document)", style="Accent.TButton",
                   command=self._load_artifact).pack(side="left")
        self.file_var = tk.StringVar(value="No artifact loaded.")
        ttk.Label(controls, textvariable=self.file_var, style="Muted.TLabel").pack(
            side="left", padx=10, fill="x", expand=True
        )
        ttk.Button(controls, text="Learn this", command=self._learn_this).pack(side="left")
        self.gen_count_var = tk.IntVar(value=100)
        ttk.Label(controls, text="Questions:").pack(side="left", padx=(12, 2))
        ttk.Spinbox(controls, from_=5, to=200, increment=5, width=5,
                    textvariable=self.gen_count_var).pack(side="left")
        ttk.Button(controls, text="Auto-generate", command=self._generate_questions).pack(
            side="left", padx=4
        )

        panes = ttk.Panedwindow(tab, orient="vertical")
        panes.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        preview_frame = ttk.Labelframe(panes, text="Artifact")
        self.learn_preview = make_log(preview_frame)
        pscroll = ttk.Scrollbar(preview_frame, command=self.learn_preview.yview)
        self.learn_preview.configure(yscrollcommand=pscroll.set)
        self.learn_preview.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=6)
        pscroll.pack(side="right", fill="y", pady=6, padx=(0, 6))
        panes.add(preview_frame, weight=1)

        ask_frame = ttk.Labelframe(panes, text="Ask the model about this artifact")
        ask_frame.rowconfigure(0, weight=1)
        ask_frame.columnconfigure(0, weight=1)
        self.learn_log = make_log(ask_frame)
        lscroll = ttk.Scrollbar(ask_frame, command=self.learn_log.yview)
        self.learn_log.configure(yscrollcommand=lscroll.set)
        self.learn_log.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        lscroll.grid(row=0, column=1, sticky="ns", pady=6, padx=(0, 6))
        ask_bar = ttk.Frame(ask_frame, padding=(6, 0, 6, 6))
        ask_bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.learn_entry = ttk.Entry(ask_bar)
        self.learn_entry.pack(side="left", fill="x", expand=True)
        self.learn_entry.bind("<Return>", lambda _event: self._ask_learn())
        ttk.Button(ask_bar, text="Ask", command=self._ask_learn).pack(side="left", padx=(4, 0))
        panes.add(ask_frame, weight=1)

    def _build_bank_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Question bank")
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)
        left = ttk.Frame(tab, padding=8)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 4))
        ttk.Label(left, text="Saved question sets", style="Head.TLabel").pack(anchor="w")
        self.bank_list = tk.Listbox(
            left, width=42, exportselection=False,
            bg="#18181b", fg="#ececec", selectbackground="#ff9f1c",
            selectforeground="#000", relief="flat", highlightthickness=0,
        )
        self.bank_list.pack(fill="both", expand=True, pady=(2, 6))
        self.bank_list.bind("<<ListboxSelect>>", self._on_bank_select)
        ttk.Button(left, text="Load into trainer", style="Accent.TButton",
                   command=self._bank_load).pack(fill="x")
        ttk.Button(left, text="Delete", command=self._bank_delete).pack(fill="x", pady=4)
        ttk.Button(left, text="Refresh", command=self._bank_refresh).pack(fill="x")
        right = ttk.Frame(tab, padding=(0, 8, 8, 8))
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.bank_preview = make_log(right)
        bscroll = ttk.Scrollbar(right, command=self.bank_preview.yview)
        self.bank_preview.configure(yscrollcommand=bscroll.set)
        self.bank_preview.grid(row=0, column=0, sticky="nsew")
        bscroll.grid(row=0, column=1, sticky="ns")
        self._bank_refresh()

    def _build_h2h_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Head-to-head")
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)

        controls = ttk.Frame(tab, padding=(8, 6))
        controls.grid(row=0, column=0, sticky="ew")
        ttk.Label(controls, text="Model A:").pack(side="left")
        self.h2h_a_var = tk.StringVar()
        self.h2h_a = ttk.Combobox(controls, textvariable=self.h2h_a_var, width=20)
        self.h2h_a.pack(side="left", padx=(4, 10))
        ttk.Label(controls, text="Model B:").pack(side="left")
        self.h2h_b_var = tk.StringVar()
        self.h2h_b = ttk.Combobox(controls, textvariable=self.h2h_b_var, width=20)
        self.h2h_b.pack(side="left", padx=(4, 10))
        self.h2h_use_q = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text="Use selected trainer question",
                        variable=self.h2h_use_q).pack(side="left")
        self.h2h_prompt = ttk.Entry(controls, width=30)
        self.h2h_prompt.pack(side="left", fill="x", expand=True, padx=(10, 4))
        self.h2h_prompt.bind("<Return>", lambda _event: self._h2h_run())
        ttk.Button(controls, text="Run duel", style="Accent.TButton",
                   command=self._h2h_run).pack(side="left")

        self.h2h_verdict = tk.StringVar(value="Pick two models and run a duel.")
        ttk.Label(tab, textvariable=self.h2h_verdict, style="Head.TLabel",
                  anchor="center").grid(row=2, column=0, sticky="ew", pady=4)

        panes = ttk.Panedwindow(tab, orient="horizontal")
        panes.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 4))
        self.h2h_logs = {}
        for side, title in (("a", "Model A"), ("b", "Model B")):
            frame = ttk.Labelframe(panes, text=title)
            frame.rowconfigure(0, weight=1)
            frame.columnconfigure(0, weight=1)
            log = make_log(frame)
            scroll = ttk.Scrollbar(frame, command=log.yview)
            log.configure(yscrollcommand=scroll.set)
            log.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
            scroll.grid(row=0, column=1, sticky="ns", pady=6, padx=(0, 6))
            panes.add(frame, weight=1)
            self.h2h_logs[side] = log

    def _build_datasets_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Datasets")
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        left = ttk.Frame(tab, padding=8)
        left.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(0, 4))
        ttk.Label(left, text="Lookup datasets (* = yours)", style="Head.TLabel").pack(anchor="w")
        self.ds_list = tk.Listbox(
            left, width=32, exportselection=False,
            bg="#18181b", fg="#ececec", selectbackground="#ff9f1c",
            selectforeground="#000", relief="flat", highlightthickness=0,
        )
        self.ds_list.pack(fill="both", expand=True, pady=(2, 6))
        self.ds_list.bind("<<ListboxSelect>>", self._on_ds_select)
        ttk.Button(left, text="New dataset", style="Accent.TButton",
                   command=self._ds_new).pack(fill="x")
        ttk.Button(left, text="Import .json...", command=self._ds_import).pack(fill="x", pady=(4, 0))
        ttk.Button(left, text="Save", command=self._ds_save).pack(fill="x", pady=4)
        ttk.Button(left, text="Delete", command=self._ds_delete).pack(fill="x")
        ttk.Button(left, text="Refresh", command=self._ds_refresh).pack(fill="x", pady=4)
        right = ttk.Frame(tab, padding=(0, 8, 8, 8))
        right.grid(row=0, column=1, rowspan=2, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        ttk.Label(
            right,
            text="Paste a JSON object or one entry per line as 'key: value'. The lookup tool reads these datasets live.",
            style="Muted.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.ds_editor = tk.Text(
            right, bg="#121214", fg="#ececec", insertbackground="#ececec",
            relief="flat", padx=8, pady=8, wrap="none",
        )
        dscroll = ttk.Scrollbar(right, command=self.ds_editor.yview)
        self.ds_editor.configure(yscrollcommand=dscroll.set)
        self.ds_editor.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        dscroll.grid(row=1, column=1, sticky="ns", pady=(4, 0))
        self._ds_refresh()

    def _build_progress_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Progress")
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)
        self.progress_text = make_log(tab)
        pscroll = ttk.Scrollbar(tab, command=self.progress_text.yview)
        self.progress_text.configure(yscrollcommand=pscroll.set)
        self.progress_text.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        pscroll.grid(row=0, column=0, sticky="nse", pady=8, padx=(0, 8))
        ttk.Button(tab, text="Refresh", command=self._update_progress).grid(
            row=1, column=0, pady=(0, 8)
        )
        self._update_progress()

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _handle(self, kind, payload):
        if kind == "tlog":
            self._route_log(self.log, payload)
        elif kind == "llog":
            self._route_log(self.learn_log, payload)
        elif kind.startswith("hlog_"):
            self._route_log(self.h2h_logs[kind[-1]], payload)
        elif kind == "status":
            self.status_var.set(payload)
        elif kind == "models":
            names = payload
            for combo in (self.model_box, self.h2h_a, self.h2h_b):
                combo["values"] = names
            if names and not self.model_var.get():
                self.model_var.set(names[0])
            if names and not self.h2h_a_var.get():
                self.h2h_a_var.set(names[0])
            if len(names) > 1 and not self.h2h_b_var.get():
                self.h2h_b_var.set(names[1])
            self.status_var.set(f"{len(names)} model(s) available.")
        elif kind == "done":
            self._finish_run(payload[0], payload[1])
        elif kind == "learn_done":
            content = payload
            self.learn_running = False
            if self.artifact and self.artifact["kind"] == "image":
                self.learn_context = content
            self.status_var.set("Model has absorbed the artifact.")
        elif kind == "learn_busy":
            self.learn_running = payload
        elif kind == "ds_refresh":
            self._ds_refresh()
        elif kind == "learned":
            name, questions, count = payload
            self._set_source(name, questions)
            self._bank_refresh()
            self.notebook.select(self._trainer_frame)
            self.status_var.set(f"Saved and loaded '{name}' with {count} questions.")
        elif kind == "h2h_done":
            self._h2h_finish(payload)
        elif kind == "eval":
            self._route_log(self.eval_log, ("status", payload))
        elif kind == "error":
            source, message = payload
            if source == "learn":
                append_log(self.learn_log, "error", "Error: " + message)
            elif source in ("a", "b"):
                append_log(self.h2h_logs[source], "error", "Error: " + message)
            else:
                append_log(self.log, "error", "Error: " + message)
            self.status_var.set("Error.")
            self.running = False
            self.learn_running = False

    def _route_log(self, widget, item):
        event_kind, payload = item
        if event_kind == "assistant":
            append_log(widget, "assistant", "Agent: " + payload)
        elif event_kind in ("tool_call", "tool_result"):
            append_log(widget, "tool", payload)
        elif event_kind == "status":
            append_log(widget, "status", payload)

    def _emit(self, kind, payload=None):
        self.events.put((kind, payload))

    def _refresh_left(self):
        self.cat_list.delete(0, "end")
        self.q_list.delete(0, "end")
        if self.source is None:
            for category in CATEGORIES:
                self.cat_list.insert("end", category)
            self.count_scale.configure(state="normal")
            self.curriculum_btn.configure(state="disabled")
        else:
            self.cat_list.insert("end", self.source["name"])
            self.count_scale.configure(state="disabled")
            self.curriculum_btn.configure(state="normal")
            for question in self.source["questions"]:
                self.q_list.insert("end", f"{question['id']}  {question['prompt'][:60]}")
        self.selected_question = None

    def _set_source(self, name=None, questions=None):
        self.source = None if name is None else {"name": name, "questions": questions}
        self._refresh_left()
        self._update_progress()

    def _use_full_curriculum(self):
        self._set_source(None)
        self.status_var.set("Using the full generated curriculum.")

    def _on_category(self, _event=None):
        selection = self.cat_list.curselection()
        if not selection:
            return
        category = self.cat_list.get(selection[0])
        self.q_list.delete(0, "end")
        for question in self._questions_for(category):
            self.q_list.insert("end", f"{question['id']}  {question['prompt'][:70]}")

    def _on_question(self, _event=None):
        selection = self.q_list.curselection()
        if not selection:
            return
        category = self.cat_list.get(self.cat_list.curselection()[0])
        questions = self._questions_for(category)
        if selection[0] < len(questions):
            self.selected_question = questions[selection[0]]

    def _questions_for(self, category):
        if self.source is not None:
            return list(self.source["questions"])
        return [q for q in self.questions if q["category"] == category]

    def _on_scale_moved(self, _value=None):
        self.count_label.configure(text=f"Questions per category: {int(self.count_var.get())}")

    def _on_scale_released(self, _event=None):
        if self.source is not None:
            return
        count = max(MIN_COUNT, min(MAX_COUNT, int(self.count_var.get())))
        if count == len(self._questions_for(CATEGORIES[0])):
            return
        self.questions = build_questions(count)
        self.count_label.configure(text=f"Questions per category: {count}")
        selected = None
        selection = self.cat_list.curselection()
        if selection:
            selected = self.cat_list.get(selection[0])
        self.q_list.delete(0, "end")
        if selected is not None:
            for question in self._questions_for(selected):
                self.q_list.insert("end", f"{question['id']}  {question['prompt'][:70]}")
        self.selected_question = None
        self._update_progress()
        self.status_var.set(f"Curriculum set to {count} question(s) per category.")

    def _run_question(self):
        if self.running:
            self.status_var.set("A run is already in progress.")
            return
        if self.selected_question is None:
            self.status_var.set("Select a question first.")
            return
        question = self.selected_question
        self.pending_question = question
        self._append_user(self.log, "Question " + question["id"] + ": " + question["prompt"])
        self._start_run(question["prompt"])

    def _send_free(self):
        if self.running:
            self.status_var.set("A run is already in progress.")
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self.pending_question = None
        self._append_user(self.log, "You: " + text)
        self._start_run(text)

    def _append_user(self, widget, text):
        append_log(widget, "user", text)

    def _start_run(self, prompt):
        model = self.model_var.get().strip()
        if not model:
            self.status_var.set("Select a model first.")
            return
        if not self.messages:
            self.messages.append({"role": "system", "content": SYSTEM_PROMPT})
        self.messages.append({"role": "user", "content": prompt})
        self._set_busy(True)
        self.status_var.set("Running agent...")

        def worker():
            try:
                answer, used = run_agent(
                    self.client, model, self.messages,
                    lambda k, p=None: self._emit("tlog", (k, p)),
                )
                self._emit("done", (answer, used))
            except OllamaError as exc:
                self._emit("error", ("trainer", str(exc)))
            except Exception as exc:
                self._emit("error", ("trainer", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_run(self, answer, tools_used):
        self._set_busy(False)
        self.last_answer = answer or ""
        if not self.last_answer:
            self.status_var.set("Agent finished without a final answer.")
            return
        if self.pending_question is not None:
            self._apply_grade(self.pending_question, self.last_answer, tools_used)
            self.pending_question = None
        else:
            self.status_var.set("Done.")

    def _rejection_export(self):
        if self.rejection_running or self.running:
            self.status_var.set("A run is already in progress.")
            return
        model = self.model_var.get().strip()
        if not model:
            self.status_var.set("Select a model first.")
            return
        count = simpledialog.askinteger(
            "Harvest runs", "Questions per category (5-100):",
            parent=self.root, initialvalue=5, minvalue=MIN_COUNT, maxvalue=MAX_COUNT,
        )
        if not count:
            return
        path = filedialog.asksaveasfilename(
            title="Save rejection dataset as",
            defaultextension=".jsonl",
            initialfile="rejection-dataset.jsonl",
            filetypes=[("JSONL datasets", "*.jsonl"), ("All files", "*")],
        )
        if not path:
            return
        self.rejection_running = True
        self.status_var.set("Harvesting runs...")
        questions = build_questions(count)

        def worker():
            def on_event(_kind, text):
                self._emit("tlog", ("status", text))

            writer = JsonlWriter(path, append=False)
            try:
                kept, tried = rejection_collect(
                    self.client, model, questions, on_event=on_event, writer=writer,
                )
                written = writer.written
            except OllamaError as exc:
                writer.close()
                self.rejection_running = False
                self._emit("error", ("trainer", str(exc)))
                return
            except Exception as exc:
                writer.close()
                self.rejection_running = False
                self._emit("error", ("trainer", f"{type(exc).__name__}: {exc}"))
                return
            writer.close()
            self.rejection_running = False
            self._emit(
                "status",
                f"Harvest kept {len(kept)} of {tried} run(s); "
                f"wrote {written} example(s) to {path}",
            )

        threading.Thread(target=worker, daemon=True).start()

    def _measure_export(self):
        if self.measure_running or self.running or self.rejection_running:
            self.status_var.set("A run is already in progress.")
            return
        model = self.model_var.get().strip()
        if not model:
            self.status_var.set("Select a model first.")
            return
        count = simpledialog.askinteger(
            "Measure model", "Questions per category (5-100):",
            parent=self.root, initialvalue=5, minvalue=MIN_COUNT, maxvalue=MAX_COUNT,
        )
        if not count:
            return
        path = filedialog.asksaveasfilename(
            title="Save measure stats as",
            defaultextension=".json",
            initialfile="measure-stats.json",
            filetypes=[("JSON stats", "*.json"), ("All files", "*")],
        )
        if not path:
            return
        self.measure_running = True
        self.status_var.set("Measuring model...")
        questions = build_questions(count)

        def worker():
            def on_event(_kind, text):
                self._emit("tlog", ("status", text))

            started = time.monotonic()
            state = {"results": [], "skipped": []}

            def on_update(results, skipped):
                state["results"] = results
                state["skipped"] = skipped
                stats = summarize(model, count, results, skipped,
                                  time.monotonic() - started, partial=True)
                write_stats(path, stats)

            try:
                results, skipped = collect_measure(
                    self.client, model, questions,
                    on_event=on_event, on_update=on_update,
                )
            except OllamaError as exc:
                self.measure_running = False
                self._emit("error", ("trainer", str(exc)))
                return
            except Exception as exc:
                self.measure_running = False
                self._emit("error", ("trainer", f"{type(exc).__name__}: {exc}"))
                return
            elapsed = time.monotonic() - started
            stats = summarize(model, count, results, skipped, elapsed, partial=False)
            write_stats(path, stats)
            self.measure_running = False
            bucket = stats["overall"]
            self._emit(
                "status",
                f"Measure graded {stats['graded']} of {len(questions)} question(s), "
                f"{bucket['perfect']} perfect ({bucket['accuracy']:.0%}); "
                f"stats written to {path}",
            )

        threading.Thread(target=worker, daemon=True).start()

    def _manual_grade(self):
        if self.running:
            return
        if self.selected_question is None:
            self.status_var.set("Select a question to grade against.")
            return
        if not self.last_answer:
            self.status_var.set("Run the agent first; there is no answer to grade.")
            return
        self._apply_grade(self.selected_question, self.last_answer, [])

    def _apply_grade(self, question, answer, tools_used):
        result = grade_answer(question, answer, tools_used)
        if result["score"] == 100:
            mark = "PASS"
        elif result["score"] > 0:
            mark = "PARTIAL"
        else:
            mark = "FAIL"
        append_log(
            self.log, "grade",
            f"Grade [{question['id']}]: {mark} ({result['score']}/100) - {result['detail']}",
        )
        record_score(question["id"], result["score"])
        self._update_stats()
        self._update_progress()
        self.status_var.set(f"Graded {question['id']}: {mark}.")

    def _set_busy(self, busy):
        self.running = busy
        self.entry.configure(state="disabled" if busy else "normal")

    def _new_chat(self):
        self.messages = []
        self.pending_question = None
        self.last_answer = ""
        set_text(self.log, "")
        self.status_var.set("Started a new chat.")

    def _load_artifact(self):
        path = filedialog.askopenfilename(title="Load an artifact to learn")
        if not path:
            return
        try:
            artifact = load_artifact(path)
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return
        self.artifact = artifact
        self.learn_messages = []
        self.learn_context = artifact["text"][:12000] if artifact["kind"] == "document" else None
        self.file_var.set(f"{artifact['name']} - {artifact['kind']} ({artifact['size']} bytes)")
        ds_name, ds_count = self._artifact_to_dataset(artifact)
        if artifact["kind"] == "image":
            set_text(
                self.learn_preview,
                "[Image loaded. It will be sent to a vision model (e.g. llava, llama3.2-vision, "
                "qwen2.5vl). Press 'Learn this' so the model describes it, then auto-generate.]",
            )
        else:
            set_text(self.learn_preview, artifact["text"][:6000])
        set_text(self.learn_log, "")
        if ds_name:
            self.status_var.set(
                f"Loaded {artifact['name']} - dataset '{ds_name}' ({ds_count} entries)."
            )
        else:
            self.status_var.set(f"Loaded {artifact['name']}.")

    def _artifact_to_dataset(self, artifact, description=None):
        try:
            name = unique_name(artifact["name"])
            entries = entries_from_text(
                artifact["text"], artifact["name"], artifact["kind"]
            )
            if description:
                entries["description"] = description[:1200]
            save_user(name, entries)
            refresh_datasets()
        except OSError as exc:
            self.status_var.set(f"Could not save artifact dataset: {exc}")
            return None, 0
        self.artifact_dataset = name
        self.artifact_entries = entries
        self._ds_refresh()
        return name, len(entries)

    def _learn_this(self):
        if self.learn_running:
            self.status_var.set("Still working on the previous request.")
            return
        if self.artifact is None:
            self.status_var.set("Load a file first.")
            return
        model = self.model_var.get().strip()
        if not model:
            self.status_var.set("Select a model first.")
            return
        if self.artifact["kind"] == "image":
            message = {
                "role": "user",
                "content": (
                    f"Learn this image ({self.artifact['name']}). Describe its contents in "
                    "detail so I can quiz you on it later."
                ),
                "images": self.artifact["images"],
            }
            self.learn_context = None
        else:
            content = self.artifact["text"][:12000]
            message = {
                "role": "user",
                "content": (
                    f"Learn the following content from '{self.artifact['name']}'. Reply with a "
                    "short bullet-point summary so I know you absorbed it. I will ask questions "
                    f"afterwards.\n\n{content}"
                ),
            }
            self.learn_context = self.artifact["text"][:12000]
        self.learn_messages = [message]
        self.learn_running = True
        append_log(self.learn_log, "user", "Learn this: " + self.artifact["name"])

        def worker():
            try:
                response = self.client.chat(model, self.learn_messages, None)
                message = response.get("message", {})
                self.learn_messages.append(message)
                content = message.get("content") or ""
                self._emit("llog", ("assistant", "Agent: " + content))
                self._emit("learn_done", content)
                if self.artifact_dataset:
                    entries = dict(self.artifact_entries or {})
                    entries["description"] = content[:1200]
                    try:
                        save_user(self.artifact_dataset, entries)
                        self.artifact_entries = entries
                        self._emit(
                            "llog",
                            ("status", f"Dataset '{self.artifact_dataset}' updated "
                             f"({len(entries)} entries)."),
                        )
                        self._emit("ds_refresh", None)
                    except OSError:
                        pass
            except OllamaError as exc:
                self._emit("error", ("learn", str(exc)))
            except Exception as exc:
                self._emit("error", ("learn", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _ask_learn(self):
        if self.learn_running:
            self.status_var.set("Still working on the previous request.")
            return
        text = self.learn_entry.get().strip()
        if not text or not self.learn_messages:
            self.status_var.set("Load and learn an artifact first.")
            return
        model = self.model_var.get().strip()
        if not model:
            self.status_var.set("Select a model first.")
            return
        self.learn_entry.delete(0, "end")
        self.learn_messages.append({"role": "user", "content": text})
        self.learn_running = True
        append_log(self.learn_log, "user", "You: " + text)

        def worker():
            try:
                response = self.client.chat(model, self.learn_messages, None)
                message = response.get("message", {})
                self.learn_messages.append(message)
                self._emit("llog", ("assistant", "Agent: " + (message.get("content") or "")))
                self._emit("learn_done", message.get("content") or "")
            except OllamaError as exc:
                self._emit("error", ("learn", str(exc)))
            except Exception as exc:
                self._emit("error", ("learn", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _generate_questions(self):
        if self.learn_running:
            self.status_var.set("Still working on the previous request.")
            return
        if self.artifact is None or not self.learn_context:
            self.status_var.set("Load a file (and press 'Learn this' for images) first.")
            return
        model = self.model_var.get().strip()
        if not model:
            self.status_var.set("Select a model first.")
            return
        count = max(5, min(200, int(self.gen_count_var.get())))
        base_name = os.path.splitext(self.artifact["name"])[0] + " quiz"
        images = self.artifact["images"] if self.artifact["kind"] == "image" else None
        self.learn_running = True
        append_log(self.learn_log, "user", f"Auto-generate {count} questions from this artifact.")

        def emit_status(text):
            self._emit("llog", ("status", text))
            self._emit("status", text)

        def worker():
            try:
                items = generate_from_text(self.client, model, self.learn_context, count,
                                           emit_status, images=images)
                questions = [
                    {
                        "id": f"learn-{index + 1}",
                        "category": base_name,
                        "prompt": item["question"],
                        "expected": [item["answer"]],
                        "grader": "contains",
                        "required_tools": [],
                    }
                    for index, item in enumerate(items)
                ]
                if not questions:
                    self._emit("error", ("learn", "The model did not produce usable questions."))
                    return
                save_set(base_name, questions)
                self._emit("learned", (base_name, questions, len(questions)))
            except OllamaError as exc:
                self._emit("error", ("learn", str(exc)))
            except Exception as exc:
                self._emit("error", ("learn", f"{type(exc).__name__}: {exc}"))
            finally:
                self._emit("learn_busy", False)

        threading.Thread(target=worker, daemon=True).start()

    def _bank_refresh(self):
        self.bank_list.delete(0, "end")
        self.bank_sets = list_sets()
        for entry in self.bank_sets:
            created = entry["created"][:10] if entry["created"] else ""
            self.bank_list.insert("end", f"{entry['name']}  ({len(entry['questions'])} q, {created})")

    def _on_bank_select(self, _event=None):
        selection = self.bank_list.curselection()
        if not selection:
            return
        entry = self.bank_sets[selection[0]]
        lines = [f"Set: {entry['name']}", ""]
        for question in entry["questions"][:8]:
            answer = question["expected"][0] if question["expected"] else "?"
            lines.append(f"Q: {question['prompt']}")
            lines.append(f"A: {answer}")
            lines.append("")
        if len(entry["questions"]) > 8:
            lines.append(f"... and {len(entry['questions']) - 8} more.")
        set_text(self.bank_preview, "\n".join(lines))

    def _bank_load(self):
        selection = self.bank_list.curselection()
        if not selection:
            self.status_var.set("Select a saved set first.")
            return
        entry = self.bank_sets[selection[0]]
        self._set_source(entry["name"], entry["questions"])
        self.notebook.select(self._trainer_frame)
        self.status_var.set(f"Loaded '{entry['name']}' into the trainer.")

    def _bank_delete(self):
        selection = self.bank_list.curselection()
        if not selection:
            self.status_var.set("Select a saved set first.")
            return
        entry = self.bank_sets[selection[0]]
        if not messagebox.askyesno("Delete set", f"Delete '{entry['name']}'?"):
            return
        delete_set(entry["name"])
        if self.source is not None and self.source["name"] == entry["name"]:
            self._set_source(None)
        self._bank_refresh()
        self.status_var.set(f"Deleted '{entry['name']}'.")

    def _h2h_run(self):
        if self.h2h_running:
            self.status_var.set("A duel is already running.")
            return
        model_a = self.h2h_a_var.get().strip()
        model_b = self.h2h_b_var.get().strip()
        if not model_a or not model_b:
            self.status_var.set("Choose both models.")
            return
        if self.h2h_use_q.get() and self.selected_question is not None:
            question = self.selected_question
            prompt = question["prompt"]
        elif self.h2h_prompt.get().strip():
            question = None
            prompt = self.h2h_prompt.get().strip()
        else:
            self.status_var.set("Enter a prompt or use the selected trainer question.")
            return
        self.h2h_question = question
        self.h2h_results = {}
        self.h2h_running = True
        for side in ("a", "b"):
            set_text(self.h2h_logs[side], "")
        self.h2h_verdict.set("Dueling...")
        for side, model in (("a", model_a), ("b", model_b)):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            self._spawn_h2h(side, model, messages)

    def _spawn_h2h(self, side, model, messages):
        log_kind = "hlog_a" if side == "a" else "hlog_b"

        def worker():
            try:
                answer, used = run_agent(
                    self.client, model, messages,
                    lambda k, p=None: self._emit(log_kind, (k, p)),
                )
                self._emit("h2h_done", (side, answer, used, ""))
            except OllamaError as exc:
                self._emit("h2h_done", (side, "", [], str(exc)))
            except Exception as exc:
                self._emit("h2h_done", (side, "", [], f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _h2h_finish(self, payload):
        side, answer, used, error = payload
        label = "Model A" if side == "a" else "Model B"
        if error:
            append_log(self.h2h_logs[side], "error", f"{label} error: {error}")
        self.h2h_results[side] = (answer or "", used or [], error)
        self.h2h_verdict.set(f"{label} finished ({len(self.h2h_results)}/2)...")
        if len(self.h2h_results) < 2:
            return
        self.h2h_running = False
        scores = {}
        for side_key, (answer, used, error) in self.h2h_results.items():
            label = "Model A" if side_key == "a" else "Model B"
            if error:
                scores[side_key] = 0
                continue
            if self.h2h_question is not None:
                result = grade_answer(self.h2h_question, answer, used)
                scores[side_key] = result["score"]
                mark = "PASS" if result["score"] == 100 else (
                    "PARTIAL" if result["score"] else "FAIL"
                )
                append_log(
                    self.h2h_logs[side_key], "grade",
                    f"{label}: {mark} ({result['score']}/100) - {result['detail']}",
                )
                record_score(self.h2h_question["id"], result["score"])
            else:
                scores[side_key] = -1
        self._update_stats()
        self._update_progress()
        if self.h2h_question is None:
            self.h2h_verdict.set("Duel complete. Compare the transcripts above.")
        elif scores["a"] == scores["b"]:
            self.h2h_verdict.set(f"Tie at {scores['a']}/100.")
        else:
            winner = "Model A" if scores["a"] > scores["b"] else "Model B"
            self.h2h_verdict.set(
                f"{winner} wins {max(scores.values())} vs {min(scores.values())}."
            )

    def _ds_refresh(self):
        ensure_seeded()
        self.ds_datasets = all_datasets()
        self.ds_list.delete(0, "end")
        for name in sorted(self.ds_datasets):
            prefix = "*" if is_user(name) else " "
            self.ds_list.insert("end", f"{prefix} {name} ({len(self.ds_datasets[name])})")

    def _on_ds_select(self, _event=None):
        selection = self.ds_list.curselection()
        if not selection:
            return
        name = sorted(self.ds_datasets)[selection[0]]
        self.ds_editing = name
        entries = self.ds_datasets[name]
        self.ds_editor.delete("1.0", "end")
        for key, value in sorted(entries.items()):
            self.ds_editor.insert("end", f"{key}: {value}\n")

    def _ds_new(self):
        name = simpledialog.askstring("New dataset", "Dataset name (used by the lookup tool):")
        if not name:
            return
        name = name.strip().lower().replace(" ", "_")
        self.ds_editing = name
        self.ds_editor.delete("1.0", "end")
        self.status_var.set(
            f"Editing new dataset '{name}'. Add 'key: value' lines and press Save."
        )

    def _ds_import(self):
        path = filedialog.askopenfilename(
            title="Import a dataset .json file",
            filetypes=(("JSON files", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            messagebox.showerror("Import dataset", f"Could not read the file:\n{exc}")
            return
        mapping = parse_text(text)
        if not mapping:
            messagebox.showerror(
                "Import dataset",
                "No entries found. Expected a JSON object or 'key: value' lines.",
            )
            return
        default = os.path.splitext(os.path.basename(path))[0].lower().replace(" ", "_")
        name = simpledialog.askstring(
            "Import dataset",
            "Dataset name (used by the lookup tool):",
            initialvalue=default,
        )
        if not name:
            return
        name = name.strip().lower().replace(" ", "_")
        save_user(name, mapping)
        refresh_datasets()
        self.ds_editing = name
        self._ds_refresh()
        self._update_progress()
        self.status_var.set(f"Imported dataset '{name}' with {len(mapping)} entries.")

    def _ds_save(self):
        name = self.ds_editing
        if not name:
            name = simpledialog.askstring("Save dataset", "Dataset name:")
            if not name:
                return
            name = name.strip().lower().replace(" ", "_")
        mapping = parse_text(self.ds_editor.get("1.0", "end"))
        if not mapping:
            messagebox.showerror(
                "Save dataset",
                "No valid entries found. Paste a JSON object or 'key: value' lines.",
            )
            return
        save_user(name, mapping)
        refresh_datasets()
        self.ds_editing = name
        self._ds_refresh()
        self._update_progress()
        self.status_var.set(f"Saved dataset '{name}' with {len(mapping)} entries.")

    def _ds_delete(self):
        if not self.ds_editing:
            self.status_var.set("Select a dataset first.")
            return
        if not is_user(self.ds_editing):
            messagebox.showinfo(
                "Built-in dataset",
                "Built-in datasets cannot be deleted. Save a copy under a new name to edit it.",
            )
            return
        if not messagebox.askyesno("Delete dataset", f"Delete '{self.ds_editing}'?"):
            return
        delete_user(self.ds_editing)
        self.ds_editing = None
        refresh_datasets()
        self._ds_refresh()
        self.status_var.set("Dataset deleted.")

    def _update_progress(self):
        questions = self.source["questions"] if self.source is not None else self.questions
        stats = lifetime_stats()
        header = f"Lifetime: {stats['correct']} correct, {stats['failed']} failed\n\n"
        set_text(self.progress_text, header + summary_text(questions, load_progress()))

    def _update_stats(self):
        stats = lifetime_stats()
        correct, failed = stats["correct"], stats["failed"]
        total = correct + failed
        pct = f"{100.0 * correct / total:.1f}%" if total else "n/a"
        self.stats_var.set(f"Lifetime: {correct} correct / {failed} failed ({pct})")

    def _refresh_models(self):
        def worker():
            try:
                self._emit("models", self.client.list_models())
            except OllamaError as exc:
                self._emit("error", ("models", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _set_host(self):
        self.client.host = self.host_var.get().strip().rstrip("/")
        self.status_var.set("Host set to " + self.client.host)
        self._refresh_models()

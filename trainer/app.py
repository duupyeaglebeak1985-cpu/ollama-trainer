import queue
import threading
import tkinter as tk
from tkinter import ttk

from .agent import SYSTEM_PROMPT, run_agent
from .curriculum import CATEGORIES, DEFAULT_COUNT, MAX_COUNT, MIN_COUNT, build_questions
from .grader import grade_answer
from .ollama_client import OllamaClient, OllamaError
from .progress import load_progress, record_score, summary_text


class TrainerApp:
    def __init__(self, root):
        self.root = root
        root.title("Ollama Tool-Use Trainer")
        root.geometry("1040x700")
        self.client = OllamaClient()
        self.messages = []
        self.pending_question = None
        self.selected_question = None
        self.last_answer = ""
        self.running = False
        self.events = queue.Queue()
        self.questions = build_questions(DEFAULT_COUNT)
        self._build()
        self.root.after(100, self._poll)
        self._refresh_models()

    def _build(self):
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(8, 2)).pack(
            fill="x", side="bottom"
        )

        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="Model:").pack(side="left")
        self.model_var = tk.StringVar()
        self.model_box = ttk.Combobox(top, textvariable=self.model_var, width=26)
        self.model_box.pack(side="left", padx=(4, 10))
        ttk.Button(top, text="Refresh models", command=self._refresh_models).pack(side="left")
        ttk.Label(top, text="Host:").pack(side="left", padx=(16, 0))
        self.host_var = tk.StringVar(value=self.client.host)
        ttk.Entry(top, textvariable=self.host_var, width=28).pack(side="left", padx=4)
        ttk.Button(top, text="Set host", command=self._set_host).pack(side="left")

        main = ttk.Panedwindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, padding=6)
        ttk.Label(left, text="Categories").pack(anchor="w")
        self.cat_list = tk.Listbox(left, height=5, exportselection=False)
        self.cat_list.pack(fill="x")
        for category in CATEGORIES:
            self.cat_list.insert("end", category)
        self.cat_list.bind("<<ListboxSelect>>", self._on_category)
        ttk.Label(left, text="Questions").pack(anchor="w", pady=(10, 0))
        self.q_list = tk.Listbox(left, exportselection=False)
        self.q_list.pack(fill="both", expand=True, pady=(2, 0))
        self.q_list.bind("<<ListboxSelect>>", self._on_question)

        scale_frame = ttk.Frame(left, padding=(0, 8, 0, 0))
        scale_frame.pack(fill="x")
        self.count_label = ttk.Label(scale_frame, text=f"Questions per category: {DEFAULT_COUNT}")
        self.count_label.pack(anchor="w")
        self.count_var = tk.DoubleVar(value=DEFAULT_COUNT)
        self.count_scale = ttk.Scale(
            scale_frame,
            from_=MIN_COUNT,
            to=MAX_COUNT,
            orient="horizontal",
            variable=self.count_var,
            command=self._on_scale_moved,
        )
        self.count_scale.pack(fill="x")
        self.count_scale.bind("<ButtonRelease-1>", self._on_scale_released)
        main.add(left, weight=1)

        right = ttk.Notebook(main)
        chat = ttk.Frame(right)
        chat.rowconfigure(0, weight=1)
        chat.columnconfigure(0, weight=1)
        self.log = tk.Text(chat, state="disabled", wrap="word", padx=8, pady=8)
        scroll = ttk.Scrollbar(chat, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scroll.grid(row=0, column=1, sticky="ns", pady=8, padx=(0, 8))
        self.log.tag_configure("user", foreground="#1a4d8f")
        self.log.tag_configure("assistant", foreground="#222222")
        self.log.tag_configure("tool", foreground="#7a5c00")
        self.log.tag_configure("grade", foreground="#0a6b2d")
        self.log.tag_configure("error", foreground="#aa1111")

        bar = ttk.Frame(chat, padding=(8, 0, 8, 8))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        ttk.Button(bar, text="Run question", command=self._run_question).pack(side="left")
        ttk.Button(bar, text="Grade", command=self._manual_grade).pack(side="left", padx=4)
        ttk.Button(bar, text="New chat", command=self._new_chat).pack(side="left")
        self.entry = ttk.Entry(bar)
        self.entry.pack(side="left", fill="x", expand=True, padx=(10, 4))
        self.entry.bind("<Return>", lambda _event: self._send_free())
        ttk.Button(bar, text="Send", command=self._send_free).pack(side="left")
        right.add(chat, text="Chat")

        progress = ttk.Frame(right)
        progress.rowconfigure(0, weight=1)
        progress.columnconfigure(0, weight=1)
        self.progress_text = tk.Text(progress, wrap="word", padx=8, pady=8)
        pscroll = ttk.Scrollbar(progress, command=self.progress_text.yview)
        self.progress_text.configure(yscrollcommand=pscroll.set)
        self.progress_text.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        pscroll.grid(row=0, column=1, sticky="ns", pady=8, padx=(0, 8))
        ttk.Button(progress, text="Refresh", command=self._update_progress).grid(
            row=1, column=0, columnspan=2, pady=(0, 8)
        )
        right.add(progress, text="Progress")
        main.add(right, weight=4)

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
        if kind == "assistant":
            self._append("assistant", "Agent: " + payload)
        elif kind == "tool_call":
            self._append("tool", payload)
        elif kind == "tool_result":
            self._append("tool", payload)
        elif kind == "status":
            self.status_var.set(payload)
        elif kind == "models":
            self.model_box["values"] = payload
            if payload and not self.model_var.get():
                self.model_var.set(payload[0])
            self.status_var.set(f"{len(payload)} model(s) available.")
        elif kind == "done":
            self._finish_run(payload[0], payload[1])
        elif kind == "error":
            self._append("error", "Error: " + payload)
            self.status_var.set("Error.")
            self._set_busy(False)

    def _append(self, tag, text):
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _emit(self, kind, payload=None):
        self.events.put((kind, payload))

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
        self.selected_question = self._questions_for(category)[selection[0]]

    def _questions_for(self, category):
        return [q for q in self.questions if q["category"] == category]

    def _on_scale_moved(self, _value=None):
        self.count_label.configure(text=f"Questions per category: {int(self.count_var.get())}")

    def _on_scale_released(self, _event=None):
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
        self._append("user", "Question " + question["id"] + ": " + question["prompt"])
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
        self._append("user", "You: " + text)
        self._start_run(text)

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
                answer, tools_used = run_agent(self.client, model, self.messages, self._emit)
                self._emit("done", (answer, tools_used))
            except OllamaError as exc:
                self._emit("error", str(exc))
            except Exception as exc:
                self._emit("error", f"{type(exc).__name__}: {exc}")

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
        self._append(
            "grade",
            f"Grade [{question['id']}]: {mark} ({result['score']}/100) - {result['detail']}",
        )
        record_score(question["id"], result["score"])
        self._update_progress()
        self.status_var.set(f"Graded {question['id']}: {mark}.")

    def _update_progress(self):
        self.progress_text.configure(state="normal")
        self.progress_text.delete("1.0", "end")
        self.progress_text.insert("end", summary_text(self.questions, load_progress()))
        self.progress_text.configure(state="disabled")

    def _new_chat(self):
        self.messages = []
        self.pending_question = None
        self.last_answer = ""
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.status_var.set("Started a new chat.")

    def _refresh_models(self):
        def worker():
            try:
                self._emit("models", self.client.list_models())
            except OllamaError as exc:
                self._emit("error", str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _set_host(self):
        self.client.host = self.host_var.get().strip().rstrip("/")
        self.status_var.set("Host set to " + self.client.host)
        self._refresh_models()

    def _set_busy(self, busy):
        self.running = busy
        self.entry.configure(state="disabled" if busy else "normal")

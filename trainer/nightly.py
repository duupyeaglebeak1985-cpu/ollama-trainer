"""Nightly LoRA panel backend: schedule, guards, run-now, log tail, loss curve.

The trainer does not implement QLoRA itself — it manages the existing
nightly pipeline at ~/rook/nightly-lora (script path configurable). The
trainer provides:

  - schedule status (1 AM ET by default, computed from local time + tz),
  - guard state: GPU busy or a kid generating -> do not train,
  - Run Now with the same guard, max 1 retry on failure, abort file,
  - log tail + loss curve parsing for the progress view,
  - morning report viewer, candidate path listing.

Never overwrites rook:latest — candidates land in candidates/<date>/.
"""

import glob
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timedelta

NIGHTLY_DIR = os.path.expanduser("~/rook/nightly-lora")
CANDIDATES_DIR = os.path.join(NIGHTLY_DIR, "candidates")
RUN_SCRIPT = os.path.join(NIGHTLY_DIR, "run-nightly.sh")
LOG_DIR = os.path.join(NIGHTLY_DIR, "logs")
ABORT_FILE = os.path.join(NIGHTLY_DIR, "ABORT")
STATE_PATH = os.path.join(os.path.expanduser("~"), ".config", "ollama-trainer",
                          "nightly-state.json")

DEFAULTS = {
    "script": RUN_SCRIPT,
    "schedule": "01:00",
    "timezone": "America/New_York",
    "dataset": os.path.join(NIGHTLY_DIR, "dataset.jsonl"),
    "eval": os.path.join(NIGHTLY_DIR, "eval.jsonl"),
    "candidates_dir": CANDIDATES_DIR,
    "log_dir": LOG_DIR,
    "max_retries": 1,
    "guard_gpu_mem_free_min": 2000,
    "quiet_start": "22:00",
    "quiet_end": "07:00",
    "hyper": {"lora_r": 16, "lr": "1e-4", "epochs": 2, "seq_len": 1024},
}

LOSS_RE = re.compile(r"loss[=: ]+([0-9]+\.[0-9]+)", re.I)
PROGRESS_RE = re.compile(r"(\d+)%")


def load_config():
    config = dict(DEFAULTS)
    config["hyper"] = dict(DEFAULTS["hyper"])
    path = os.path.join(os.path.expanduser("~"), ".config", "ollama-trainer",
                        "nightly.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                user = json.load(fh)
            config.update(user)
            config["hyper"] = {**DEFAULTS["hyper"], **(user.get("hyper") or {})}
        except (json.JSONDecodeError, OSError):
            pass
    return config


def _read_state():
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _write_state(state):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=1)
    os.replace(tmp, STATE_PATH)


def gpu_free_mem():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def guard_state(config=None):
    """Why training may not start right now, or None if clear to run."""
    config = config or load_config()
    free = gpu_free_mem()
    minimum = int(config.get("guard_gpu_mem_free_min", 2000))
    if free is not None and free < minimum:
        return {"blocked": True, "reason": f"GPU busy: only {free} MiB free (need {minimum})."}
    if os.path.exists(ABORT_FILE):
        return {"blocked": True, "reason": "Abort requested (ABORT file present)."}
    return {"blocked": False, "reason": "Clear to train.", "gpu_free": free}


def next_run_local(schedule=None):
    schedule = schedule or load_config()["schedule"]
    hour, minute = (int(x) for x in schedule.split(":"))
    now = datetime.now()
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate.isoformat(timespec="minutes")


def latest_log(config=None):
    config = config or load_config()
    logs = sorted(glob.glob(os.path.join(config.get("log_dir", LOG_DIR), "nightly-*.log")))
    return logs[-1] if logs else None


def tail_log(lines=40, config=None):
    path = latest_log(config)
    if not path:
        return "No nightly log yet."
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])
    except OSError as exc:
        return f"Cannot read log: {exc}"


def loss_curve(config=None):
    path = latest_log(config)
    if not path:
        return []
    points = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = LOSS_RE.search(line)
                if m:
                    points.append(float(m.group(1)))
    except OSError:
        pass
    return points


def progress_percent(config=None):
    path = latest_log(config)
    if not path:
        return None
    last = None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = PROGRESS_RE.search(line)
                if m:
                    last = int(m.group(1))
    except OSError:
        pass
    return last


def latest_candidate(config=None):
    config = config or load_config()
    candidates = sorted(glob.glob(os.path.join(config.get("candidates_dir", CANDIDATES_DIR), "*",)))
    if not candidates:
        return None
    newest = candidates[-1]
    files = sorted(glob.glob(os.path.join(newest, "*")))
    return {"dir": newest, "files": [os.path.basename(f) for f in files]}


def status(config=None):
    config = config or load_config()
    state = _read_state()
    return {
        "schedule": config["schedule"],
        "next_run": next_run_local(config["schedule"]),
        "last_run": state.get("last_run"),
        "last_result": state.get("last_result"),
        "running": state.get("running", False),
        "retries_used": state.get("retries_used", 0),
        "guard": guard_state(config),
        "candidate": latest_candidate(config),
        "dataset_exists": os.path.exists(config["dataset"]),
        "eval_exists": os.path.exists(config["eval"]),
        "script_exists": os.path.exists(config["script"]),
        "progress_pct": progress_percent(config),
        "loss_points": loss_curve(config)[-50:],
        "tail": tail_log(25, config),
        "morning_report": _morning_report(config),
    }


def _morning_report(config=None):
    """Newest morning report. The QLoRA runner writes reports/<date>.md in the
    nightly dir; older setup wrote logs/morning-report.md -- check both."""
    config = config or load_config()
    nightly_dir = os.path.dirname(os.path.expanduser(config.get("script", "") or ""))
    candidates = []
    # 1. reports/<date>.md in the nightly dir (newest date wins)
    seen_dirs = set()
    for reports_dir in (os.path.join(nightly_dir, "reports") if nightly_dir else None,
                        os.path.expanduser("~/rook/nightly-lora/reports")):
        if not reports_dir or reports_dir in seen_dirs or not os.path.isdir(reports_dir):
            continue
        seen_dirs.add(reports_dir)
        try:
            dated = sorted(
                (name for name in os.listdir(reports_dir)
                 if name.endswith(".md") and name[:-3].replace("-", "").isdigit()),
                reverse=True)
        except OSError:
            continue
        if dated:
            candidates.append(os.path.join(reports_dir, dated[0]))
            break
    # 2. legacy logs/morning-report.md fallback
    candidates.append(os.path.join(config.get("log_dir", LOG_DIR), "morning-report.md"))
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    return fh.read()
            except OSError:
                continue
    return None


def run_now(config=None, on_event=None):
    """Run the nightly script now, guarded, max 1 retry. Returns thread."""
    config = config or load_config()
    state = _read_state()
    if state.get("running"):
        if on_event:
            on_event("Nightly run already in progress.")
        return None

    def worker():
        state = _read_state()
        state.update({"running": True, "retries_used": 0, "last_result": None})
        _write_state(state)
        os.makedirs(config.get("log_dir", LOG_DIR), exist_ok=True)
        log_path = os.path.join(config.get("log_dir", LOG_DIR),
                                "nightly-" + time.strftime("%Y%m%d-%H%M%S") + ".log")
        attempts = 1 + max(0, int(config.get("max_retries", 1)))
        try:
            for attempt in range(1, attempts + 1):
                if os.path.exists(ABORT_FILE):
                    if on_event:
                        on_event("Abort requested before start.")
                    break
                guard = guard_state(config)
                if guard.get("blocked"):
                    if on_event:
                        on_event("Guard blocked the run: " + guard["reason"])
                    break
                state = _read_state()
                state["retries_used"] = attempt - 1
                _write_state(state)
                if on_event:
                    on_event(f"Nightly run attempt {attempt}/{attempts} -> {log_path}")
                with open(log_path, "a", encoding="utf-8") as log:
                    log.write(f"\n=== attempt {attempt} {time.strftime('%F %T')} ===\n")
                    log.flush()
                    proc = subprocess.Popen(
                        ["bash", config["script"]],
                        stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                    state = _read_state()
                    state["pid"] = proc.pid
                    _write_state(state)
                    code = proc.wait()
                if code == 0:
                    state = _read_state()
                    state.update({"last_run": time.strftime("%F %T"),
                                  "last_result": "ok", "running": False})
                    state.pop("pid", None)
                    _write_state(state)
                    if on_event:
                        on_event("Nightly run finished OK.")
                    return
                if on_event:
                    on_event(f"Nightly run attempt {attempt} failed (exit {code}).")
            state = _read_state()
            state.update({"last_run": time.strftime("%F %T"),
                          "last_result": "failed", "running": False})
            state.pop("pid", None)
            _write_state(state)
        finally:
            state = _read_state()
            state["running"] = False
            state.pop("pid", None)
            _write_state(state)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread


def request_abort():
    os.makedirs(NIGHTLY_DIR, exist_ok=True)
    with open(ABORT_FILE, "w", encoding="utf-8") as fh:
        fh.write(time.strftime("%F %T") + "\n")
    state = _read_state()
    pid = state.get("pid")
    if pid:
        try:
            os.kill(int(pid), 15)
        except (OSError, ValueError):
            pass
    return True


def clear_abort():
    if os.path.exists(ABORT_FILE):
        os.remove(ABORT_FILE)
    return True

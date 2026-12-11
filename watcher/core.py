"""Deterministic watchmen: collectors, thresholds, sweep.

Every collector is tolerant: a missing tool, an unreadable log, or a dead
port degrades to "unknown" or a down marker, never a crash. The sweep is
cheap (sub-second) and runs on an interval from the web server or once
from the CLI.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "hearth-watcher")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")
ALERTS_PATH = os.path.join(CONFIG_DIR, "alerts.log")

INFO, WARN, CRIT = "info", "warn", "crit"
LEVEL_ORDER = {INFO: 0, WARN: 1, CRIT: 2}

DEFAULT_CONFIG = {
    "interval": 30,
    "ollama_url": "http://localhost:11434",
    "judge_enabled": True,
    "judge_model": "qwen2.5:0.5b",
    "host": "127.0.0.1",
    "port": 8760,
    "doors": {
        "rook": 8771,
        "lyra": 8772,
        "spark": 8774,
        "kaelen": 8775,
        "eli": 8776,
        "kindle": 8777,
        "brandy": 8779,
        "duck": 8778,
    },
    "services": {
        "world (MVW)": 8570,
        "family room": 5193,
        "trainer webapp": 8756,
    },
    "canaries": [],
    "ssh_fail_warn": 10,
    "ram_warn_pct": 90,
    "disk_warn_pct": 90,
    "disk_crit_pct": 95,
    "load_warn_mult": 2.0,
    "gpu_temp_warn": 85,
    "notify": {
        "enabled": False,
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
        "user": "",
        "password": "",
        "to": [],
        "sms": [],
        "cooldown_minutes": 15,
    },
}


def load_config(path=CONFIG_PATH):
    config = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                user = json.load(fh)
            for key, value in user.items():
                if key in ("doors", "services", "notify"):
                    merged = dict(DEFAULT_CONFIG.get(key, {}))
                    merged.update(value)
                    config[key] = merged
                else:
                    config[key] = value
        except (json.JSONDecodeError, OSError):
            pass
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(DEFAULT_CONFIG, fh, indent=2)
                fh.write("\n")
            os.chmod(path, 0o600)
        except OSError:
            pass
    return config


def log_alerts(events, path=ALERTS_PATH):
    if not events:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for event in events:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _tcp_up(host, port, timeout=2.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def watch_machine(config):
    state = {"load_1": None, "cores": None, "ram_pct": None, "swap_pct": None,
             "disk_pct": None, "gpu": None, "status": "OK"}
    events = []
    try:
        load1, _, _ = os.getloadavg()
        state["load_1"] = round(load1, 2)
        state["cores"] = os.cpu_count()
        if state["cores"] and load1 > config["load_warn_mult"] * state["cores"]:
            events.append({"level": WARN, "watchman": "machine",
                           "text": f"Load average {load1:.1f} is above {config['load_warn_mult']}x the {state['cores']} core(s)."})
    except OSError:
        pass
    try:
        meminfo = {}
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    meminfo[key.strip()] = float(parts[0])
        total = meminfo.get("MemTotal", 0.0)
        available = meminfo.get("MemAvailable", 0.0)
        if total:
            used_pct = round(100.0 * (total - available) / total, 1)
            state["ram_pct"] = used_pct
            if used_pct >= config["ram_warn_pct"]:
                events.append({"level": WARN, "watchman": "machine",
                               "text": f"RAM at {used_pct}% (threshold {config['ram_warn_pct']}%)."})
        swap_total = meminfo.get("SwapTotal", 0.0)
        swap_free = meminfo.get("SwapFree", 0.0)
        if swap_total:
            state["swap_pct"] = round(100.0 * (swap_total - swap_free) / swap_total, 1)
    except (OSError, ValueError):
        pass
    try:
        usage = shutil.disk_usage("/")
        pct = round(100.0 * usage.used / usage.total, 1)
        state["disk_pct"] = pct
        if pct >= config["disk_crit_pct"]:
            events.append({"level": CRIT, "watchman": "machine",
                           "text": f"Root disk at {pct}% (critical threshold {config['disk_crit_pct']}%)."})
        elif pct >= config["disk_warn_pct"]:
            events.append({"level": WARN, "watchman": "machine",
                           "text": f"Root disk at {pct}%."})
    except OSError:
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if out:
            util, used, total, temp = [p.strip() for p in out.split(",")]
            state["gpu"] = {
                "util_pct": float(util), "mem_used": float(used),
                "mem_total": float(total), "temp_c": float(temp),
            }
            if float(temp) >= config["gpu_temp_warn"]:
                events.append({"level": WARN, "watchman": "machine",
                               "text": f"GPU temperature {temp}C (threshold {config['gpu_temp_warn']}C)."})
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return state, events


def watch_ports(config, name, mapping):
    state = {"ports": {}, "status": "OK"}
    events = []
    for label, port in mapping.items():
        up = _tcp_up("127.0.0.1", int(port))
        state["ports"][label] = {"port": int(port), "up": up}
        if not up:
            state["status"] = "WARN"
            events.append({"level": WARN, "watchman": name,
                           "text": f"{label} ({port}) is not answering."})
    return state, events


def watch_ollama(config):
    state = {"up": None, "models": [], "status": "OK"}
    events = []
    try:
        with urllib.request.urlopen(config["ollama_url"] + "/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        state["up"] = True
        state["models"] = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        state["up"] = False
        state["status"] = "CRIT"
        events.append({"level": CRIT, "watchman": "ollama",
                       "text": f"Ollama is not answering at {config['ollama_url']}."})
    return state, events


_SSH_FAIL = re.compile(r"Failed password|Invalid user|Connection closed by authenticating user")
_SSH_OK = re.compile(r"Accepted (?:password|publickey)")


def _read_recent_log(lines=400):
    chunks = []
    for cmd in (
        ["journalctl", "-n", str(lines), "--no-pager", "-q", "-u", "ssh", "-u", "sshd"],
        ["tail", "-n", str(lines), "/var/log/auth.log"],
    ):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if result.returncode == 0 and result.stdout.strip():
                chunks.append(result.stdout)
        except (OSError, subprocess.SubprocessError):
            pass
    return "\n".join(chunks)


def watch_network(config):
    state = {"ssh_failed": 0, "ssh_accepted": 0, "log_readable": None,
             "canaries": {}, "status": "OK"}
    events = []
    text = _read_recent_log()
    if text.strip():
        state["log_readable"] = True
        state["ssh_failed"] = len(_SSH_FAIL.findall(text))
        state["ssh_accepted"] = len(_SSH_OK.findall(text))
        if state["ssh_failed"] >= config["ssh_fail_warn"]:
            events.append({"level": WARN, "watchman": "network",
                           "text": f"{state['ssh_failed']} failed/invalid SSH attempts in the recent log window "
                                   f"(threshold {config['ssh_fail_warn']})."})
    else:
        state["log_readable"] = False
    for path in config.get("canaries", []):
        exists = os.path.exists(os.path.expanduser(path))
        state["canaries"][path] = exists
        if not exists:
            events.append({"level": CRIT, "watchman": "network",
                           "text": f"Canary file is MISSING: {path}"})
    return state, events


def sweep(config):
    started = time.monotonic()
    events = []
    watchmen = {}

    for watchman, state, new_events in (
        ("machine",) + watch_machine(config),
        ("doors",) + watch_ports(config, "doors", config.get("doors", {})),
        ("world",) + watch_ports(config, "world", config.get("services", {})),
        ("ollama",) + watch_ollama(config),
        ("network",) + watch_network(config),
    ):
        state["status"] = state.get("status", "OK")
        watchmen[watchman] = state
        events.extend(new_events)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for event in events:
        event["ts"] = now
    events.sort(key=lambda e: -LEVEL_ORDER.get(e["level"], 0))

    worst = INFO
    for event in events:
        if LEVEL_ORDER.get(event["level"], 0) > LEVEL_ORDER.get(worst, 0):
            worst = event["level"]
    log_alerts([e for e in events if e["level"] in (WARN, CRIT)])

    return {
        "ts": now,
        "elapsed": round(time.monotonic() - started, 2),
        "overall": {INFO: "OK", WARN: "WARN", CRIT: "CRIT"}[worst],
        "watchmen": watchmen,
        "events": events,
    }

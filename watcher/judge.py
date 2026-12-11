"""The explaining mind: a small local model turns events into plain language.

Called only when a sweep produces WARN/CRIT events, so it costs nothing
while everything is quiet. Uses Ollama with a small model (default
qwen2.5:0.5b, which runs on CPU and never fights the GPU). Any failure
returns None and the watcher keeps working without it.
"""

import json
import urllib.request

PROMPT = (
    "You are the Hearth's watch officer. These events were just detected by "
    "monitoring on a home Linux server that also runs local AI models and a "
    "family world server. In one short line each, say what each event most "
    "likely means and what to do about it. Be concrete, be calm, do not "
    "invent details. Events:\n{events}\nReply as one line per event, "
    "prefixed by the watchman name."
)


def explain_events(config, events, timeout=45):
    if not events or not config.get("judge_enabled", True):
        return None
    lines = "\n".join(f"- [{e['level']}] {e['watchman']}: {e['text']}" for e in events)
    payload = {
        "model": config.get("judge_model", "qwen2.5:0.5b"),
        "messages": [{"role": "user", "content": PROMPT.format(events=lines)}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 120},
    }
    req = urllib.request.Request(
        config["ollama_url"].rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = (data.get("message") or {}).get("content") or ""
        return text.strip() or None
    except Exception:
        return None

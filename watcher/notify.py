"""Escalation: send WARN/CRIT alerts by email and email-to-SMS.

Off by default. Turned on locally in ~/.config/hearth-watcher/config.json:

    "notify": {
      "enabled": true,
      "user": "you@gmail.com",
      "password": "APP PASSWORD (never the account password)",
      "to": ["you@gmail.com"],
      "sms": ["2073414906@vtext.com"]
    }

SMS recipients get a compact 160-char message through the carrier's
email-to-SMS gateway; email recipients get the full alert list.
The same alert text is never re-sent within the cooldown window.
"""

import smtplib
import ssl
import sys
import time
from email.message import EmailMessage

_state = {}

LEVEL_ORDER = {"info": 0, "warn": 1, "crit": 2}


def _compose(events):
    subject_watchmen = ", ".join(sorted({e["watchman"] for e in events}))
    subject = f"[Hearth Watcher] {len(events)} alert(s): {subject_watchmen}"
    lines = []
    for event in events:
        lines.append(f"[{event['level']}] {event['ts']} {event['watchman']}: {event['text']}")
    return subject, "\n".join(lines)


def _send(config, recipients, subject, body):
    notify_cfg = config["notify"]
    message = EmailMessage()
    message["From"] = notify_cfg.get("user", "")
    message["To"] = ", ".join(recipients)
    message["Subject"] = subject
    message.set_content(body)
    context = ssl.create_default_context()
    with smtplib.SMTP(notify_cfg.get("smtp_host", "smtp.gmail.com"),
                      int(notify_cfg.get("smtp_port", 587)), timeout=30) as server:
        server.starttls(context=context)
        server.login(notify_cfg.get("user", ""), notify_cfg.get("password", ""))
        server.send_message(message)


def notify(config, events):
    notify_cfg = config.get("notify") or {}
    if not notify_cfg.get("enabled"):
        return False
    alerts = [e for e in events if LEVEL_ORDER.get(e.get("level"), 0) >= 1]
    if not alerts:
        return False
    cooldown = max(1, int(notify_cfg.get("cooldown_minutes", 15))) * 60
    now = time.time()
    fresh = [e for e in alerts if now - _state.get(e["text"], 0) >= cooldown]
    if not fresh:
        return False

    to_recipients = list(notify_cfg.get("to") or [])
    sms_recipients = list(notify_cfg.get("sms") or [])
    subject, body = _compose(fresh)
    compact = subject + "\n" + fresh[0]["text"]
    compact = compact[:160]

    sent = False
    if to_recipients:
        try:
            _send(config, to_recipients, subject, body)
            sent = True
        except Exception as exc:
            print(f"watcher: email send failed: {exc}", file=sys.stderr)
    if sms_recipients:
        try:
            _send(config, sms_recipients, subject, compact)
            sent = True
        except Exception as exc:
            print(f"watcher: SMS send failed: {exc}", file=sys.stderr)
    if sent:
        for event in fresh:
            _state[event["text"]] = now
    return sent


def send_test(config):
    event = {
        "level": "warn",
        "watchman": "test",
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "text": "Test alert from the Hearth Watcher. If you got this, escalation works.",
    }
    for key in list(_state):
        _state.pop(key)
    return notify(config, [event])

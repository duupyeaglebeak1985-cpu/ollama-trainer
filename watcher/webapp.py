"""Hearth Watcher web UI: token-gated status page, same shape as the trainer's webapp.

Run on the Hearth:

    python3 -m watcher            # serve on 127.0.0.1:8760
    python3 -m watcher --host 0.0.0.0 --port 8760

Open the printed address (over Tailscale from the phone), enter the token.
"""

import argparse
import json
import os
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .core import CONFIG_DIR, load_config, sweep
from .judge import explain_events
from .notify import notify

TOKEN = None
CONFIG = None
LOCK = threading.Lock()
LAST = {"report": None, "judge": None, "sweeping": False, "paused": False}


def _load_token(explicit):
    if explicit:
        return explicit.strip()
    os.makedirs(CONFIG_DIR, exist_ok=True)
    path = os.path.join(CONFIG_DIR, "web_token")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            token = fh.read().strip()
        if token:
            return token
    token = secrets.token_hex(8)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(token)
    os.chmod(path, 0o600)
    return token


def run_sweep(with_judge=True):
    with LOCK:
        LAST["sweeping"] = True
    try:
        report = sweep(CONFIG)
        verdict = explain_events(CONFIG, report.get("events", [])) if with_judge else None
        try:
            notify(CONFIG, report.get("events", []))
        except Exception:
            pass
        with LOCK:
            LAST["report"] = report
            LAST["judge"] = verdict
    finally:
        with LOCK:
            LAST["sweeping"] = False


def background_loop():
    while True:
        if not LAST["paused"]:
            try:
                run_sweep()
            except Exception:
                pass
            interval = CONFIG.get("interval", 30)
        else:
            interval = 5
        time.sleep(max(5, int(interval)))


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hearth Watcher</title><style>
:root{--bg:#161210;--panel:#221b14;--edge:#3d2f1e;--ink:#f0e6d2;--dim:#a89468;--acc:#e8a33d;--gold:#ffd166;--ok:#7fb069;--warn:#e8a33d;--crit:#ef476f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{padding:14px 18px;border-bottom:2px solid var(--edge);display:flex;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:19px;margin:0;color:var(--gold)}
.badge{padding:2px 12px;border-radius:12px;font-size:13px;font-weight:700}
.b-ok{background:#233322;color:var(--ok)}.b-warn{background:#3a2c12;color:var(--warn)}.b-crit{background:#3a1520;color:var(--crit)}
.b-unknown{background:#2a251d;color:var(--dim)}
main{padding:14px 18px;max-width:1100px;margin:0 auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--edge);border-radius:10px;padding:12px 14px}
.card h2{margin:0 0 8px;font-size:14px;letter-spacing:.08em;text-transform:uppercase;color:var(--acc)}
.card h2 .st{float:right;font-size:12px;letter-spacing:0;text-transform:none}
.bar{height:9px;background:#14100b;border-radius:5px;overflow:hidden;margin:4px 0 8px}
.bar>i{display:block;height:100%;background:var(--acc)}
.bar>i.hot{background:var(--crit)}
.row{display:flex;justify-content:space-between;font-size:13px;color:var(--dim)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.up{background:var(--ok)}.down{background:var(--crit)}
#events{margin-top:14px}.evt{padding:7px 10px;border-left:3px solid var(--edge);margin:6px 0;background:var(--panel);border-radius:0 8px 8px 0;font-size:14px}
.evt-warn{border-color:var(--warn)}.evt-crit{border-color:var(--crit)}
#judge{margin-top:12px;background:var(--panel);border:1px solid var(--edge);border-radius:10px;padding:10px 14px;color:var(--gold);white-space:pre-wrap}
#judge:empty{display:none}
.meta{color:var(--dim);font-size:12px;margin-top:10px}
button{background:var(--acc);border:0;color:#1c1509;font-weight:700;padding:7px 14px;border-radius:8px;cursor:pointer}
button.sec{background:var(--panel);color:var(--ink);border:1px solid var(--edge)}
</style></head><body>
<header><h1>&#128296; Hearth Watcher</h1><span id="overall" class="badge b-unknown">...</span>
<button id="sweep" class="sec">Sweep now</button><button id="pause" class="sec">Pause</button></header>
<main><div id="grid" class="grid"></div><div id="judge"></div><div id="events"></div>
<div class="meta" id="meta"></div></main>
<script>
const cfg={machine:[['ram_pct','RAM',v=>v.toFixed(0)+'%'],['swap_pct','Swap',v=>v.toFixed(0)+'%'],['disk_pct','Disk',v=>v.toFixed(0)+'%']],
gpu:[['util_pct','GPU util',v=>v.toFixed(0)+'%'],['temp_c','GPU temp',v=>v+'C'],['mem_used','GPU mem',v=>v+' MiB']]};
function esc(s){return (s??'').toString().replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function meter(label,val,fmt,hot){if(val==null)return '';const pct=Math.max(0,Math.min(100,val));
return `<div class="row"><span>${label}</span><span>${fmt(val)}</span></div>
<div class="bar"><i class="${hot?'hot':''}" style="width:${pct}%"></i></div>`}
async function refresh(){try{const r=await fetch('/api/status');if(r.status===401){location.href='/';return}
const d=await r.json();const o=document.getElementById('overall');
o.textContent=d.report?d.report.overall:'no sweep yet';o.className='badge b-'+(d.report?d.report.overall.toLowerCase():'unknown');
let h='';
for(const [name,st] of Object.entries(d.report?d.report.watchmen:{})){
h+=`<div class="card"><h2>${esc(name)}<span class="st">${esc(st.status)}</span></h2>`;
if(name==='machine'){h+=meter('RAM',st.ram_pct,v=>v+'%',st.ram_pct>=90)+meter('Disk',st.disk_pct,v=>v+'%',st.disk_pct>=90);
h+=meter('Load',st.load_1,v=>v+' on '+st.cores+' cores',false);
if(st.gpu){h+=meter('GPU',st.gpu.util_pct,v=>v+'%',false)+meter('GPU temp',st.gpu.temp_c,v=>v+'C',st.gpu.temp_c>=85)+`<div class="row"><span>VRAM</span><span>${st.gpu.mem_used} / ${st.gpu.mem_total} MiB</span></div>`}}
else if(st.ports){for(const [label,p] of Object.entries(st.ports)){h+=`<div class="row"><span><span class="dot ${p.up?'up':'down'}"></span>${esc(label)} :${p.port}</span><span>${p.up?'up':'DOWN'}</span></div>`}}
else if(name==='ollama'){h+=`<div class="row"><span><span class="dot ${st.up?'up':'down'}"></span>server</span><span>${st.up?'up':'DOWN'}</span></div>`;
if(st.models&&st.models.length)h+=`<div class="row"><span>resident models</span><span>${esc(st.models.join(', '))}</span></div>`}
else if(name==='network'){h+=`<div class="row"><span>SSH failures / logins (recent window)</span><span>${st.ssh_failed} / ${st.ssh_accepted}</span></div>`;
h+=`<div class="row"><span>auth log readable</span><span>${st.log_readable?'yes':'no (needs sudo)'}</span></div>`;
for(const [path,ok] of Object.entries(st.canaries||{})){h+=`<div class="row"><span><span class="dot ${ok?'up':'down'}"></span>canary ${esc(path)}</span><span>${ok?'present':'MISSING'}</span></div>`}}
h+='</div>'}
document.getElementById('grid').innerHTML=h||'<div class="card">First sweep running...</div>';
document.getElementById('judge').textContent=d.judge||'';
const ev=d.report?d.report.events:[];
document.getElementById('events').innerHTML='<div class="card"><h2>Events</h2>'+(
ev.length?ev.map(e=>`<div class="evt evt-${e.level}">[${esc(e.level)}] ${esc(e.ts)}<br>${esc(e.text)}</div>`).join('')
:'<div class="evt">All quiet.</div>')+'</div>';
document.getElementById('meta').textContent=d.report?`last sweep ${d.report.ts} (took ${d.report.elapsed}s)`+`${d.paused?' - PAUSED':''}`:'waiting...';
}catch(e){}}
document.getElementById('sweep').onclick=async()=>{await fetch('/api/sweep',{method:'POST'});refresh()};
document.getElementById('pause').onclick=async e=>{await fetch('/api/pause',{method:'POST'});e.target.textContent=await (await fetch('/api/status')).json().then(d=>d.paused?'Resume':'Pause')};
refresh();setInterval(refresh,5000);
</script></body></html>"""

LOGIN = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hearth Watcher</title><style>
body{margin:0;background:#161210;color:#f0e6d2;font:16px system-ui,sans-serif;display:flex;min-height:100vh;align-items:center;justify-content:center}
form{background:#221b14;border:1px solid #3d2f1e;padding:28px;border-radius:12px;text-align:center}
h1{color:#ffd166;font-size:19px}input{margin-top:12px;padding:9px 12px;border-radius:8px;border:1px solid #3d2f1e;background:#14100b;color:#f0e6d2;font-size:15px}
button{display:block;margin:12px auto 0;background:#e8a33d;border:0;color:#1c1509;font-weight:700;padding:9px 22px;border-radius:8px;cursor:pointer}
</style></head><body><form method="POST" action="/">
<h1>Hearth Watcher</h1><p>Enter the token shown on the Hearth.</p>
<input name="token" placeholder="access token" autofocus><button>Open</button></form></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_html(self, text, code=200, cookie=None):
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _cookie_token(self):
        header = self.headers.get("Cookie", "")
        for part in header.split(";"):
            name, _, value = part.strip().partition("=")
            if name == "token":
                return value
        return None

    def _authorized(self):
        return self._cookie_token() == TOKEN

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/status":
            if not self._authorized():
                self._send_json({"error": "unauthorized"}, code=401)
                return
            with LOCK:
                payload = {
                    "report": LAST["report"],
                    "judge": LAST["judge"],
                    "paused": LAST["paused"],
                    "sweeping": LAST["sweeping"],
                }
            self._send_json(payload)
            return
        if parsed.path == "/":
            query = urllib.parse.parse_qs(parsed.query)
            if query.get("token", [""])[0] == TOKEN:
                self._send_html(PAGE, cookie="token=" + TOKEN + "; Path=/")
                return
            if self._authorized():
                self._send_html(PAGE)
                return
            self._send_html(LOGIN)
            return
        self._send_html("Not found.", code=404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
        fields = urllib.parse.parse_qs(body)
        if parsed.path == "/" or parsed.path == "/login":
            if fields.get("token", [""])[0].strip() == TOKEN:
                self._send_html(PAGE, cookie="token=" + TOKEN + "; Path=/")
                return
            self._send_html(
                LOGIN.replace("<p>", '<p style="color:#ef476f">Wrong token.</p><p>', 1)
            )
            return
        if not self._authorized():
            self._send_json({"error": "unauthorized"}, code=401)
            return
        if parsed.path == "/api/sweep":
            if not LAST["sweeping"]:
                threading.Thread(target=run_sweep, daemon=True).start()
            self._send_json({"ok": True})
            return
        if parsed.path == "/api/pause":
            with LOCK:
                LAST["paused"] = not LAST["paused"]
                paused = LAST["paused"]
            self._send_json({"ok": True, "paused": paused})
            return
        self._send_json({"error": "unknown"}, code=404)


def main(argv=None):
    global TOKEN, CONFIG
    parser = argparse.ArgumentParser(prog="python3 -m watcher.webapp")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args(argv)

    CONFIG = load_config()
    TOKEN = _load_token(args.token)
    host = args.host or CONFIG.get("host", "127.0.0.1")
    port = args.port or CONFIG.get("port", 8760)

    threading.Thread(target=background_loop, daemon=True).start()

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Hearth Watcher serving on http://{host}:{port}")
    print(f"  Access token: {TOKEN}  (stored in {CONFIG_DIR}/web_token)")
    if host in ("0.0.0.0", "::"):
        print("  From the phone: http://<hearth-tailscale-ip>:%d/?token=%s" % (port, TOKEN))
    print("  Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

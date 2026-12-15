"""Phone-friendly web companion: same engine as the desktop app, served over HTTP.

Run on the machine that runs Ollama (the Hearth):

    ./run-web.sh            # or: python3 -m trainer.webapp

Then open the printed address from the phone's browser (over Tailscale or LAN)
and enter the token printed in the terminal.
"""

import argparse
import email
import json
import os
import secrets
import subprocess
import tempfile
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import SYSTEM_PROMPT, run_agent
from .artifacts import load_artifact
from .curriculum import (
    CATEGORIES,
    DEFAULT_COUNT,
    MAX_COUNT,
    MIN_COUNT,
    build_questions,
    questions_for_category,
    refresh_datasets,
)
from .datasets import (
    all_datasets,
    delete_user,
    entries_from_text,
    is_user,
    parse_text,
    save_user,
    user_dir,
    unique_name,
)
from .grader import grade_answer
from .ollama_client import OllamaClient, OllamaError
from .progress import lifetime_stats, record_score, summary_text
from .question_bank import delete_set, list_sets, load_set, save_set
from .question_gen import generate_from_text

CONFIG_DIR = os.path.dirname(user_dir())
MAX_BODY = 40 * 1024 * 1024
CLIENT = OllamaClient()
STATE = {}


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


def _collector(log):
    def emit(kind, payload):
        log.append({"kind": kind, "text": str(payload)})

    return emit


def _quiz_name(filename):
    return os.path.splitext(filename)[0] + " quiz"


LOGIN_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ollama Trainer</title><style>
body{background:#0e0e10;color:#ececec;font-family:system-ui,sans-serif;
display:flex;min-height:100vh;margin:0;align-items:center;justify-content:center}
form{background:#18181b;padding:28px;border-radius:14px;width:min(88vw,340px)}
h1{font-size:20px;color:#ff9f1c;margin:0 0 6px}
p{color:#8a8a93;font-size:13px;margin:0 0 16px}
input{width:100%;box-sizing:border-box;background:#232327;color:#ececec;border:1px solid #333;
border-radius:8px;padding:11px;font-size:16px}
button{width:100%;margin-top:12px;background:#ff9f1c;color:#000;border:0;border-radius:8px;
padding:12px;font-size:16px;font-weight:700}
</style></head><body><form method="post" action="/login">
<h1>Ollama Trainer</h1><p>Enter the token shown in the terminal on the machine running Ollama.</p>
<input name="token" placeholder="access token" autofocus>
<button type="submit">Open app</button></form></body></html>"""

APP_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ollama Trainer</title><style>
:root{--bg:#0e0e10;--panel:#18181b;--field:#232327;--orange:#ff9f1c;--yellow:#ffd60a;
--green:#06d6a0;--red:#ef476f;--text:#ececec;--muted:#8a8a93}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--text);font-family:system-ui,sans-serif;margin:0;
padding-bottom:64px;font-size:15px}
header{padding:12px 14px;background:var(--panel);position:sticky;top:0;z-index:5}
header h1{margin:0;font-size:16px;color:var(--orange)}
header select{width:100%;margin-top:8px}
main{padding:12px}
.tab{display:none}.tab.on{display:block}
select,input,textarea{background:var(--field);color:var(--text);border:1px solid #333;
border-radius:8px;padding:9px;font-size:15px;width:100%}
textarea{min-height:150px;font-family:ui-monospace,monospace;font-size:13px}
button{background:var(--orange);color:#000;border:0;border-radius:8px;padding:10px 14px;
font-size:15px;font-weight:700;margin:6px 6px 0 0}
button.sec{background:var(--field);color:var(--text);border:1px solid #444;font-weight:400}
button.warn{background:var(--red);color:#fff}
.row{display:flex;gap:8px;align-items:center;margin-top:8px}
.row>*{flex:1}
.log{background:#121214;border:1px solid #26262b;border-radius:10px;padding:10px;
min-height:120px;max-height:46vh;overflow-y:auto;font-family:ui-monospace,monospace;
font-size:12.5px;line-height:1.55;white-space:pre-wrap;word-break:break-word}
.log .user{color:var(--yellow)}.log .assistant{color:var(--text)}
.log .tool{color:var(--orange)}.log .status{color:var(--muted)}
.log .error{color:var(--red)}.log .grade{color:var(--green)}
.card{background:var(--panel);border-radius:12px;padding:12px;margin-bottom:12px}
.card h3{margin:0 0 8px;font-size:14px;color:var(--yellow)}
.qitem{display:block;width:100%;text-align:left;background:var(--field);color:var(--text);
border:1px solid #333;border-radius:8px;padding:9px;margin-top:6px;font-weight:400;font-size:13.5px}
.verdict{font-size:17px;font-weight:700;color:var(--orange);margin-top:8px}
.muted{color:var(--muted);font-size:12.5px}
.ok{color:var(--green)}.bad{color:var(--red)}
nav{position:fixed;bottom:0;left:0;right:0;display:flex;background:var(--panel);z-index:5;
border-top:1px solid #26262b}
nav button{flex:1;background:none;color:var(--muted);border-radius:0;margin:0;padding:12px 2px;
font-size:11.5px;font-weight:600}
nav button.on{color:var(--orange);box-shadow:inset 0 3px 0 var(--orange)}
pre{white-space:pre-wrap;word-break:break-word;font-family:ui-monospace,monospace;font-size:12.5px;
background:#121214;border-radius:10px;padding:10px;border:1px solid #26262b}
</style></head><body>
<header><h1>Ollama Trainer</h1><select id="model"></select></header>
<main>
<section class="tab on" id="tab-chat">
  <div class="log" id="chatlog"></div>
  <div class="row"><input id="chatin" placeholder="Message the agent"></div>
  <button onclick="sendChat()">Send</button>
  <button class="sec" onclick="newChat()">New chat</button>
</section>
<section class="tab" id="tab-train">
  <div class="card"><h3>Start a set</h3>
    <select id="cat"></select>
    <div class="row"><span class="muted">Questions</span>
      <input type="number" id="count" min="__MIN__" max="__MAX__" value="__DEF__"></div>
    <button onclick="startSet()">Build set</button></div>
  <div id="qlist"></div>
  <div class="card" id="qdetail" style="display:none"><h3 id="qtitle"></h3>
    <pre id="qprompt"></pre><div id="qanswer"></div>
    <button onclick="askQ()">Ask the agent</button>
    <button onclick="gradeQ()">Grade</button>
    <button class="sec" onclick="hideDetail()">Close</button></div>
</section>
<section class="tab" id="tab-learn">
  <div class="card"><h3>Load an artifact</h3>
    <input type="file" id="learnfile">
    <button onclick="uploadArtifact()">Upload</button>
    <div class="muted" id="learninfo" style="margin-top:8px"></div></div>
  <div class="card"><h3>Model work</h3>
    <div class="row"><span class="muted">Questions</span>
      <input type="number" id="gencount" min="5" max="200" value="100"></div>
    <button onclick="learnRun()">Learn this</button>
    <button onclick="learnGen()">Auto-generate</button>
    <div class="muted" id="learnstatus" style="margin-top:8px"></div></div>
  <div class="log" id="learnlog"></div>
</section>
<section class="tab" id="tab-data">
  <div class="card"><h3>Lookup datasets</h3>
    <select id="dsname" onchange="loadDs()"></select>
    <div class="row"><input id="dsnew" placeholder="new dataset name"></div>
    <textarea id="dstext" placeholder="key: value lines, or a pasted JSON object"></textarea>
    <button onclick="saveDs()">Save</button>
    <button class="warn" onclick="deleteDs()">Delete</button>
    <button class="sec" onclick="refreshData()">Refresh</button></div>
</section>
<section class="tab" id="tab-duel">
  <div class="card"><h3>Head-to-head</h3>
    <div class="row"><select id="duela"></select><select id="duelb"></select></div>
    <textarea id="duelq" placeholder="Question for both models"></textarea>
    <div class="row"><input id="duelexp" placeholder="expected answer (for grading)"></div>
    <select id="duelgrader"><option value="contains">contains</option>
      <option value="exact">exact</option><option value="numeric">numeric</option></select>
    <button onclick="runDuel()">Run duel</button></div>
  <div class="row"><div class="log" id="duelloga" style="min-height:80px"></div>
    <div class="log" id="duellogb" style="min-height:80px"></div></div>
  <div class="verdict" id="duelverdict"></div>
</section>
<section class="tab" id="tab-stats">
  <div class="card"><h3>Lifetime scoreboard</h3><div id="lifetime" class="verdict"></div></div>
  <div class="card"><h3>Progress</h3><pre id="progress"></pre>
    <button class="sec" onclick="refreshStats()">Refresh</button></div>
</section>
</main>
<nav>
  <button data-t="chat" class="on">Chat</button>
  <button data-t="train">Train</button>
  <button data-t="learn">Learn</button>
  <button data-t="data">Data</button>
  <button data-t="duel">Duel</button>
  <button data-t="stats">Stats</button>
</nav>
<script>
let S={model:"",messages:[],questions:[],current:null,answer:"",tools:[],meta:null,artifact:null};
const $=id=>document.getElementById(id);
const esc=s=>(s||"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function api(path,body){
  const opt=body instanceof FormData?{method:"POST",body}:
    {method:"POST",headers:{"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body)};
  const r=await fetch(path,opt);
  const j=await r.json().catch(()=>({error:"bad response"}));
  if(!r.ok||j.error)throw new Error(j.error||("HTTP "+r.status));
  return j;
}
function line(el,kind,text){
  const d=document.createElement("div");d.className=kind==="user"?"user":kind==="assistant"?"assistant":
    kind==="error"?"error":kind==="grade"?"grade":(kind==="tool_call"||kind==="tool_result")?"tool":"status";
  d.textContent=text;el.appendChild(d);el.scrollTop=el.scrollHeight;
}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{
  document.querySelectorAll("nav button").forEach(x=>x.classList.remove("on"));
  document.querySelectorAll(".tab").forEach(x=>x.classList.remove("on"));
  b.classList.add("on");$("tab-"+b.dataset.t).classList.add("on");
});
$("chatin").addEventListener("keydown",e=>{if(e.key==="Enter")sendChat();});
function fill(sel,items,keep){
  const v=keep||sel.value;sel.innerHTML="";
  items.forEach(i=>{const o=document.createElement("option");o.textContent=i;sel.appendChild(o);});
  if(items.includes(v))sel.value=v;
}
async function loadMeta(){
  try{S.meta=await api("/api/meta");}catch(e){alert(e.message);return;}
  const m=S.meta;
  fill($("model"),m.models.length?m.models:["(no models found)"]);
  if(m.ollama_error)line($("chatlog"),"error","Ollama: "+m.ollama_error);
  fill($("cat"),["All"].concat(m.categories));
  fill($("duela"),m.models.length?m.models:["(no models found)"]);
  fill($("duelb"),m.models.length?m.models:["(no models found)"]);
  fillDs(m.datasets);
  refreshStats();
  if(m.bank.length){
    line($("chatlog"),"status","Saved question sets: "+m.bank.map(b=>b.name+" ("+b.count+"q)").join(", "));
  }
}
function fillDs(datasets){
  const names=Object.keys(datasets||{}).sort();
  fill($("dsname"),names.map(n=>n+" ("+datasets[n]+")").concat(names.length?[]:["(none yet)"]));
}
async function refreshData(){
  const m=await api("/api/meta");fillDs(m.datasets);
}
async function sendChat(){
  const text=$("chatin").value.trim();if(!text)return;
  $("chatin").value="";line($("chatlog"),"user","You: "+text);
  S.messages.push({role:"user",content:text});
  try{
    const r=await api("/api/chat",{model:S.model,messages:S.messages});
    S.messages=r.messages;r.log.forEach(l=>line($("chatlog"),l.kind,l.text));
  }catch(e){line($("chatlog"),"error","Error: "+e.message);}
}
function newChat(){S.messages=[];$("chatlog").innerHTML="";}
async function startSet(){
  try{
    const r=await api("/api/questions",{category:$("cat").value,count:+$("count").value});
    S.questions=r.questions;renderQList();
  }catch(e){alert(e.message);}
}
function renderQList(){
  $("qlist").innerHTML="";
  S.questions.forEach((q,i)=>{
    const b=document.createElement("button");b.className="qitem";
    b.textContent=(i+1)+". "+q.prompt.slice(0,110);
    b.onclick=()=>showQ(i);$("qlist").appendChild(b);
  });
}
function showQ(i){
  S.current=S.questions[i];S.answer="";S.tools=[];
  $("qtitle").textContent="Question "+(i+1)+" of "+S.questions.length+" ["+S.current.id+"]";
  $("qprompt").textContent=S.current.prompt;
  $("qanswer").innerHTML="";$("qdetail").style.display="block";
  window.scrollTo(0,0);
}
function hideDetail(){$("qdetail").style.display="none";}
async function askQ(){
  const q=S.current;if(!q)return;
  $("qanswer").innerHTML='<span class="muted">Agent working...</span>';
  try{
    const r=await api("/api/ask",{model:S.model,question:q.prompt});
    S.answer=r.answer;S.tools=r.tools_used;
    const box=$("qanswer");box.innerHTML="";
    r.log.forEach(l=>{const d=document.createElement("div");d.className="muted";
      d.textContent=l.text;box.appendChild(d);});
    const p=document.createElement("p");p.innerHTML="<b>Answer:</b> "+esc(r.answer);box.appendChild(p);
  }catch(e){$("qanswer").innerHTML='<span class="bad">Error: '+esc(e.message)+"</span>";}
}
async function gradeQ(){
  const q=S.current;if(!q||!S.answer){alert("Ask the agent first.");return;}
  try{
    const r=await api("/api/grade",{question:q,answer:S.answer,tools_used:S.tools});
    const s=r.result.score;
    $("qanswer").innerHTML+='<p class="'+(s==100?"ok":s>0?"":"bad")+'"><b>'+
      (s==100?"PASS":s>0?"PARTIAL":"FAIL")+" ("+s+"/100)</b> — "+esc(r.result.detail)+"</p>";
    showLifetime(r.lifetime);
  }catch(e){alert(e.message);}
}
function showLifetime(l){
  if(!l)return;
  const total=l.correct+l.failed;
  const pct=total?Math.round(100*l.correct/total):0;
  $("lifetime").textContent="✔ "+l.correct+"   ✘ "+l.failed+"   ("+pct+"%)";
}
async function refreshStats(){
  try{const r=await api("/api/progress");
    showLifetime(r.lifetime);$("progress").textContent=r.summary;}catch(e){}
}
async function uploadArtifact(){
  const f=$("learnfile").files[0];if(!f){alert("Pick a file first.");return;}
  const fd=new FormData();fd.append("file",f);
  $("learninfo").textContent="Uploading...";
  try{
    const r=await api("/api/learn-upload",fd);
    S.artifact=r;
    $("learninfo").innerHTML="<b class='ok'>"+esc(r.name)+"</b> ("+r.kind+") → dataset '<b>"+
      esc(r.dataset)+"</b>' with "+r.entries+" entries";
    $("learnlog").innerHTML="";
    line($("learnlog"),"status",r.preview.slice(0,1500));
    refreshData();
  }catch(e){$("learninfo").innerHTML='<span class="bad">'+esc(e.message)+"</span>";}
}
async function learnRun(){
  if(!S.artifact){alert("Upload an artifact first.");return;}
  $("learnstatus").textContent="Model is learning...";
  try{
    const r=await api("/api/learn-run",{model:S.model});
    $("learnlog").innerHTML="";
    line($("learnlog"),"assistant",r.description);
    $("learnstatus").textContent="Saved to dataset '"+r.dataset+"' ("+r.entries+" entries).";
    refreshData();
  }catch(e){$("learnstatus").innerHTML='<span class="bad">'+esc(e.message)+"</span>";}
}
async function learnGen(){
  if(!S.artifact){alert("Upload an artifact first.");return;}
  $("learnstatus").textContent="Generating questions (this can take a while)...";
  try{
    const r=await api("/api/learn-generate",{model:S.model,count:+$("gencount").value});
    S.questions=r.questions;
    $("learnstatus").innerHTML="<span class='ok'>Saved '"+esc(r.bank)+"' with "+
      r.questions.length+" questions.</span> Open the Train tab — the set is loaded there.";
    renderQList();
  }catch(e){$("learnstatus").innerHTML='<span class="bad">'+esc(e.message)+"</span>";}
}
async function loadDs(){
  const name=$("dsname").value.split(" (")[0];
  if(!name)return;
  try{const r=await api("/api/dataset-get?name="+encodeURIComponent(name));
    $("dstext").value=r.text;}catch(e){alert(e.message);}
}
async function saveDs(){
  let name=($("dsnew").value||$("dsname").value.split(" (")[0]).trim().toLowerCase().replace(/ /g,"_");
  if(!name){alert("Pick or enter a dataset name.");return;}
  try{
    const r=await api("/api/dataset-save",{name:name,text:$("dstext").value});
    $("dsnew").value="";await refreshData();
    fill($("dsname"),Object.keys(r.datasets).map(n=>n+" ("+r.datasets[n]+")"));
    $("dsname").value=name+" ("+r.datasets[name]+")";
    alert("Saved '"+name+"' with "+r.count+" entries.");
  }catch(e){alert(e.message);}
}
async function deleteDs(){
  const name=$("dsname").value.split(" (")[0];if(!name)return;
  if(!confirm("Delete dataset '"+name+"'?"))return;
  try{await api("/api/dataset-delete",{name:name});await refreshData();$("dstext").value="";
    alert("Deleted.");}catch(e){alert(e.message);}
}
async function runDuel(){
  $("duelverdict").textContent="Running both models...";
  $("duelloga").innerHTML="";$("duellogb").innerHTML="";
  try{
    const r=await api("/api/duel",{model_a:$("duela").value,model_b:$("duelb").value,
      question:$("duelq").value,expected:$("duelexp").value,grader:$("duelgrader").value});
    r.log_a.forEach(l=>line($("duelloga"),l.kind,l.text));
    r.log_b.forEach(l=>line($("duellogb"),l.kind,l.text));
    $("duelverdict").textContent=r.verdict;
  }catch(e){$("duelverdict").innerHTML='<span class="bad">'+esc(e.message)+"</span>";}
}
loadMeta();
</script></body></html>"""


class WebHandler(BaseHTTPRequestHandler):
    server_version = "OllamaTrainer/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send_html(self, text, code=200, cookie=None):
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _cookie_token(self):
        raw = self.headers.get("Cookie") or ""
        for part in raw.split(";"):
            if part.strip().startswith("ot="):
                return part.strip()[3:]
        return ""

    def _authorized(self):
        return self._cookie_token() == TOKEN

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("Request body too large.")
        return self.rfile.read(length) if length else b""

    def _json_body(self):
        raw = self._read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _redirect(self, cookie):
        self.send_response(303)
        self.send_header("Location", "/")
        self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/favicon.ico":
            self._send_json({}, 404)
            return
        if parsed.path != "/":
            self._send_json({"error": "Not found."}, 404)
            return
        query = urllib.parse.parse_qs(parsed.query)
        if query.get("token", [""])[0] == TOKEN:
            self._redirect(
                "ot=" + TOKEN + "; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000"
            )
            return
        if self._authorized():
            page = APP_PAGE.replace("__MIN__", str(MIN_COUNT))
            page = page.replace("__MAX__", str(MAX_COUNT))
            page = page.replace("__DEF__", str(DEFAULT_COUNT))
            self._send_html(page)
        else:
            self._send_html(LOGIN_PAGE)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/login":
            fields = urllib.parse.parse_qs(self._read_body().decode("utf-8"))
            if fields.get("token", [""])[0].strip() == TOKEN:
                self._redirect(
                    "ot=" + TOKEN + "; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000"
                )
            else:
                self._send_html(
                    LOGIN_PAGE.replace(
                        "<h1>", '<h1>Wrong token.</h1><h1 style="color:#ef476f">&nbsp;</h1><h1>'
                    ),
                    401,
                )
            return
        if not self._authorized():
            self._send_json({"error": "Not signed in."}, 401)
            return
        try:
            if path == "/api/learn-upload":
                result = self._api_learn_upload()
            else:
                body = self._json_body()
                handler = API_POST.get(path)
                if handler is None:
                    self._send_json({"error": "Not found."}, 404)
                    return
                result = handler(body, self)
            self._send_json(result)
        except OllamaError as exc:
            self._send_json({"error": str(exc)}, 502)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _parse_multipart(self):
        ctype = self.headers.get("Content-Type", "")
        body = self._read_body()
        msg = email.message_from_bytes(
            b"Content-Type: " + ctype.encode("latin-1", errors="replace")
            + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        )
        fields, files = {}, {}
        for part in msg.get_payload():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            data = part.get_payload(decode=True) or b""
            if filename:
                files[name or "file"] = (filename, data)
            elif name:
                fields[name] = data.decode("utf-8", errors="replace")
        return fields, files

    def _api_learn_upload(self):
        _fields, files = self._parse_multipart()
        if "file" not in files:
            raise ValueError("No file received.")
        filename, data = files["file"]
        filename = os.path.basename(filename) or "upload.txt"
        suffix = os.path.splitext(filename)[1]
        fd, tmppath = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, data)
            os.close(fd)
            artifact = load_artifact(tmppath)
        finally:
            os.unlink(tmppath)
        artifact["name"] = filename
        dataset = unique_name(filename)
        entries = entries_from_text(artifact["text"], filename, artifact["kind"])
        save_user(dataset, entries)
        refresh_datasets()
        token = self._cookie_token()
        STATE[token] = {"artifact": artifact, "dataset": dataset, "entries": entries}
        return {
            "name": filename,
            "kind": artifact["kind"],
            "size": artifact["size"],
            "dataset": dataset,
            "entries": len(entries),
            "preview": artifact["text"][:4000],
        }


def _api_models(_body, _handler):
    return {"models": CLIENT.list_models()}


def _api_meta(_body, _handler):
    try:
        models = CLIENT.list_models()
        ollama_error = ""
    except OllamaError as exc:
        models, ollama_error = [], str(exc)
    bank = [
        {"name": entry["name"], "count": len(entry["questions"]), "created": entry["created"]}
        for entry in list_sets()
    ]
    datasets = {name: len(entries) for name, entries in all_datasets().items()}
    return {
        "models": models,
        "ollama_error": ollama_error,
        "categories": [c for c in CATEGORIES if c != "All"] if "All" in CATEGORIES else list(CATEGORIES),
        "min": MIN_COUNT,
        "max": MAX_COUNT,
        "default": DEFAULT_COUNT,
        "datasets": datasets,
        "bank": bank,
    }


def _api_chat(body, _handler):
    model = (body.get("model") or "").strip()
    if not model:
        raise ValueError("Pick a model first.")
    messages = [dict(m) for m in (body.get("messages") or [])]
    if not messages:
        raise ValueError("Empty conversation.")
    log = []
    answer, tools_used = run_agent(CLIENT, model, messages, _collector(log))
    return {"messages": messages, "log": log, "answer": answer, "tools_used": tools_used}


def _api_ask(body, _handler):
    model = (body.get("model") or "").strip()
    question = (body.get("question") or "").strip()
    if not model:
        raise ValueError("Pick a model first.")
    if not question:
        raise ValueError("Empty question.")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    log = []
    answer, tools_used = run_agent(CLIENT, model, messages, _collector(log))
    return {"answer": answer, "log": log, "tools_used": tools_used, "messages": messages}


def _api_questions(body, _handler):
    category = (body.get("category") or "All").strip()
    try:
        count = int(body.get("count") or DEFAULT_COUNT)
    except (TypeError, ValueError):
        count = DEFAULT_COUNT
    count = max(MIN_COUNT, min(MAX_COUNT, count))
    questions = build_questions(count)
    if category and category != "All":
        questions = questions_for_category(questions, category)
    return {"questions": questions, "category": category, "count": len(questions)}


def _api_grade(body, _handler):
    question = body.get("question") or {}
    answer = body.get("answer") or ""
    tools_used = body.get("tools_used") or []
    result = grade_answer(question, answer, tools_used)
    record_score(question.get("id", "web-question"), result["score"])
    return {"result": result, "lifetime": lifetime_stats()}


def _api_learn_run(body, _handler):
    state = STATE.get(_handler._cookie_token()) or {}
    artifact = state.get("artifact")
    if not artifact:
        raise ValueError("Upload an artifact first.")
    model = (body.get("model") or "").strip()
    if not model:
        raise ValueError("Pick a model first.")
    if artifact["kind"] == "image":
        message = {
            "role": "user",
            "content": (
                f"Learn this image ({artifact['name']}). Describe its contents in "
                "detail so I can quiz you on it later."
            ),
            "images": artifact["images"],
        }
    else:
        message = {
            "role": "user",
            "content": (
                f"Learn the following content from '{artifact['name']}'. Reply with a "
                "short bullet-point summary so I know you absorbed it. I will ask questions "
                f"afterwards.\n\n{artifact['text'][:12000]}"
            ),
        }
    response = CLIENT.chat(model, [message], None)
    content = (response.get("message") or {}).get("content") or ""
    entries = dict(state.get("entries") or {})
    entries["description"] = content[:1200]
    save_user(state["dataset"], entries)
    refresh_datasets()
    state["entries"] = entries
    return {"description": content, "dataset": state["dataset"], "entries": len(entries)}


def _api_learn_generate(body, _handler):
    state = STATE.get(_handler._cookie_token()) or {}
    artifact = state.get("artifact")
    if not artifact:
        raise ValueError("Upload an artifact first.")
    model = (body.get("model") or "").strip()
    if not model:
        raise ValueError("Pick a model first.")
    if artifact["kind"] == "image":
        context = (state.get("entries") or {}).get("description", "")
        if not context:
            raise ValueError("Press 'Learn this' on the image first, then generate.")
        images = artifact["images"]
    else:
        context = artifact["text"][:12000]
        images = None
    try:
        count = int(body.get("count") or 100)
    except (TypeError, ValueError):
        count = 100
    count = max(5, min(200, count))
    items = generate_from_text(CLIENT, model, context, count, lambda _t: None, images=images)
    questions = [
        {
            "id": f"learn-{index + 1}",
            "category": _quiz_name(artifact["name"]),
            "prompt": item["question"],
            "expected": [item["answer"]],
            "grader": "contains",
            "required_tools": [],
        }
        for index, item in enumerate(items)
    ]
    if not questions:
        raise ValueError("The model did not produce usable questions.")
    save_set(_quiz_name(artifact["name"]), questions)
    return {"questions": questions, "bank": _quiz_name(artifact["name"])}


def _api_bank_save(body, _handler):
    name = (body.get("name") or "").strip()
    questions = body.get("questions") or []
    if not name or not questions:
        raise ValueError("Need a name and questions.")
    return {"slug": save_set(name, questions)}


def _api_bank_delete(body, _handler):
    delete_set((body.get("name") or "").strip())
    return {"ok": True}


def _api_bank_load(body, _handler):
    name = (body.get("name") or "").strip()
    entry = load_set(name)
    if not entry:
        raise ValueError("Set not found.")
    return {"name": entry["name"], "questions": entry["questions"]}


def _api_dataset_get(body, _handler):
    name = (body.get("name") or "").strip()
    entries = all_datasets().get(name)
    if entries is None:
        raise ValueError("Dataset not found.")
    text = "\n".join(f"{key}: {value}" for key, value in sorted(entries.items()))
    return {"name": name, "user": is_user(name), "text": text}


def _api_dataset_save(body, _handler):
    name = (body.get("name") or "").strip().lower().replace(" ", "_")
    if not name:
        raise ValueError("Need a dataset name.")
    mapping = parse_text(body.get("text") or "")
    if not mapping:
        raise ValueError("No valid entries found. Use a JSON object or 'key: value' lines.")
    save_user(name, mapping)
    refresh_datasets()
    datasets = {dname: len(entries) for dname, entries in all_datasets().items()}
    return {"name": name, "count": len(mapping), "datasets": datasets}


def _api_dataset_delete(body, _handler):
    name = (body.get("name") or "").strip()
    if not is_user(name):
        raise ValueError("Built-in datasets cannot be deleted.")
    delete_user(name)
    refresh_datasets()
    return {"ok": True}


def _run_one(model, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    log = []
    answer, tools_used = run_agent(CLIENT, model, messages, _collector(log))
    return answer, tools_used, log


def _api_duel(body, _handler):
    model_a = (body.get("model_a") or "").strip()
    model_b = (body.get("model_b") or "").strip()
    question = (body.get("question") or "").strip()
    if not model_a or not model_b:
        raise ValueError("Pick both models.")
    if not question:
        raise ValueError("Need a question.")
    answer_a, tools_a, log_a = _run_one(model_a, question)
    answer_b, tools_b, log_b = _run_one(model_b, question)
    expected = (body.get("expected") or "").strip()
    if expected:
        key = {
            "expected": [part.strip() for part in expected.split(",") if part.strip()],
            "grader": body.get("grader") or "contains",
            "required_tools": [],
        }
        result_a = grade_answer(key, answer_a, tools_a)
        result_b = grade_answer(key, answer_b, tools_b)
        if result_a["score"] > result_b["score"]:
            verdict = f"{model_a} wins ({result_a['score']} vs {result_b['score']})"
        elif result_b["score"] > result_a["score"]:
            verdict = f"{model_b} wins ({result_b['score']} vs {result_a['score']})"
        else:
            verdict = f"Tie at {result_a['score']}/100"
        log_a.append({"kind": "grade", "text": f"{model_a}: {result_a['score']}/100 - {result_a['detail']}"})
        log_b.append({"kind": "grade", "text": f"{model_b}: {result_b['score']}/100 - {result_b['detail']}"})
    else:
        verdict = "No grading key given — compare the answers yourself."
    return {
        "answer_a": answer_a,
        "answer_b": answer_b,
        "log_a": log_a,
        "log_b": log_b,
        "verdict": verdict,
    }


def _api_progress(_body, _handler):
    return {"summary": summary_text(), "lifetime": lifetime_stats()}


API_POST = {
    "/api/models": _api_models,
    "/api/meta": _api_meta,
    "/api/chat": _api_chat,
    "/api/ask": _api_ask,
    "/api/questions": _api_questions,
    "/api/grade": _api_grade,
    "/api/learn-run": _api_learn_run,
    "/api/learn-generate": _api_learn_generate,
    "/api/bank-save": _api_bank_save,
    "/api/bank-delete": _api_bank_delete,
    "/api/bank-load": _api_bank_load,
    "/api/dataset-get": _api_dataset_get,
    "/api/dataset-save": _api_dataset_save,
    "/api/dataset-delete": _api_dataset_delete,
    "/api/duel": _api_duel,
    "/api/progress": _api_progress,
}

try:
    from .upgrade_api import API_POST_UPGRADES
    API_POST.update(API_POST_UPGRADES)
except Exception:  # upgrade endpoints optional; core webapp works without them
    pass

TOKEN = ""


def main():
    global TOKEN
    parser = argparse.ArgumentParser(description="Ollama Trainer web app for the phone")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8756, help="port (default 8756)")
    parser.add_argument("--token", default="", help="access token (default: generated and stored)")
    args = parser.parse_args()
    TOKEN = _load_token(args.token)
    refresh_datasets()
    server = ThreadingHTTPServer((args.host, args.port), WebHandler)
    print("Ollama Trainer - phone web app")
    print(f"  Access token: {TOKEN}  (stored in {os.path.join(CONFIG_DIR, 'web_token')})")
    print(f"  On this machine: http://localhost:{args.port}/?token={TOKEN}")
    try:
        out = subprocess.run(
            ["hostname", "-I"], capture_output=True, text=True, timeout=5
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        out = []
    for ip in out:
        print(f"  From the phone:  http://{ip}:{args.port}/?token={TOKEN}")
    print("  The phone must be on the same network or the Tailscale tailnet.")
    print("  Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

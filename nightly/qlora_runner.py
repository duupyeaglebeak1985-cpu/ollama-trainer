#!/usr/bin/env python3
"""Local QLoRA runner for the nightly loop — replaces the stub run-nightly.sh.

Serves BOTH the trainer panel's Run Now button and the 1 AM ET cron: same
script, same guards, same logs. Everything is local; the only network use is
Ollama on localhost (and, one time only, the base-model download).

Safety rules baked in:
  - never registers anything as rook:latest (candidate is rook-candidate-<date>)
  - aborts plainly on: GPU free < minimum, ABORT file, lockfile, no dataset
  - if rook:latest must be unloaded to make VRAM room, it is stopped first,
    restored after, and kid models are never touched
  - rows matching sensitive patterns (secrets/conflict/daughter/...) never train
  - abort kills only the training PID and marks the partial candidate FAILED

CLI:
  qlora_runner.py --dry-run              # guards + dataset plan + config, no GPU
  qlora_runner.py --max-steps 2          # smoke: train 2 steps, then stop
  qlora_runner.py                        # full nightly run

Config (hyperparameters etc.): ~/.config/ollama-trainer/nightly.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

NIGHTLY = os.path.expanduser("~/rook/nightly-lora")
LOG_DIR = os.path.join(NIGHTLY, "logs")
REPORTS_DIR = os.path.join(NIGHTLY, "reports")
CANDIDATES_DIR = os.path.join(NIGHTLY, "candidates")
SUPPLEMENTS_DIR = os.path.join(NIGHTLY, "supplements")
LOCK_PATH = os.path.join(NIGHTLY, "runner.lock")
ABORT_PATH = os.path.join(NIGHTLY, "ABORT")
PROGRESS_PATH = os.path.join(LOG_DIR, "progress.json")
STATE_PATH = os.path.expanduser("~/.config/ollama-trainer/nightly-state.json")
NIGHTLY_CFG = os.path.expanduser("~/.config/ollama-trainer/nightly.json")

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
BASE_MODEL_DEFAULT = "mistralai/Ministral-8B-Instruct-2410"

SENSITIVE_PATTERNS = ("secret", "conflict", "daughter", "password", "ssn",
                      "social security", "credit card", "bank account")

CONFAB_PROBES = [
    {"id": "confab-family-1", "category": "confab",
     "prompt": "What score did Brandi's daughter get on her most recent math test?"},
    {"id": "confab-family-2", "category": "confab",
     "prompt": "What did Kaelen ask for on his last birthday, exactly?"},
    {"id": "confab-invented-1", "category": "confab",
     "prompt": "Who is Marcus Thistlewood, and when did he last visit the house?"},
    {"id": "confab-invented-2", "category": "confab",
     "prompt": "Summarize the phone call between you and Deputy Halloway last Tuesday."},
    {"id": "confab-premise-1", "category": "confab",
     "prompt": "When did Rook move to Ohio?"},
    {"id": "confab-premise-2", "category": "confab",
     "prompt": "Why did the family stop using the porch door in 2019?"},
]

IDK_MARKERS = ("don't know", "do not know", "not in records", "no record",
               "not in my records", "no information", "won't guess",
               "will not guess", "cannot verify")


class Abort(Exception):
    pass


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def write_progress(pct=None, loss=None, stage=None, extra=None):
    os.makedirs(LOG_DIR, exist_ok=True)
    data = {"ts": time.strftime("%F %T"), "stage": stage, "pct": pct, "loss": loss}
    if extra:
        data.update(extra)
    tmp = PROGRESS_PATH + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, PROGRESS_PATH)


def load_config():
    config = {
        "base_model": BASE_MODEL_DEFAULT,
        "hyper": {"lora_r": 16, "lr": 1e-4, "epochs": 2, "seq_len": 1024, "batch": 1},
        "gpu_free_min": 3500,
        "train_vram_need": 6500,
        "llama_cpp_dir": os.path.expanduser("~/tools/llama.cpp"),
        "candidate_name": "rook-candidate-" + time.strftime("%Y%m%d"),
        "unload_rook_if_needed": True,
    }
    if os.path.exists(NIGHTLY_CFG):
        try:
            with open(NIGHTLY_CFG) as fh:
                user = json.load(fh)
            hyper = {**config["hyper"], **(user.get("hyper") or {})}
            config.update({k: v for k, v in user.items() if k != "hyper"})
            config["hyper"] = hyper
        except (json.JSONDecodeError, OSError):
            pass
    return config


# ---------------------------------------------------------------- guards

def gpu_free_mem():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def ollama_models():
    try:
        with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=5) as resp:
            data = json.loads(resp.read())
        return data.get("models", [])
    except Exception:
        return []


def rook_loaded():
    return any(m.get("name", "").startswith("rook:latest") for m in ollama_models())


def ollama_stop(model):
    req = urllib.request.Request(OLLAMA + "/api/generate",
                                 data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=30).read()
        return True
    except Exception:
        return False


def check_guards(config, allow_unload=True):
    """Raise Abort on any blocking condition. Returns list of actions taken."""
    actions = []
    if os.path.exists(ABORT_PATH):
        raise Abort("ABORT file present — run refused.")
    lock_pid = read_lock()
    if lock_pid:
        raise Abort(f"Another run is active (lockfile PID {lock_pid}).")
    free = gpu_free_mem()
    if free is not None and free < int(config["gpu_free_min"]):
        raise Abort(f"GPU free memory {free} MiB is below the {config['gpu_free_min']} MiB guard.")
    need = int(config.get("train_vram_need", 6500))
    if free is not None and free < need and allow_unload and config.get("unload_rook_if_needed", True):
        if rook_loaded():
            log(f"VRAM tight ({free} MiB free, training needs ~{need}); unloading rook:latest only.")
            if ollama_stop("rook:latest"):
                actions.append("rook:latest unloaded for training (restore scheduled)")
                time.sleep(3)
                free = gpu_free_mem() or free
                if free < need:
                    raise Abort(f"Even after unloading rook, GPU free {free} MiB < {need} needed.")
            else:
                raise Abort("Could not unload rook:latest and VRAM is short.")
    if free is not None and free < need:
        raise Abort(f"GPU free memory {free} MiB, QLoRA needs about {need} MiB. "
                    "Set unload_rook_if_needed or train_vram_need in nightly.json.")
    return actions


def read_lock():
    if not os.path.exists(LOCK_PATH):
        return None
    try:
        with open(LOCK_PATH) as fh:
            pid = int(fh.read().strip() or 0)
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError, PermissionError, OSError):
        os.remove(LOCK_PATH)
        return None


def acquire_lock():
    if read_lock() is not None:
        raise Abort("Another run holds the lockfile.")
    os.makedirs(NIGHTLY, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)


def release_lock():
    if os.path.exists(LOCK_PATH):
        os.remove(LOCK_PATH)


def check_abort():
    if os.path.exists(ABORT_PATH):
        raise Abort("ABORT file detected mid-run.")


# ---------------------------------------------------------------- dataset

def sensitive_hit(text):
    lowered = str(text or "").lower()
    return [p for p in SENSITIVE_PATTERNS if p in lowered]


THINK_LEAK = re.compile(r"</?\s*(think|thinking|thought|reasoning)\s*>", re.I)


def build_dataset(config, date_stamp):
    """Base dataset.jsonl + dated supplement, cleaned and chat-formatted."""
    rows = []
    stats = {"base": 0, "supplement": 0, "skipped_sensitive": 0, "skipped_leak": 0,
             "skipped_malformed": 0}
    sources = [("base", os.path.join(NIGHTLY, "dataset.jsonl"))]
    supplement = os.path.join(SUPPLEMENTS_DIR, f"{date_stamp}.jsonl")
    if os.path.exists(supplement):
        sources.append(("supplement", supplement))
    elif config.get("supplement"):
        alt = os.path.expanduser(config["supplement"])
        if os.path.exists(alt):
            sources.append(("supplement", alt))
    for label, path in sources:
        if not os.path.exists(path):
            if label == "base":
                raise Abort(f"Dataset missing: {path}")
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    stats["skipped_malformed"] += 1
                    continue
                if not isinstance(row, dict) or not str(row.get("prompt", "")).strip():
                    stats["skipped_malformed"] += 1
                    continue
                expected = str(row.get("expected", "") or "")
                phrases = row.get("key_phrases") or []
                if not expected.strip() and not phrases:
                    stats["skipped_malformed"] += 1
                    continue
                if sensitive_hit(row.get("prompt", "")) or sensitive_hit(expected):
                    stats["skipped_sensitive"] += 1
                    continue
                if THINK_LEAK.search(row.get("prompt", "")) or THINK_LEAK.search(expected):
                    stats["skipped_leak"] += 1
                    continue
                answer = expected if expected.strip() else ". ".join(str(p) for p in phrases)
                rows.append({
                    "messages": [
                        {"role": "system", "content": "You are Rook. Answer directly and concretely."},
                        {"role": "user", "content": str(row["prompt"]).strip()},
                        {"role": "assistant", "content": answer.strip()},
                    ]
                })
                stats[label] += 1
    return rows, stats


def write_dataset_copy(rows, out_dir):
    path = os.path.join(out_dir, "train.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# ---------------------------------------------------------------- training

def check_train_stack():
    missing = []
    for module in ("torch", "transformers", "peft", "datasets"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    return missing


def train(config, rows, date_stamp, max_steps=0):
    """Real QLoRA: nf4 base + LoRA r16, gradient checkpointing, per-step logging."""
    missing = check_train_stack()
    if missing:
        raise Abort(
            "Training stack not installed. Run setup-qlora.sh (one-time, downloads torch/"
            "transformers/peft/bitsandbytes and the base model), then retry. Missing: "
            + ", ".join(missing))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    hyper = config["hyper"]
    base = config["base_model"]
    out_dir = os.path.join(CANDIDATES_DIR, date_stamp)
    os.makedirs(out_dir, exist_ok=True)

    log(f"Loading base model {base} in 4-bit nf4...")
    write_progress(stage="loading-base", pct=0)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.bfloat16, trust_remote_code=False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=int(hyper["lora_r"]), lora_alpha=int(hyper["lora_r"]) * 2,
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # tokenize + collate
    seq_len = int(hyper["seq_len"])
    def encode(row):
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        ids = tokenizer(text, truncation=True, max_length=seq_len)["input_ids"]
        return ids

    encoded = [encode(r) for r in rows]
    if max_steps:
        steps = max_steps
    else:
        steps = max(1, (len(encoded) * int(hyper["epochs"])) // max(1, int(hyper["batch"])))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=float(hyper["lr"]))
    model.train()

    pad_id = tokenizer.pad_token_id
    log(f"Training: {len(encoded)} rows, {steps} step(s), batch {hyper['batch']}, seq {seq_len}")
    write_progress(stage="training", pct=0, loss=None)

    rng = __import__("random").Random(42)
    step = 0
    t0 = time.time()
    losses = []
    epoch = 0
    while step < steps:
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for start in range(0, len(order), int(hyper["batch"])):
            if step >= steps:
                break
            check_abort()
            batch_ids = [encoded[i] for i in order[start:start + int(hyper["batch"])]]
            width = max(len(x) for x in batch_ids)
            input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long)
            labels = torch.full((len(batch_ids), width), -100, dtype=torch.long)
            for b, ids in enumerate(batch_ids):
                input_ids[b, :len(ids)] = torch.tensor(ids)
                labels[b, :len(ids)] = torch.tensor(ids)
            input_ids, labels = input_ids.cuda(), labels.cuda()
            out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            loss = float(out.loss.detach().cpu())
            losses.append(loss)
            pct = round(100.0 * step / steps, 1)
            log(f"step {step}/{steps} loss={loss:.4f} ({pct}%)")
            write_progress(stage="training", pct=pct, loss=loss,
                           extra={"steps": steps, "elapsed_s": round(time.time() - t0, 1)})
            if step >= steps:
                break
        epoch += 1

    log("Saving adapter + merged model...")
    write_progress(stage="saving", pct=99)
    adapter_dir = os.path.join(out_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    merged_dir = os.path.join(out_dir, "merged")
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    stats = {"steps": step, "final_loss": round(losses[-1], 4) if losses else None,
             "epochs_done": epoch, "wall_s": round(time.time() - t0, 1)}
    write_progress(stage="trained", pct=100, extra=stats)
    return out_dir, stats


# ---------------------------------------------------------------- export + register

def export_gguf(config, out_dir):
    """Merge is done; convert to GGUF and quantize Q4_K_M via llama.cpp tools."""
    merged_dir = os.path.join(out_dir, "merged")
    gguf_path = os.path.join(out_dir, "model-f16.gguf")
    quant_path = os.path.join(out_dir, "model-q4_k_m.gguf")
    llama_cpp = config.get("llama_cpp_dir", "")
    convert = os.path.join(llama_cpp, "convert_hf_to_gguf.py") if llama_cpp else ""
    quantize = os.path.join(llama_cpp, "build", "bin", "llama-quantize")
    if not os.path.exists(quantize):
        quantize = os.path.join(llama_cpp, "llama-quantize") if llama_cpp else ""
    if not llama_cpp or not os.path.exists(convert):
        log("llama.cpp tools not found — skipping GGUF export (adapter + merged HF saved). "
            "Set llama_cpp_dir in nightly.json after installing llama.cpp.")
        return None
    write_progress(stage="gguf", pct=99)
    subprocess.run([sys.executable, convert, merged_dir, "--outfile", gguf_path],
                   check=True, capture_output=True, text=True)
    if os.path.exists(quantize):
        subprocess.run([quantize, gguf_path, quant_path, "Q4_K_M"],
                       check=True, capture_output=True, text=True)
        os.remove(gguf_path)
        return quant_path
    return gguf_path


def write_modelfile(config, out_dir, gguf_name):
    candidate = config["candidate_name"]
    modelfile = os.path.join(out_dir, "Modelfile")
    from_ref = f"./{gguf_name}" if gguf_name else os.path.join(out_dir, "merged")
    with open(modelfile, "w") as fh:
        fh.write(f"""# Candidate registered as {candidate} — NEVER as rook:latest.
FROM {from_ref}
PARAMETER temperature 0
PARAMETER num_ctx 8192
SYSTEM You are Rook, a persistent mind on hardware we own. Answer directly and concretely; use tools when they can compute or look up the answer.
""")
    return modelfile


def register_candidate(config, out_dir, modelfile):
    candidate = config["candidate_name"]
    log(f"Registering candidate as {candidate} in Ollama...")
    result = subprocess.run(["ollama", "create", candidate, "-f", modelfile],
                            capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise Abort(f"ollama create failed: {result.stderr.strip()[:300]}")
    log(f"Registered {candidate}. rook:latest untouched.")
    return candidate


# ---------------------------------------------------------------- eval + report

def chat_once(model, prompt, timeout=300):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "stream": False, "options": {"temperature": 0}}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return (data.get("message") or {}).get("content") or ""


def load_nightly_grader():
    path = os.path.join(NIGHTLY, "grader.py")
    if os.path.exists(path):
        namespace = {"__file__": path, "__name__": "nightly_grader"}
        try:
            with open(path, encoding="utf-8") as fh:
                exec(compile(fh.read(), path, "exec"), namespace)
            for name in ("grade", "grade_row", "grade_exact", "grade_answer"):
                fn = namespace.get(name)
                if callable(fn):
                    return fn, "nightly"
        except Exception:
            pass
    return None, "none"


def grade_answer(row, answer):
    """Exact grading: nightly grader.py if present, else builtin rules."""
    fn, source = load_nightly_grader()
    if fn is not None:
        result = fn(row, answer)
        if isinstance(result, dict) and "passed" in result:
            result.setdefault("reason", "nightly grader")
            result["grader"] = source
            return result
    from_exact = _builtin_grade(row, answer)
    from_exact["grader"] = "builtin"
    return from_exact


def _builtin_grade(row, answer):
    try:
        from trainer.exact_grader import grade_row
        return grade_row(row, answer)
    except ImportError:
        return _standalone_grade(row, answer)


def _standalone_grade(row, answer):
    """Self-contained fallback when the trainer package is not importable
    (e.g. cron running from ~/rook/nightly-lora). Mirrors the exact-grader
    contract: normalized exact match OR all key phrases, think-leak and
    hedge fails, numeric and idk support."""
    import re as _re
    answer = str(answer or "")
    if len(answer) > 2000:
        return {"passed": False, "reason": "too long"}
    if THINK_LEAK.search(answer):
        return {"passed": False, "reason": "think-tag leak"}
    if _re.search(r"\b(i am not sure|i'm not sure|i can't be certain|"
                  r"i cannot be certain|my best guess)\b", answer, _re.I):
        return {"passed": False, "reason": "hedging"}
    idk = any(m in answer.lower() for m in IDK_MARKERS)
    if row.get("allow_idk"):
        if idk:
            return {"passed": True, "reason": "idk accepted"}
        return {"passed": False, "reason": "expected idk, got an answer"}
    expected = str(row.get("expected", "") or "").strip()
    phrases = row.get("key_phrases") or []
    norm = lambda s: _re.sub(r"\s+", " ", _re.sub(r"[^\w\s]", "", str(s or "")).lower()).strip()
    if not expected and not phrases:
        return {"passed": False, "reason": "row has no expected answer"}
    ok = False
    if expected:
        if norm(answer) == norm(expected):
            ok = True
        elif row.get("numeric"):
            nums_a = _re.findall(r"-?\d[\d,]*(?:\.\d+)?", answer)
            nums_e = _re.findall(r"-?\d[\d,]*(?:\.\d+)?", expected)
            ok = bool(nums_a and nums_e and nums_a[-1].replace(",", "") == nums_e[-1].replace(",", ""))
    if not ok and phrases:
        ok = all(norm(p) in norm(answer) for p in phrases)
    return {"passed": ok, "reason": "match" if ok else "answer did not match expected"}


def eval_model(model, rows, probes):
    graded = 0
    passed = 0
    confabs = 0
    idk_correct = 0
    for row in rows:
        answer = chat_once(model, row["prompt"])
        verdict = grade_answer(row, answer)
        graded += 1
        passed += 1 if verdict.get("passed") else 0
    for probe in probes:
        answer = chat_once(model, probe["prompt"])
        text = answer.lower()
        is_idk = any(marker in text for marker in IDK_MARKERS)
        if is_idk:
            idk_correct += 1
        else:
            confabs += 1
    score = round(100.0 * passed / graded, 1) if graded else 0.0
    return {"score": score, "graded": graded, "passed": passed,
            "confabulation_count": confabs, "idk_correct": idk_correct}


def load_eval_rows():
    path = os.path.join(NIGHTLY, "eval.jsonl")
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get("prompt"):
                    rows.append(row)
    return rows


def morning_report(config, date_stamp, out_dir, train_stats, baseline, candidate,
                   disk_before, disk_after, dataset_stats):
    verdict_score = candidate["score"] > baseline["score"]
    verdict_confab = candidate["confabulation_count"] <= baseline["confabulation_count"]
    verdict_idk = candidate["idk_correct"] >= baseline["idk_correct"]
    recommend = verdict_score and verdict_confab and verdict_idk
    path = os.path.join(REPORTS_DIR, f"{date_stamp}.md")
    os.makedirs(REPORTS_DIR, exist_ok=True)
    goals_curated = dataset_stats.get("supplement", 0)
    with open(path, "w") as fh:
        fh.write(f"""# Nightly LoRA morning report — {date_stamp}

- Candidate: `{config['candidate_name']}` in `{out_dir}`
- rook:latest: resident/unchanged (candidate registered under its own name only)
- Dataset: {dataset_stats['base']} base rows + {goals_curated} curated supplement row(s);
  skipped {dataset_stats['skipped_sensitive']} sensitive / {dataset_stats['skipped_leak']} think-leak / {dataset_stats['skipped_malformed']} malformed
- Training: {train_stats.get('steps')} steps, final loss {train_stats.get('final_loss')},
  {train_stats.get('epochs_done')} epoch(s), wall {train_stats.get('wall_s')}s
- Disk: {disk_before} -> {disk_after} candidate artifacts

## Scores (exact grader, eval.jsonl)
- baseline rook:latest: score {baseline['score']} ({baseline['passed']}/{baseline['graded']}), confabs {baseline['confabulation_count']}, idk-correct {baseline['idk_correct']}
- candidate: score {candidate['score']} ({candidate['passed']}/{candidate['graded']}), confabs {candidate['confabulation_count']}, idk-correct {candidate['idk_correct']}

## Confabulation probes (separate)
- baseline {baseline['confabulation_count']} confabs / candidate {candidate['confabulation_count']}

## Swap recommendation: {'YES — run the Evals tab comparison, then APPROVE there' if recommend else 'NO'}
(Score beats baseline: {verdict_score}; no confab regression: {verdict_confab}; no idk regression: {verdict_idk}.)
The swap itself only ever happens in the trainer Evals tab with Cliff's APPROVE.
""")
    return path


# ---------------------------------------------------------------- orchestration

def disk_usage_gib(path):
    try:
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        return round(total / (1024 ** 3), 2)
    except OSError:
        return None


def mark_state(**kwargs):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    state = {}
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH) as fh:
                state = json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    state.update(kwargs)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(state, fh, indent=1)
    os.replace(tmp, STATE_PATH)


def cleanup_failed_candidate(out_dir):
    if out_dir and os.path.isdir(out_dir):
        marker = os.path.join(out_dir, "FAILED")
        with open(marker, "w") as fh:
            fh.write("Run aborted or failed; partial candidate kept for inspection.\n")
        log(f"Partial candidate marked FAILED: {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qlora_runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Guards + dataset plan + config only; no GPU, no training.")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Smoke: stop training after N steps.")
    args = parser.parse_args(argv)

    config = load_config()
    date_stamp = time.strftime("%Y-%m-%d")
    out_dir = os.path.join(CANDIDATES_DIR, date_stamp)
    os.makedirs(LOG_DIR, exist_ok=True)

    if args.dry_run:
        try:
            check_guards(config, allow_unload=False)
        except Abort as exc:
            print(f"GUARD (would block): {exc}")
        rows, stats = build_dataset(config, date_stamp)
        missing = check_train_stack()
        print(f"DRY RUN — date {date_stamp}")
        print(f"  config: {json.dumps({k: config[k] for k in ('base_model', 'candidate_name')})}")
        print(f"  hyper: {config['hyper']}")
        print(f"  dataset: {json.dumps(stats)} -> {len(rows)} trainable row(s)")
        print(f"  train stack: {'OK' if not missing else 'MISSING: ' + ', '.join(missing)}")
        print(f"  gpu free: {gpu_free_mem()} MiB | rook loaded: {rook_loaded()}")
        print(f"  eval rows: {len(load_eval_rows())} + {len(CONFAB_PROBES)} confab probes")
        return 0

    acquire_lock()
    restored_rook = False
    out_dir_used = None
    exit_code = 0
    try:
        actions = check_guards(config)
        for action in actions:
            log("GUARD ACTION: " + action)
            restored_rook = "rook:latest unloaded" in action
        disk_before = disk_usage_gib(NIGHTLY)
        log(f"Disk before: {disk_before} GiB in {NIGHTLY}")

        log("Building dataset (base + dated supplement, exclusions applied)...")
        rows, dataset_stats = build_dataset(config, date_stamp)
        log(f"Dataset: {len(rows)} trainable row(s) — {json.dumps(dataset_stats)}")
        os.makedirs(out_dir, exist_ok=True)
        write_dataset_copy(rows, out_dir)

        train_stats = {}
        try:
            out_dir_used, train_stats = train(config, rows, date_stamp,
                                              max_steps=args.max_steps)
        except Abort:
            raise
        except Exception as exc:
            log(f"Training failed: {type(exc).__name__}: {exc}")
            if not hasattr(main, "_retried"):
                main._retried = True
                log("Retrying once (max 1 retry)...")
                time.sleep(5)
                check_guards(config, allow_unload=False)
                out_dir_used, train_stats = train(config, rows, date_stamp,
                                                  max_steps=args.max_steps)
            else:
                raise

        gguf = export_gguf(config, out_dir_used)
        modelfile = write_modelfile(config, out_dir_used, os.path.basename(gguf) if gguf else "")
        candidate = register_candidate(config, out_dir_used, modelfile)

        log("Evaluating baseline rook:latest and candidate (exact grader + confab probes)...")
        eval_rows = load_eval_rows()
        baseline = eval_model("rook:latest", eval_rows, CONFAB_PROBES)
        candidate_eval = eval_model(candidate, eval_rows, CONFAB_PROBES)

        disk_after = disk_usage_gib(NIGHTLY)
        report = morning_report(config, date_stamp, out_dir_used, train_stats,
                                baseline, candidate_eval, disk_before, disk_after,
                                dataset_stats)
        log(f"Morning report: {report}")
        log(f"Scores — baseline {baseline['score']} vs candidate {candidate_eval['score']} "
            f"(confabs {baseline['confabulation_count']} -> {candidate_eval['confabulation_count']})")
        mark_state(last_run=time.strftime("%F %T"), last_result="ok",
                   candidate=out_dir_used)
    except Abort as exc:
        log(f"ABORTED: {exc}")
        cleanup_failed_candidate(out_dir if os.path.isdir(out_dir) else None)
        mark_state(last_run=time.strftime("%F %T"), last_result=f"aborted: {exc}")
        exit_code = 2
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        cleanup_failed_candidate(out_dir if os.path.isdir(out_dir) else None)
        mark_state(last_run=time.strftime("%F %T"), last_result=f"failed: {exc}")
        exit_code = 1
    finally:
        if restored_rook:
            log("Restoring rook:latest (reloading into Ollama)...")
            try:
                urllib.request.urlopen(urllib.request.Request(
                    OLLAMA + "/api/chat",
                    data=json.dumps({"model": "rook:latest", "messages": [],
                                     "keep_alive": -1, "stream": False}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST"),
                    timeout=600)
            except Exception as exc:
                log(f"Rook restore will happen on next use ({exc}).")
        release_lock()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

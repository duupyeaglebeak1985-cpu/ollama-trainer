#!/usr/bin/env python3
"""Hearth memory — persistent local memory on the Hearth. No cloud, no API keys.

Mem0 OSS + Ollama (rook extracts facts, nomic-embed-text embeds them) + Qdrant
in embedded local mode. Setup needs the internet exactly once (pip install +
ollama pull); everything after that runs fully on this machine.

Usage:
  python3 hearth_memory.py setup-check
  python3 hearth_memory.py add "Cliff prefers plain, direct answers."
  python3 hearth_memory.py search "money rule"
  python3 hearth_memory.py ingest ~/rook/MEMORY.md --dry-run
  python3 hearth_memory.py ingest ~/rook/MEMORY.md
  python3 hearth_memory.py context "what is the money rule" --chars 2000
  python3 hearth_memory.py stats

Data lives in ~/.config/hearth-memory/ (override with HEARTH_DATA_DIR).
Do not copy that directory to any cloud or public repo.
"""

import argparse
import json
import os
import re
import sys

# Kill mem0's PostHog telemetry before the library is imported - nothing leaves the machine.
os.environ.setdefault("MEM0_TELEMETRY", "False")

DATA_DIR = os.environ.get("HEARTH_DATA_DIR", os.path.expanduser("~/.config/hearth-memory"))
VENV = os.path.join(DATA_DIR, "venv")
QDRANT_PATH = os.path.join(DATA_DIR, "qdrant")
HISTORY_PATH = os.path.join(DATA_DIR, "history.sqlite3")
OLLAMA_URL = os.environ.get("HEARTH_OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("HEARTH_LLM", "rook:latest")
EMBED_MODEL = os.environ.get("HEARTH_EMBED", "nomic-embed-text")
COLLECTION = os.environ.get("HEARTH_COLLECTION", "hearth")
EMBED_DIMS = 768
DEFAULT_USER = os.environ.get("HEARTH_USER", "cliff")
CHUNK_CHARS = 800

if __name__ == "__main__" and os.path.exists(os.path.join(VENV, "bin", "python")) \
        and not sys.prefix.startswith(VENV):
    os.execv(
        os.path.join(VENV, "bin", "python"),
        [os.path.join(VENV, "bin", "python"), os.path.abspath(__file__)] + sys.argv[1:],
    )


def get_memory():
    try:
        from mem0 import Memory
    except ImportError:
        sys.exit(
            "mem0ai is not installed. Run: bash setup-mem0.sh\n"
            "(one-time internet use: pip install + ollama pull; after that fully local)"
        )
    config = {
        "llm": {
            "provider": "ollama",
            "config": {
                "model": LLM_MODEL,
                "ollama_base_url": OLLAMA_URL,
                "temperature": 0,
            },
        },
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": EMBED_MODEL,
                "ollama_base_url": OLLAMA_URL,
                "embedding_dims": EMBED_DIMS,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": COLLECTION,
                "path": QDRANT_PATH,
                "embedding_model_dims": EMBED_DIMS,
            },
        },
        "history_db_path": HISTORY_PATH,
    }
    try:
        return Memory.from_config(config)
    except AttributeError:
        return Memory(config)


def _search(memory, query, user, limit):
    try:
        results = memory.search(query, filters={"user_id": user}, top_k=limit)
    except (TypeError, ValueError):
        results = memory.search(query, user_id=user, limit=limit)
    if isinstance(results, dict):
        results = results.get("results", [])
    return results


def _get_all(memory, user, limit=10000):
    try:
        items = memory.get_all(filters={"user_id": user}, top_k=limit)
    except (TypeError, ValueError):
        items = memory.get_all(user_id=user, limit=limit)
    if isinstance(items, dict):
        items = items.get("results", [])
    return items


def _split_long(text, chunk_chars):
    text = text.strip()
    if len(text) <= chunk_chars:
        return [text] if text else []
    pieces = []
    current = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if current and len(current) + len(para) + 2 > chunk_chars:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def chunk_markdown(text, chunk_chars=CHUNK_CHARS):
    chunks = []
    section = ""
    buf = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            prefix = f"{section}\n" if section else ""
            for piece in _split_long(body, chunk_chars):
                chunks.append(prefix + piece)
        buf.clear()

    for line in text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.*)", line)
        if heading:
            flush()
            section = heading.group(1).strip()
        else:
            buf.append(line)
    flush()
    return chunks


def cmd_setup_check(_args):
    print("Ollama URL:", OLLAMA_URL)
    print("LLM:", LLM_MODEL, "| embedder:", EMBED_MODEL, f"({EMBED_DIMS} dims)")
    memory = get_memory()
    memory.add("The hearth memory is alive.", user_id="_system", infer=False)
    hits = _search(memory, "hearth memory", "_system", 1)
    if not hits:
        sys.exit("Setup problem: stored a test memory but could not retrieve it.")
    print("OK: stored and retrieved a test memory.")
    print("Data dir:", DATA_DIR)


def cmd_add(args):
    memory = get_memory()
    result = memory.add(args.text, user_id=args.user, metadata={"source": "cli"}, infer=not args.raw)
    if isinstance(result, dict) and result.get("results"):
        for item in result["results"]:
            print(f"stored: {item.get('memory', item)}")
    else:
        print("stored.")


def cmd_search(args):
    memory = get_memory()
    results = _search(memory, args.query, args.user, args.limit)
    if not results:
        print("No memories found.")
        return
    for hit in results:
        text = hit.get("memory", "")
        score = hit.get("score")
        suffix = f"  (score {score:.3f})" if isinstance(score, (int, float)) else ""
        print(f"- {text}{suffix}")


def cmd_ingest(args):
    with open(args.path, encoding="utf-8") as fh:
        text = fh.read()
    chunks = chunk_markdown(text)
    if args.dry_run:
        print(f"{len(chunks)} chunk(s) would be added:")
        for chunk in chunks[:10]:
            print("  - " + chunk[:100].replace("\n", " "))
        if len(chunks) > 10:
            print(f"  ... and {len(chunks) - 10} more")
        return
    memory = get_memory()
    print(f"Adding {len(chunks)} chunk(s) for user '{args.user}'...")
    if args.infer:
        print("(infer mode: the LLM extracts facts from each chunk - avoid running "
              "while a harvest or training is using the GPU)")
    added = 0
    for index, chunk in enumerate(chunks, 1):
        memory.add(
            chunk,
            user_id=args.user,
            metadata={"source": os.path.basename(args.path), "chunk": index},
            infer=args.infer,
        )
        added += 1
        print(f"[{index}/{len(chunks)}] added", flush=True)
    print(f"Done: {added} chunk(s) stored in {QDRANT_PATH}")


def cmd_context(args):
    memory = get_memory()
    results = _search(memory, args.query, args.user, args.limit)
    block = "\n".join(f"- {hit.get('memory', '')}" for hit in results)
    print(block[: args.chars])


def cmd_stats(args):
    memory = get_memory()
    items = _get_all(memory, args.user)
    print(f"{len(items)} memor(y/ies) for user '{args.user}'")
    print("Store:", QDRANT_PATH)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="hearth_memory.py",
        description="Persistent local memory for the Hearth (Mem0 + Ollama + embedded Qdrant).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_user_flag(p, help_text="Memory owner id (default: %s)" % DEFAULT_USER):
        p.add_argument("--user", default=DEFAULT_USER, help=help_text)

    p = sub.add_parser("setup-check", help="Verify the stack end-to-end with a test memory.")
    p.set_defaults(func=cmd_setup_check)

    p = sub.add_parser("add", help="Remember a piece of text.")
    p.add_argument("text", help="Text to remember (a sentence or two works best).")
    p.add_argument("--raw", action="store_true", help="Store the text as-is without LLM fact extraction.")
    add_user_flag(p)
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("search", help="Search memories.")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    add_user_flag(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ingest", help="Chunk a markdown/text file into memories.")
    p.add_argument("path")
    p.add_argument("--infer", action="store_true",
                   help="Extract facts with the LLM (slow; default stores raw chunks).")
    p.add_argument("--dry-run", action="store_true", help="Show what would be stored without storing.")
    add_user_flag(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("context", help="Print a retrieved-context block (for piping to a model).")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--chars", type=int, default=2000)
    add_user_flag(p)
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("stats", help="Count stored memories.")
    add_user_flag(p)
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

import base64
import os
import subprocess

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
TEXT_EXTS = {
    ".txt", ".md", ".csv", ".json", ".py", ".log", ".ini", ".conf", ".cfg",
    ".yml", ".yaml", ".xml", ".html", ".htm", ".sh", ".rst", ".tex", ".tsv",
}
MAX_TEXT_CHARS = 200_000


def load_artifact(path):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ValueError("File not found.")
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    size = os.path.getsize(path)
    if ext in IMAGE_EXTS:
        with open(path, "rb") as fh:
            encoded = base64.b64encode(fh.read()).decode("ascii")
        return {
            "name": name,
            "kind": "image",
            "path": path,
            "size": size,
            "images": [encoded],
            "text": f"[image file: {name}]",
        }
    if ext == ".pdf":
        text = _pdf_text(path)
        if text is None:
            raise ValueError(
                "PDF text extraction needs poppler-utils. Install it with: sudo apt install poppler-utils"
            )
        return {"name": name, "kind": "document", "path": path, "size": size,
                "images": None, "text": text[:MAX_TEXT_CHARS]}
    if ext in TEXT_EXTS or size < 2_000_000:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read(MAX_TEXT_CHARS)
        if not text.strip():
            raise ValueError("The file appears to be empty or binary.")
        return {"name": name, "kind": "document", "path": path, "size": size,
                "images": None, "text": text}
    raise ValueError(f"Unsupported file type '{ext or name}'.")


def _pdf_text(path):
    try:
        result = subprocess.run(
            ["pdftotext", path, "-"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout
    return None

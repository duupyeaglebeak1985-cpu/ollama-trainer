import json
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, host="http://localhost:11434", timeout=180):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def list_models(self):
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise OllamaError(f"Ollama returned HTTP {exc.code}.") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.host}. Is 'ollama serve' running? ({exc.reason})"
            ) from exc
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    def chat(self, model, messages, tools=None):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }
        if tools:
            payload["tools"] = tools
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.host}. Is 'ollama serve' running? ({exc.reason})"
            ) from exc
        except TimeoutError as exc:
            raise OllamaError("Request to Ollama timed out.") from exc

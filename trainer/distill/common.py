"""Small standard-library helpers shared by the two distillation entry points."""

import json
import os
from pathlib import Path
import tempfile
from urllib import error, request
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]


def settings() -> tuple[str, str, str]:
    """Read .env without overriding process environment variables."""
    values = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"\'')
    url = os.environ.get("DISTILL_API_URL", values.get("DISTILL_API_URL", "")).rstrip("/")
    key = os.environ.get("DISTILL_API_KEY", values.get("DISTILL_API_KEY", ""))
    model = os.environ.get("DISTILL_MODEL", values.get("DISTILL_MODEL", ""))
    if not url or not model:
        raise ValueError("set DISTILL_API_URL and DISTILL_MODEL in .env or the environment")
    if urlparse(url).scheme not in {"http", "https"}:
        raise ValueError("DISTILL_API_URL must use http or https")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    return url, key, model


def chat_json(system_prompt: str, user_prompt: str) -> dict:
    """Request one JSON object from an OpenAI-compatible chat endpoint."""
    url, key, model = settings()
    payload = json.dumps({"model": model, "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ], "temperature": 0}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with request.urlopen(request.Request(url, payload, headers), timeout=90) as response:
            result = json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"distillation API returned HTTP {exc.code}") from exc
    except (error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"distillation API request failed: {exc}") from exc
    try:
        content = result["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(content)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("distillation API did not return a JSON object in choices[0].message.content") from exc
    if not isinstance(parsed, dict):
        raise ValueError("distillation API response must be a JSON object")
    return parsed


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def nonempty(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()

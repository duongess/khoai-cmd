"""Report application exceptions to Emend when ingest credentials are configured."""

import json
import os
from pathlib import Path
import sys
import threading
import traceback
from urllib import request


REPO_ROOT = Path(__file__).resolve().parent.parent


def _setting(name: str) -> str:
    if name in os.environ:
        return os.environ[name].strip()
    try:
        for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == name:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                return value
    except OSError:
        pass
    return ""


def _credentials() -> tuple[str, str] | None:
    url = _setting("EMEND_INGEST_URL")
    key = _setting("EMEND_INGEST_KEY")
    return (url, key) if url and key and key != "<ingest key>" else None


def _filename(filename: str) -> str:
    try:
        return str(Path(filename).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return filename


def _payload(exc: BaseException) -> dict:
    frames = traceback.extract_tb(exc.__traceback__)
    return {
        "exception": {"type": type(exc).__name__, "value": str(exc)[:1000]},
        "stacktrace": [
            {
                "filename": _filename(frame.filename),
                "lineno": frame.lineno,
                "function": frame.name,
                "in_app": Path(frame.filename).resolve().is_relative_to(REPO_ROOT),
            }
            for frame in frames
        ],
        "environment": _setting("APP_ENV") or None,
        "release": _setting("APP_RELEASE")[:255] or None,
        "raw": "".join(traceback.format_exception(exc))[-8000:],
    }


def _send(payload: dict) -> None:
    credentials = _credentials()
    if credentials is None:
        return
    url, key = credentials
    try:
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=body,
            method="POST",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with request.urlopen(req, timeout=5) as response:
            response.read()
    except Exception:
        # Reporting must never replace the original exception.
        pass


def report_exception(exc: BaseException, *, background: bool = False) -> None:
    """Send an exception; use background mode only for long-running processes."""
    if _credentials() is None:
        return
    try:
        payload = _payload(exc)
        if background:
            threading.Thread(target=_send, args=(payload,), daemon=True).start()
        else:
            _send(payload)
    except Exception:
        # Traceback formatting and thread creation are best effort too.
        pass


def install_excepthook() -> None:
    """Report uncaught exceptions from the main thread and worker threads."""
    previous = sys.excepthook
    previous_thread = threading.excepthook

    def hook(exc_type, exc, tb):
        if not issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            report_exception(exc)
        previous(exc_type, exc, tb)

    def thread_hook(args):
        if not issubclass(args.exc_type, (KeyboardInterrupt, SystemExit)):
            report_exception(args.exc_value)
        previous_thread(args)

    sys.excepthook = hook
    threading.excepthook = thread_hook

"""Local JSON graph editor and KGRP compiler. Bind only to loopback."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse
from trainer.emend_reporter import install_excepthook
from .graph_tool import compile_graph, inspect_graph

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JSON = ROOT / "data" / "graph.json"
DEFAULT_BIN = ROOT / "data" / "graph.kgraph"
HTML = Path(__file__).with_name("index.html")


class GraphEditorHandler(BaseHTTPRequestHandler):
    def send_payload(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            data = HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/graph":
            graph = json.loads(DEFAULT_JSON.read_text(encoding="utf-8")) if DEFAULT_JSON.exists() else {"nodes": [], "edges": []}
            self.send_payload(graph)
        else:
            self.send_payload({"error": "not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/graph":
            self.send_payload({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 8 * 1024 * 1024:
                raise ValueError("invalid request size")
            graph = json.loads(self.rfile.read(length))
            if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges", []), list):
                raise ValueError("expected nodes and edges arrays")
            DEFAULT_JSON.parent.mkdir(parents=True, exist_ok=True)
            DEFAULT_JSON.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
            compile_graph(DEFAULT_JSON, DEFAULT_BIN)
            inspect_graph(DEFAULT_BIN)
            self.send_payload({"ok": True, "graph": str(DEFAULT_BIN)})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.send_payload({"error": str(exc)}, 400)


def main():
    install_excepthook()
    server = ThreadingHTTPServer(("127.0.0.1", 8080), GraphEditorHandler)
    print("Graph editor: http://127.0.0.1:8080")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()

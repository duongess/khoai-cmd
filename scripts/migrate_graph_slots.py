#!/usr/bin/env python3
"""Add command templates and slot lists to an existing curated graph JSON file."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainer.data.graph_editor.graph_tool import SLOT_RE, validate_json_graph  # noqa: E402

ANGLE_SLOT_RE = re.compile(r"<([a-z][a-z0-9-]*)>")

# Only replace known literal examples when their original command still matches.
TEMPLATE_OVERRIDES = {
    "file-find": ('find . -type f -name "*.conf"', 'find {path} -type f -name "{pattern}"'),
    "file-rg": ('rg -n "load_config" src/', 'rg -n "{pattern}" {path}'),
    "file-grep": ('grep -nEi "error|failed" app.log', 'grep -nEi "{pattern}" {file}'),
    "git-commit": ('git commit -m "Fix config loading"', 'git commit -m "{msg}"'),
    "git-push": ('git push -u origin feature/login', 'git push -u origin {branch}'),
    "git-switch": ('git switch -c feature/login', 'git switch -c {branch}'),
    "git-blame": ('git blame -L 20,40 -- src/config.py', 'git blame -L 20,40 -- {file}'),
    "docker-run": ('docker run --rm -p 8080:80 nginx:alpine', 'docker run --rm -p {port}:80 {image}'),
    "docker-logs": ('docker logs --tail 100 -f web', 'docker logs --tail 100 -f {container}'),
    "docker-exec": ('docker exec -it web sh', 'docker exec -it {container} sh'),
    "kubectl-describe": ('kubectl describe pod web-abc -n demo', 'kubectl describe pod {pod} -n {namespace}'),
    "kubectl-exec": ('kubectl exec -it web-abc -n demo -- sh', 'kubectl exec -it {pod} -n {namespace} -- sh'),
    "network-curl-headers": ('curl -i http://localhost:8080/health', 'curl -i http://{host}:{port}/health'),
    "network-wget": ('wget -O home.html https://example.com/', 'wget -O {file} {url}'),
    "network-ssh": ('ssh -p 2222 dev@192.0.2.10', 'ssh -p {port} {user}@{host}'),
    "network-ping": ('ping -c 4 1.1.1.1', 'ping -c 4 {host}'),
    "network-dig": ('dig example.com A +short', 'dig {host} A +short'),
    "system-kill": ('kill -TERM 1234', 'kill -TERM {pid}'),
    "pkg-apt-install": ('sudo apt install curl', 'sudo apt install {pkg}'),
    "python-pip-install": ('python3 -m pip install -r requirements.txt', 'python3 -m pip install -r {file}'),
}


def default_template(node: dict) -> str:
    command = node["command"]
    override = TEMPLATE_OVERRIDES.get(node["id"])
    if override is not None and command == override[0]:
        return override[1]
    return ANGLE_SLOT_RE.sub(lambda match: "{" + match[1].replace("-", "_") + "}", command)


def migrate_graph(graph: dict) -> dict:
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        raise ValueError("graph must contain a nodes array")
    for node in graph["nodes"]:
        if not isinstance(node, dict) or not isinstance(node.get("command"), str):
            raise ValueError("each curated node needs a command")
        if "template" not in node:
            node["template"] = default_template(node)
        if "slots" not in node:
            node["slots"] = list(dict.fromkeys(SLOT_RE.findall(node["template"])))
    validate_json_graph(graph)
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/graph.json")
    parser.add_argument("--output", type=Path, help="defaults to the input path")
    args = parser.parse_args()
    output = args.output or args.input
    graph = migrate_graph(json.loads(args.input.read_text(encoding="utf-8")))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(graph, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    dynamic = sum(bool(node["slots"]) for node in graph["nodes"])
    print(f"migrated {len(graph['nodes'])} nodes ({dynamic} with slots) to {output}")


if __name__ == "__main__":
    main()

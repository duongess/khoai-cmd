#!/usr/bin/env python3
"""Expand the curated command graph from local tldr common and Linux pages."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainer.data.graph_editor.graph_tool import SLOT_RE, validate_json_graph  # noqa: E402
DOMAINS = {
    "file": "ls find cp mv rm du df tar zip unzip grep rg sed awk cat head tail sort uniq wc".split(),
    "git": "git gh".split(),
    "containers": "docker docker-compose kubectl helm podman".split(),
    "databases": "psql mysql sqlite3 redis-cli mongosh".split(),
    "runtimes": "pip pip3 poetry uv pytest npm pnpm yarn cargo go mvn gradle cmake make dotnet php ruby".split(),
    "network": "lsof ss netstat fuser curl wget ping dig ssh scp rsync ufw iptables openssl gpg".split(),
    "system": "apt apt-get dnf pacman systemctl journalctl ps top kill free lsblk chmod chown crontab cron".split(),
    "productivity": "jq yq tmux xargs watch fzf fd terraform ansible aws gcloud az".split(),
}
WEIGHTS = {"file": 13, "git": 22, "containers": 17, "databases": 3,
           "runtimes": 17, "network": 10, "system": 10, "productivity": 8}
REQUIRED = {
    "git": ["git diff", "git restore --staged", "git rebase", "git reset", "git stash",
            "git cherry-pick", "gh pr"],
    "containers": ["docker ps", "docker logs", "docker exec", "docker image prune",
                   "docker container prune", "docker system df", "kubectl", "helm"],
}
PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")
SLUG = re.compile(r"[^a-z0-9]+")
VERBS = {"show": "xem", "list": "liệt kê", "display": "hiển thị", "print": "in",
         "create": "tạo", "add": "thêm", "remove": "xóa", "delete": "xóa",
         "install": "cài đặt", "update": "cập nhật", "upgrade": "nâng cấp",
         "find": "tìm", "search": "tìm kiếm", "run": "chạy", "start": "khởi động",
         "stop": "dừng", "check": "kiểm tra", "get": "lấy", "set": "đặt",
         "copy": "sao chép", "move": "di chuyển", "download": "tải xuống",
         "upload": "tải lên", "build": "xây dựng", "execute": "thực thi",
         "compare": "so sánh", "view": "xem", "edit": "chỉnh sửa",
         "compress": "nén", "extract": "giải nén", "connect": "kết nối"}


def tool_for(stem: str) -> tuple[str, str] | None:
    for domain, tools in DOMAINS.items():
        for tool in sorted(tools, key=len, reverse=True):
            if stem == tool or stem.startswith(tool + "-"):
                return domain, tool
    return None


def slot_name(value: str) -> str:
    value = value.split("|", 1)[0].strip().lower()
    if "/" in value and any(word in value for word in ("path", "file", "directory")):
        value = "path" if "path" in value or "directory" in value else "file"
    value = SLUG.sub("_", value).strip("_")
    if value and value[0].isdigit():
        value = "value_" + value
    return value


def sample_value(slot: str) -> str:
    for hint, value in (("port", "8080"), ("pid", "1234"), ("branch", "main"),
                        ("commit", "HEAD"), ("container", "my-container"),
                        ("image", "nginx:latest"), ("host", "example.com"),
                        ("url", "https://example.com"), ("file", "example.txt"),
                        ("path", "./example"), ("directory", "./example"),
                        ("package", "curl"), ("pkg", "curl"), ("pattern", "error"),
                        ("message", "Update files"), ("msg", "Update files"),
                        ("name", "example")):
        if hint in slot:
            return value
    return "example"


def convert_example(raw: str) -> tuple[str, str, list[str]] | None:
    if "{{{" in raw or "}}}" in raw or "\n" in raw:
        return None
    names = []

    def replace(match: re.Match) -> str:
        value = match[1].strip()
        if value.startswith("[") and value.endswith("]"):
            choices = value[1:-1].split("|")
            return next((choice for choice in choices if choice.startswith("--")), choices[0])
        name = slot_name(value)
        if not name:
            return ""
        names.append(name)
        return "{" + name + "}"

    template = PLACEHOLDER.sub(replace, raw).strip()
    if "{{" in template or "}}" in template or not template or len(template) > 200:
        return None
    slots = list(dict.fromkeys(names))
    if set(SLOT_RE.findall(template)) != set(slots):
        return None
    command = SLOT_RE.sub(lambda match: sample_value(match[1]), template)
    if not command or command.startswith("tldr "):
        return None
    return command, template, slots


def clean_description(value: str) -> str:
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", value)
    return value.strip().rstrip(".:")[:125]


def page_candidates(pages_root: Path) -> list[dict]:
    candidates = []
    for platform in ("common", "linux"):
        folder = pages_root / platform
        if not folder.is_dir():
            raise FileNotFoundError(f"missing tldr page directory: {folder}")
        for path in sorted(folder.glob("*.md")):
            match = tool_for(path.stem)
            if match is None:
                continue
            domain, tool = match
            description = ""
            index = 0
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("- "):
                    description = clean_description(line[2:])
                elif line.startswith("`") and line.endswith("`") and description:
                    index += 1
                    converted = convert_example(line[1:-1])
                    if converted is None:
                        continue
                    command, template, slots = converted
                    action = VERBS.get(description.split(" ", 1)[0].lower(), "thực hiện")
                    node_id = f"tldr-{platform}-{path.stem}-{index}"
                    node_id = SLUG.sub("-", node_id.lower()).strip("-")
                    candidates.append({"id": node_id, "tool": tool,
                                       "label": f"{description} / {action.capitalize()} bằng {tool}",
                                       "command": command,
                                       "summary": f"Dùng {tool} để {action} theo lệnh mẫu này.",
                                       "tags": [tool, domain], "template": template, "slots": slots,
                                       "domain": domain, "page": (platform, path.stem), "index": index})
    return candidates


def normalize(command: str) -> str:
    return " ".join(command.split())


def domain_of(node: dict) -> str:
    for domain, tools in DOMAINS.items():
        if node["tool"] in tools or domain in node["tags"]:
            return domain
    return "other"


def add_edges(graph: dict, added: list[dict]) -> Counter:
    edges = graph["edges"]
    nodes = graph["nodes"]
    by_id = {node["id"]: node for node in nodes}
    existing = {(edge["source"], edge["target"]) for edge in edges}
    counts = Counter()

    def connect(source: str, target: str, kind: str, weight: float) -> None:
        if source == target or (source, target) in existing:
            return
        if by_id[source]["tool"] != by_id[target]["tool"]:
            return
        edges.append({"source": source, "target": target, "edge_type": kind, "weight": weight})
        existing.add((source, target))
        counts[kind] += 1

    pages = defaultdict(list)
    for node in added:
        pages[node["page"]].append(node["id"])
    for page_ids in pages.values():
        for first, second in zip(page_ids, page_ids[1:]):
            connect(first, second, "alternative", 0.65)

    workflows = [
        ("git", "git add", "git commit", "next_step"),
        ("git", "git commit", "git push", "next_step"),
        ("git", "git fetch", "git rebase", "next_step"),
        ("gh", "gh pr create", "gh pr view", "next_step"),
        ("gh", "gh pr create", "gh pr merge", "next_step"),
        ("docker", "docker build", "docker run", "next_step"),
        ("docker", "docker ps", "docker exec", "requires"),
        ("docker", "docker ps", "docker logs", "requires"),
        ("kubectl", "kubectl get", "kubectl describe", "next_step"),
        ("kubectl", "kubectl get", "kubectl logs", "next_step"),
        ("apt", "apt update", "apt install", "next_step"),
        ("npm", "npm install", "npm run", "next_step"),
        ("cargo", "cargo build", "cargo test", "next_step"),
        ("go", "go mod init", "go test", "next_step"),
        ("terraform", "terraform init", "terraform plan", "next_step"),
        ("terraform", "terraform plan", "terraform apply", "next_step"),
    ]
    for tool, before, after, kind in workflows:
        first = next((node for node in nodes if node["tool"] == tool and
                      node["template"].startswith(before)), None)
        second = next((node for node in nodes if node["tool"] == tool and
                       node["template"].startswith(after)), None)
        if first and second:
            source, target = (second, first) if kind == "requires" else (first, second)
            connect(source["id"], target["id"], kind, 0.8)
    return counts


def expand(graph: dict, pages_root: Path, target_nodes: int) -> tuple[dict, dict]:
    validate_json_graph(graph)
    candidates = page_candidates(pages_root)
    seen_ids = {node["id"] for node in graph["nodes"]}
    seen_commands = {normalize(node["command"]) for node in graph["nodes"]}
    seen_templates = {normalize(node["template"]) for node in graph["nodes"]}
    selected = []
    used = set()
    budget = max(0, target_nodes - len(graph["nodes"]))
    domain_counts = defaultdict(int)

    def take(candidate: dict) -> bool:
        if len(selected) >= budget or candidate["id"] in seen_ids or candidate["id"] in used:
            return False
        if normalize(candidate["command"]) in seen_commands or normalize(candidate["template"]) in seen_templates:
            return False
        used.add(candidate["id"])
        seen_commands.add(normalize(candidate["command"]))
        seen_templates.add(normalize(candidate["template"]))
        selected.append(candidate)
        domain_counts[candidate["domain"]] += 1
        return True

    for domain, phrases in REQUIRED.items():
        for phrase in phrases:
            if any(node["template"].startswith(phrase) for node in graph["nodes"]):
                continue
            for candidate in candidates:
                if candidate["domain"] == domain and candidate["template"].startswith(phrase) and take(candidate):
                    break

    for domain, tools in DOMAINS.items():
        for tool in tools:
            if any(node["tool"] == tool for node in graph["nodes"]):
                continue
            for candidate in candidates:
                if candidate["domain"] == domain and candidate["tool"] == tool and take(candidate):
                    break

    quotas = {domain: round(budget * weight / 100) for domain, weight in WEIGHTS.items()}
    for domain in DOMAINS:
        for candidate in candidates:
            if candidate["domain"] == domain and domain_counts[domain] < quotas[domain]:
                take(candidate)
    for candidate in candidates:
        take(candidate)
        if len(selected) >= budget:
            break

    added = []
    for candidate in selected:
        node = {key: candidate[key] for key in ("id", "tool", "label", "command",
                                                "summary", "tags", "template", "slots")}
        graph["nodes"].append(node)
        added.append({**node, "domain": candidate["domain"], "page": candidate["page"]})
    edge_counts = add_edges(graph, added)
    validate_json_graph(graph)
    return graph, {"added_nodes": len(added), "domains": dict(domain_counts),
                   "edges": dict(edge_counts), "candidates": len(candidates)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, default=Path("/tmp/tldr/pages"))
    parser.add_argument("--graph", type=Path, default=ROOT / "data/graph.json")
    parser.add_argument("--target-nodes", type=int, default=1100)
    args = parser.parse_args()
    if args.target_nodes < 1:
        parser.error("--target-nodes must be positive")
    graph, report = expand(json.loads(args.graph.read_text(encoding="utf-8")),
                           args.pages, args.target_nodes)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.graph.parent,
                                         prefix=f".{args.graph.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(graph, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, args.graph)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    validate_json_graph(json.loads(args.graph.read_text(encoding="utf-8")))
    print(f"Validated {len(graph['nodes'])} nodes and {len(graph['edges'])} edges "
          f"({report['added_nodes']} new nodes from {report['candidates']} candidates).")
    for domain in (*DOMAINS, "other"):
        count = sum(domain_of(node) == domain for node in graph["nodes"])
        print(f"  {domain}: {count} nodes ({report['domains'].get(domain, 0)} new)")
    print("New edges: " + ", ".join(f"{kind}={count}" for kind, count in sorted(report["edges"].items())))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a reproducible, graph-grounded command slot-filling dataset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shlex
import statistics
import string
import sys
import unicodedata

LANGS = {"vi": .40, "vi_nodau": .25, "en": .25, "mix": .10}
SCENARIOS = {"single": .33, "slot_fill": .22, "cwd": .13, "chain": .09,
             "vague": .08, "missing_arg": .07, "error_fix": .06, "danger": .02}
FIELDS = ("id", "node_id", "seed_id", "chain_node_ids", "query", "context", "template", "target",
          "slots", "missing_slots", "lang", "scenario", "pair_type", "danger",
          "is_noisy", "clean_query")
REQUIRED = {"id", "tool", "domain", "tags", "summary_vi", "summary_en", "template", "slots"}
SLOT_TYPES = {"port", "int", "path", "filename", "branch", "container", "image", "host",
              "url", "package", "pattern", "user", "size_spec", "ip", "duration",
              "version", "text", "identifier", "mode", "commit"}
GENERIC_VALUE = re.compile(r"[a-z]+\d+\Z")
SLOT_VALIDATORS = {
    "port": r"(?:[1-9]\d{0,3}|[1-5]\d{4}|6[0-4]\d{3}|65[0-4]\d{2}|655[0-2]\d|6553[0-5])",
    "int": r"\d+", "path": r"(?:/|\./|\.\./|~/)[^\0]*|\.",
    "filename": r"[^/\0]+\.[A-Za-z0-9]+", "branch": r"(?:[\w.-]+/)?[\w.-]+",
    "container": r"[a-z][a-z0-9_.-]*", "image": r"[\w.-]+/[\w./-]+:[\w.-]+",
    "host": r"[\w.-]+\.[A-Za-z]{2,}", "url": r"https?://\S+",
    "package": r"[a-z][a-z0-9_.-]*", "pattern": r"\S(?:[^\0]*\S)?",
    "user": r"[a-z_][a-z0-9_-]*", "size_spec": r"[+-]?\d+(?:[kKmMgGtT]|[kKmMgGtT][bB])?",
    "ip": r"(?:\d{1,3}\.){3}\d{1,3}", "duration": r"\d+(?:ms|s|m|h)?",
    "version": r"v?\d+(?:\.\d+){1,3}", "text": r"\S(?:[^\0]*\S)?",
    "identifier": r"[A-Za-z_][\w.-]*", "mode": r"[0-7]{3,4}",
    "commit": r"(?:[0-9a-f]{7,40}|HEAD(?:~\d+)?)",
}
FIXED_EXAMPLES = {
    "value_1g": "1G", "value_500k": "+500k", "value_10m": "-10M",
    "value_1": "1", "value_100": "100", "value_10": "10",
    "value_128mb": "128MB", "value_2gb": "2GB", "value_80": "80",
    "value_127_0_0_1": "127.0.0.1", "value_1_1_1_1": "1.1.1.1",
    "value_8_8_8_8": "8.8.8.8", "value_1234": "1234",
    "value_644": "644", "dev_tty12": "/dev/tty12", "dev_tty13": "/dev/tty13",
    "http_127_0_0_1": "http://127.0.0.1:8080",
    "debug_debugaddr_0_0_0_0": "--debug --debugaddr 0.0.0.0:6666",
}
PLACEHOLDER = re.compile(r"\{([a-zA-Z_][a-zA-Z_0-9]*)\}")
ANGLE = re.compile(r"<([a-zA-Z_][a-zA-Z_0-9]*)>")
ABBREVIATIONS = dict(zip(
    "duong_dan danh_sach du_lieu cai_dat cap_nhat kiem_tra tim_kiem thu_muc tep_tin \
    nhanh_moi xoa_bo tao_moi hien_thi dong_goi khoi_dong dung_lai tai_xuong day_len \
    ket_noi may_chu nguoi_dung du_an phien_ban loi_he_thong cau_hinh mang_noi_bo \
    bao_cao ho_tro thu_nghiem su_dung bo_qua tat_ca".split(),
    "dl ds data cd cn kt tk tm file nm xoa tao ht dg kd dung tai day kn server user project ver loi cfg lan bc help test sd bo all".split()))
FIX_ERRORS = ("command not found", "permission denied", "connection refused",
              "No such file or directory", "port is already allocated", "module not found")
MARKERS = {
    "python": ("pyproject.toml",), "poetry": ("pyproject.toml", "poetry.lock"),
    "uv": ("pyproject.toml", "uv.lock"), "pip": ("requirements.txt",),
    "node": ("package.json",), "npm": ("package.json", "package-lock.json"),
    "pnpm": ("package.json", "pnpm-lock.yaml"), "yarn": ("package.json", "yarn.lock"),
    "rust": ("Cargo.toml",), "go": ("go.mod",),
    "java": ("pom.xml",), "docker": ("Dockerfile", "docker-compose.yml"),
    "empty": (),
}
VERBS = {
    "vi": ("giup toi", "hay", "can", "muon", "cho toi", "lam on", "thu", "chi cach"),
    "vi_nodau": ("giup toi", "hay", "can", "muon", "cho toi", "lam on", "thu", "chi cach"),
    "en": ("please", "I need to", "show how to", "can you", "help me", "try to", "I'd like to", "tell me how to"),
    "mix": ("giup toi", "please", "can", "show me", "muon", "I need to", "hay", "help me"),
}
QUALIFIERS = {
    "vi": ("trong du an nay", "luc nay", "tai day", "cho cong viec nay", "mot cach nhanh", "theo cach don gian"),
    "vi_nodau": ("trong du an nay", "luc nay", "tai day", "cho cong viec nay", "mot cach nhanh", "theo cach don gian"),
    "en": ("in this project", "right now", "here", "for this task", "quickly", "with a simple command"),
    "mix": ("trong project nay", "right now", "tai day", "for this task", "quickly", "voi lenh don gian"),
}
POLITE = ("", "nhe", "voi", "please", "thanks", "?", "giup minh", "neu duoc")


def strip_diacritics(value: str) -> str:
    value = value.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(
        c for c in unicodedata.normalize("NFD", value)
        if unicodedata.category(c) != "Mn"))


def normalize(value: str) -> str:
    return " ".join(strip_diacritics(value).casefold().split())


def semantic_type(name: str, original: str) -> str:
    lowered = name.lower()
    if "size" in lowered or "threshold" in lowered: return "size_spec"
    if "port" in lowered: return "port"
    if lowered in {"pid", "process_id", "issue_number", "pr_number"}: return "int"
    if "seconds" in lowered or "timeout" in lowered: return "duration"
    if "version" in lowered: return "version"
    if "mode" in lowered or "permission" in lowered: return "mode"
    if "commit" in lowered or "hash" in lowered: return "commit"
    if "playbook" in lowered or "inventory" in lowered: return "filename"
    if "message" in lowered or lowered in {"command", "body", "title"}: return "text"
    return original


def canonicalize_node(node: dict) -> tuple[dict, dict[str, str]]:
    """Turn tldr example literals into text and rename opaque slot labels."""
    node = dict(node)
    aliases = {}
    slots = []
    used = set()
    template = node["template"]
    for slot in node["slots"]:
        old = slot["name"]
        if old in FIXED_EXAMPLES:
            replacement = FIXED_EXAMPLES[old]
            aliases[old] = replacement
            template = template.replace("{" + old + "}", replacement)
            continue
        if old == "value_123" and node["tool"] == "gh":
            new = "pr_number"
        elif old.startswith("value_"):
            new = "argument"
        elif re.search(r"\d$", old):
            new = re.sub(r"(?:_?\d+)+$", "", old).rstrip("_") or "argument"
        else:
            new = old
        base = new
        suffix = 0
        suffix_words = ("second", "third", "fourth", "fifth")
        while new in used:
            new = f"{base}_{suffix_words[suffix] if suffix < len(suffix_words) else 'extra'}"
            suffix += 1
        used.add(new)
        aliases[old] = "{" + new + "}"
        template = template.replace("{" + old + "}", "{" + new + "}")
        slots.append({**slot, "name": new, "type": semantic_type(new, slot["type"])})
    node["template"] = template
    node["slots"] = slots
    if not slots:
        node["command"] = template
    return node, aliases


def valid_slot_value(kind: str, value: str) -> bool:
    return (isinstance(value, str) and not GENERIC_VALUE.fullmatch(value)
            and bool(re.fullmatch(SLOT_VALIDATORS[kind], value)))


def counts(total: int, proportions: dict[str, float]) -> dict[str, int]:
    raw = {k: total * v / sum(proportions.values()) for k, v in proportions.items()}
    result = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - result[k], k), reverse=True)[:total - sum(result.values())]:
        result[k] += 1
    return result


def load_graph(path: Path) -> tuple[dict, list]:
    graph = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise ValueError("graph requires nodes and edges arrays")
    bad = []
    nodes = {}
    for index, node in enumerate(graph["nodes"]):
        nid = str(node.get("id", f"<index:{index}>")) if isinstance(node, dict) else f"<index:{index}>"
        if not isinstance(node, dict) or REQUIRED - node.keys() or not isinstance(node.get("slots"), list):
            bad.append(nid)
            continue
        node, aliases = canonicalize_node(node)
        node["_slot_aliases"] = aliases
        slots = node["slots"]
        if (not all(isinstance(s, dict) and {"name", "type", "required"} <= s.keys()
                    and isinstance(s["name"], str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", s["name"])
                    and isinstance(s["type"], str) and s["type"] in SLOT_TYPES
                    and isinstance(s["required"], bool) for s in slots)
            or {s["name"] for s in slots} != set(PLACEHOLDER.findall(node["template"]))
            or not all(isinstance(node[k], str) for k in ("id", "tool", "domain", "summary_vi", "summary_en", "template"))
            or not isinstance(node["tags"], list)):
            bad.append(nid)
            continue
        if nid in nodes:
            bad.append(nid)
        nodes[nid] = node
    if bad:
        raise ValueError("nodes missing required fields or invalid slots: " + ", ".join(sorted(set(bad))))
    edges = []
    for edge in graph["edges"]:
        if (not isinstance(edge, dict) or edge.get("source") not in nodes
            or edge.get("target") not in nodes or edge.get("edge_type") not in
            {"alternative", "requires", "next_step", "fixes_error"}):
            raise ValueError(f"invalid graph edge: {edge}")
        edges.append(edge)
    if not nodes:
        raise ValueError("graph has no nodes")
    return nodes, edges


def load_seeds(path: Path | None, nodes: dict) -> dict:
    seeds = defaultdict(list)
    if path is None:
        return seeds
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("node_id") not in nodes or row.get("lang") not in ("vi", "en", "mix", "vi_nodau") or not isinstance(row.get("text"), str):
                raise ValueError(f"invalid seed at line {line_no}")
            if set(PLACEHOLDER.findall(row["text"])) - {s["name"] for s in nodes[row["node_id"]]["slots"]}:
                for old, replacement in nodes[row["node_id"]].get("_slot_aliases", {}).items():
                    row["text"] = row["text"].replace("{" + old + "}", replacement)
                if set(PLACEHOLDER.findall(row["text"])) - {s["name"] for s in nodes[row["node_id"]]["slots"]}:
                    raise ValueError(f"unknown seed placeholder at line {line_no}")
            seeds[row["node_id"], row["lang"]].append((seed_id(row), row["text"]))
    return seeds


def seed_id(row: dict) -> str:
    payload = json.dumps({key: row.get(key) for key in
                          ("node_id", "node_ids", "lang", "kind", "text", "error_text")},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def split_seed_file(source: Path, index_path: Path, eval_path: Path) -> dict:
    by_node = defaultdict(list)
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_node[row["node_id"]].append({"seed_id": seed_id(row), **row})
    partitions = {"index": [], "eval": []}
    for node_id in sorted(by_node):
        rows = sorted(by_node[node_id], key=lambda item: item["seed_id"])
        count = min(max(round(len(rows) * .7), 1), len(rows) - 1) if len(rows) > 1 else len(rows)
        partitions["index"].extend(rows[:count])
        partitions["eval"].extend(rows[count:])
    for name, path in (("index", index_path), ("eval", eval_path)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for row in partitions[name]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {name: len(rows) for name, rows in partitions.items()}


def slot_pool(kind: str) -> tuple[str, ...]:
    topics = ("server", "request", "database", "worker", "archive", "invoice", "session",
              "config", "backup", "deploy")
    if kind == "port": return tuple(str(2000 + 137 * i) for i in range(100))
    if kind == "int": return tuple(str(i + 1) for i in range(100))
    if kind == "path": return tuple(("./cấu hình", "./my file", "./test_run", "/src/config.v2")[i]
                                    if i < 4 else f"{('/src/', './', '../', '/tmp/')[i % 4]}{topics[i % 10]}-{i // 10}"
                                    for i in range(100))
    if kind == "filename": return tuple(f"{topics[i % 10]}-{i // 10}.{('txt','json','log','md')[i % 4]}" for i in range(100))
    if kind == "branch": return tuple(f"{('feature','fix','release','chore')[i % 4]}/{topics[i % 10]}-{i}" for i in range(100))
    if kind == "container": return tuple(f"{topics[i % 10]}-svc-{i}" for i in range(100))
    if kind == "image": return tuple(f"registry.example.org/{topics[i % 10]}:{i + 1}" for i in range(100))
    if kind == "host": return tuple(f"{topics[i % 10]}-{i}.example.org" for i in range(100))
    if kind == "url": return tuple(f"https://example.org/{topics[i % 10]}/{i}" for i in range(100))
    if kind == "package": return tuple(f"{topics[i % 10]}-lib-{i}" for i in range(100))
    if kind == "pattern": return tuple(f"{('error','TODO','warning','failed','timeout')[i % 5]}-{i}" for i in range(100))
    if kind == "user": return tuple(f"{topics[i % 10]}_operator_{i}" for i in range(100))
    if kind == "size_spec": return tuple(f"+{i + 1}{('k','M','G')[i % 3]}" for i in range(100))
    if kind == "ip": return tuple(f"192.0.2.{i + 1}" for i in range(100))
    if kind == "duration": return tuple(f"{i + 1}{('s','m','h')[i % 3]}" for i in range(100))
    if kind == "version": return tuple(f"v1.{i // 10}.{i % 10}" for i in range(100))
    if kind == "text": return tuple(f"Update {topics[i % 10]} configuration {i}" for i in range(100))
    if kind == "identifier": return tuple(f"{topics[i % 10]}_id_{i}" for i in range(100))
    if kind == "mode": return tuple(f"{0o600 + i:03o}" for i in range(100))
    if kind == "commit": return tuple(f"{i + 1:040x}" for i in range(100))
    raise ValueError(kind)


def split_nodes(nodes: dict, rng: random.Random) -> dict[str, str]:
    by_template = defaultdict(list)
    domain_sizes = Counter()
    for nid, node in nodes.items():
        by_template[node["template"]].append(nid)
        domain_sizes[node["domain"]] += 1

    proportions = {"train": .85, "val": .05, "test": .10}
    targets = {domain: counts(size, proportions) for domain, size in domain_sizes.items()}
    assigned = defaultdict(Counter)
    template_groups = [sorted(ids) for ids in by_template.values()]
    rng.shuffle(template_groups)
    template_groups.sort(key=len, reverse=True)
    result = {}
    for ids in template_groups:
        domains = Counter(nodes[nid]["domain"] for nid in ids)

        def score(split: str) -> float:
            # Keep exact-template groups intact while minimizing per-domain drift.
            return sum(
                ((assigned[domain][split] + size - targets[domain][split]) ** 2
                 - (assigned[domain][split] - targets[domain][split]) ** 2)
                / (targets[domain][split] + .5)
                for domain, size in domains.items()
            )

        split = min(proportions, key=score)
        for nid in ids:
            result[nid] = split
            assigned[nodes[nid]["domain"]][split] += 1
    return result


def node_caps(total: int, nodes: dict) -> dict:
    ids = sorted(nodes)
    weights = {nid: max(float(nodes[nid].get("popularity", 1)), 0.001) for nid in ids}
    minimum, maximum = (20, 200) if total >= 20 * len(ids) else (1, total)
    if minimum * len(ids) > total or maximum * len(ids) < total:
        raise ValueError("record total cannot satisfy per-node bounds")
    result = {nid: minimum for nid in ids}
    remaining = total - minimum * len(ids)
    while remaining:
        eligible = [nid for nid in ids if result[nid] < maximum]
        if not eligible: raise ValueError("node allocation exhausted")
        quotas = counts(remaining, {nid: weights[nid] for nid in eligible})
        granted = 0
        for nid in eligible:
            add = min(quotas[nid], maximum - result[nid])
            result[nid] += add
            granted += add
        if not granted:
            for nid in eligible[:remaining]: result[nid] += 1
            granted = min(remaining, len(eligible))
        remaining -= granted
    return result


def context_line(flavor: str, serial: int) -> str:
    markers = MARKERS[flavor]
    return f"CWD: /home/demo/project-{serial} | Files: {','.join(markers) if markers else 'none'}"


def render(node: dict, values: dict[str, str], missing: list[str]) -> str:
    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name in missing: return f"<{name}>"
        raw = values[name]
        return shlex.quote(raw) if raw != "." or " " in raw else "."
    template = re.sub(r"(['\"])\{([a-zA-Z_][a-zA-Z_0-9]*)\}\1", lambda m: "{" + m.group(2) + "}", node["template"])
    return PLACEHOLDER.sub(replace, template)


def shell_segments(command: str) -> list[str]:
    """Split shell command chains only at unquoted && operators."""
    segments = []
    start = index = 0
    quote = None
    escaped = False
    while index < len(command):
        char = command[index]
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif command.startswith(" && ", index):
            segments.append(command[start:index])
            index += 4
            start = index
            continue
        index += 1
    segments.append(command[start:])
    return segments


def query_text(node: dict, lang: str, values: dict[str, str], seeds: dict,
               serial: int, rng: random.Random) -> tuple[str, str]:
    pool = seeds[node["id"], lang]
    summary = node["summary_en"] if lang == "en" else node["summary_vi"]
    if len(pool) >= 8:
        chosen_seed_id, base = pool[serial % len(pool)]
    else:
        chosen_seed_id = f"generated:{node['id']}:{lang}:{serial}"
        verb = VERBS[lang][serial % len(VERBS[lang])]
        qualifier = QUALIFIERS[lang][(serial // len(VERBS[lang])) % len(QUALIFIERS[lang])]
        polite = POLITE[(serial // (len(VERBS[lang]) * len(QUALIFIERS[lang]))) % len(POLITE)]
        base = f"{verb} {summary} {qualifier} {polite}"
    sentinels = {}
    for index, (name, raw) in enumerate(values.items()):
        replacement = f"ZZSLOT{index}ZZ" if lang == "vi_nodau" else raw
        sentinels[replacement] = raw
        if "{" + name + "}" in base:
            base = base.replace("{" + name + "}", replacement)
        elif raw not in base:
            base += f" {name} {replacement}"
    base = PLACEHOLDER.sub("", base)
    if lang == "vi_nodau":
        base = strip_diacritics(base)
        if rng.random() < .30:
            for word, short in ABBREVIATIONS.items():
                base = re.sub(rf"\b{re.escape(word.replace('_', ' '))}\b", short, base, count=1)
        for token, raw in sentinels.items(): base = base.replace(token, raw)
    return unicodedata.normalize("NFC", " ".join(base.split())), chosen_seed_id


def edge_maps(edges: list) -> tuple[dict, dict, dict]:
    alternatives, chains, fixes = defaultdict(set), defaultdict(list), defaultdict(list)
    for edge in edges:
        source, target, kind = edge["source"], edge["target"], edge["edge_type"]
        if kind == "alternative":
            alternatives[source].add(target); alternatives[target].add(source)
        elif kind in ("next_step", "requires"):
            chains[source].append(target)
        else:
            fixes[target].append(source)
    return alternatives, chains, fixes


def hard_candidates(nid: str, nodes: dict, splits: dict, alternatives: dict) -> list[str]:
    source = nodes[nid]
    same_split = [other for other in nodes if other != nid and splits[other] == splits[nid]
                  and other not in alternatives[nid]
                  and not (set(nodes[other]["tags"]) & set(source["tags"]))
                  and nodes[other]["template"] != source["template"]]
    same_tool = [other for other in same_split if nodes[other]["tool"] == source["tool"]]
    return same_tool or [other for other in same_split if nodes[other]["domain"] == source["domain"]]


def compatible_alternatives(nid: str, nodes: dict, splits: dict, alternatives: dict) -> list[str]:
    schema = [(slot["name"], slot["type"]) for slot in nodes[nid]["slots"]]
    return [other for other in sorted(alternatives[nid]) if splits[other] == splits[nid]
            and [(slot["name"], slot["type"]) for slot in nodes[other]["slots"]] == schema]


def mutate(query: str, protected: list[str], lang: str, rng: random.Random) -> str:
    spans = []
    for item in sorted(set(protected), key=len, reverse=True):
        if item:
            spans += [(m.start(), m.end()) for m in re.finditer(re.escape(item), query)]
    tokens = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[^\s]+", query)]
    options = [(a, b, word) for a, b, word in tokens if len(word) >= 3
               and not any(a < end and b > start for start, end in spans)]
    rng.shuffle(options)
    changed = query
    for a, b, word in options:
        core = word.strip(string.punctuation)
        if len(core) < 3: continue
        i = rng.randrange(len(core) - 1)
        kind = rng.randrange(9)
        if kind == 0 and len(core) >= 7:
            variant = core[:i] + core[i + 1] + core[i] + core[i + 2:]
        elif kind == 1:
            variant = core[:i] + core[i] + core[i:]
        elif kind == 2:
            keyboard = {"a": "s", "s": "a", "d": "f", "f": "d", "e": "r", "r": "e",
                        "i": "o", "o": "i", "n": "m", "m": "n", "t": "y", "y": "t"}
            variant = core[:i] + keyboard.get(core[i], core[i]) + core[i + 1:]
        elif kind == 3 and lang in ("vi", "mix") and strip_diacritics(core) != core:
            variant = strip_diacritics(core)
        elif kind == 4 and lang in ("vi", "vi_nodau"):
            variant = core[:i] + core[i + 1:]  # incomplete Telex/VNI keystroke
        elif kind == 5 and len(core) >= 7:
            variant = core[:i + 1] + " " + core[i + 1:]  # split word
        elif kind == 6:
            following = re.match(r"(\s+)([^\s]+)", query[b:])
            if following:
                next_end = b + following.end()
                if not any(b < end and next_end > start for start, end in spans):
                    merged = query[:b] + following.group(2) + query[next_end:]
                    if edit_distance(query[a:next_end], merged[a:b + len(following.group(2))]) / len(query[a:next_end]) <= .30:
                        if all(item in merged for item in protected if item): return merged
            variant = core[:i] + core[i + 1:]
        elif kind == 7:
            slang = {"khong": "hong", "không": "hông", "please": "plese", "project": "projct"}
            variant = slang.get(core.casefold(), core[:i] + core[i + 1:])
        else:
            variant = core[:i] + core[i + 1:]
        if variant == core or edit_distance(core, variant) / len(core) > .30: continue
        replacement = word.replace(core, variant, 1)
        changed = query[:a] + replacement + query[b:]
        if all(item in changed for item in protected if item): return changed
    return query


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = row
    return previous[-1]


def validate_record(row: dict, nodes: dict, splits: dict, split: str) -> None:
    if tuple(row) != FIELDS: raise ValueError("record fields differ from schema")
    nid = row["node_id"]
    if nid is not None and splits[nid] != split: raise ValueError("query split leakage")
    kinds = {slot["name"]: slot["type"] for slot in nodes[nid]["slots"]} if nid else {}
    if row["chain_node_ids"]:
        for next_id in row["chain_node_ids"][1:]:
            kinds.update({"next_" + slot["name"]: slot["type"] for slot in nodes[next_id]["slots"]})
    for name, value in row["slots"].items():
        if name not in kinds or not valid_slot_value(kinds[name], value):
            raise ValueError(f"invalid {kinds.get(name, 'unknown')} slot {name}={value!r}")
    if row["pair_type"] != "easy_neg" or nid is not None:
        if row["target"] != "none" and row["scenario"] == "chain":
            if not all(splits[x] == split for x in row["chain_node_ids"]): raise ValueError("chain split leakage")
    if row["target"] != "none":
        segments = shell_segments(row["target"].removeprefix("[CHAIN] "))
        try:
            parsed = [shlex.split(segment) for segment in segments]
        except ValueError as exc:
            raise ValueError(f"invalid target for {nid}: {row['target']!r}: {exc}") from exc
        if PLACEHOLDER.search(row["target"]): raise ValueError("unfilled brace placeholder")
        related = row["chain_node_ids"] or ([nid] if nid is not None else [])
        slot_names = {slot["name"] for related_id in related for slot in nodes[related_id]["slots"]}
        if (set(ANGLE.findall(row["target"])) & slot_names) - set(row["missing_slots"]):
            raise ValueError("unlisted missing slot")
        clean = row["clean_query"] if row["is_noisy"] else row["query"]
        for value in row["slots"].values():
            if value not in clean and value != ".": raise ValueError(f"slot {value!r} absent from query {clean!r}")
            if value not in " ".join(token for segment in parsed for token in segment) and value != ".":
                raise ValueError(f"slot {value!r} absent from target")
    if row["is_noisy"] and not row["clean_query"]: raise ValueError("noisy record lacks clean query")


def generate(nodes: dict, edges: list, seeds: dict, total: int, seed: int) -> tuple[dict, dict]:
    if total < len(nodes): raise ValueError("total must cover every node")
    seeds = defaultdict(list, seeds)
    rng = random.Random(seed)
    splits = split_nodes(nodes, rng)
    alternatives, chains, fixes = edge_maps(edges)
    hard = {nid: hard_candidates(nid, nodes, splits, alternatives) for nid in nodes}
    chain = {nid: [x for x in chains[nid] if splits[x] == splits[nid]] for nid in nodes}
    pos_count = round(total * .70)
    negative_count = total - pos_count
    pos_scenarios = counts(pos_count, SCENARIOS)
    neg_types = counts(negative_count, {"hard_neg": .70, "different_tool": .10, "ood": .10, "chat": .10})
    normal_count = total - neg_types["ood"] - neg_types["chat"]
    remaining = node_caps(normal_count, nodes)
    records = {"train": [], "val": [], "test": []}
    seen, near = set(), Counter()
    rejected = Counter()
    report = {"fallback_nodes": sorted(nid for nid in nodes if any(len(seeds[nid, lang]) < 8 for lang in LANGS)),
              "rejected": rejected, "downgraded_hard_negatives": 0, "chain_split_fallback": 0}
    job_amounts = {(s, "positive"): count for s, count in pos_scenarios.items()}
    job_amounts.update({(s, "hard_neg" if s == "hard_neg" else "easy_neg"): count
                        for s, count in neg_types.items()})
    chunks = []
    for (scenario, pair), amount in job_amounts.items():
        for lang, count in counts(amount, LANGS).items():
            if scenario in ("vague", "cwd"):
                for _ in range(count // 2):
                    chunks.append([(scenario, pair, lang, True), (scenario, pair, lang, False)])
                if count % 2: chunks.append([("single" if scenario == "vague" else "cwd", pair, lang, False)])
            else:
                chunks.extend([[(scenario, pair, lang, False)]] * count)
    rng.shuffle(chunks)
    jobs = [job for chunk in chunks for job in chunk]
    serials = Counter()
    slot_serial = Counter()
    sampled_frequencies = defaultdict(Counter)
    def choose_slot(slot: dict) -> str:
        if "default" in slot:
            value = str(slot["default"])
            if not valid_slot_value(slot["type"], value):
                raise ValueError(f"invalid default for {slot['name']}: {value!r}")
            return value
        kind = slot["type"]
        pool = slot_pool(kind)
        start = slot_serial[kind] % len(pool)
        value = min((pool[(start + offset) % len(pool)] for offset in range(len(pool))),
                    key=lambda raw: sampled_frequencies[kind][raw])
        slot_serial[kind] += 1
        sampled_frequencies[kind][value] += 1
        return value
    vague_pending = {}
    cwd_pending = {}
    for scenario, pair, lang, may_start_pair in jobs:
        split = None
        paired_vague = None
        paired_cwd = None
        if scenario in ("ood", "chat"):
            split = rng.choices(("train", "val", "test"), weights=(85, 5, 10))[0]
            nid = None
        else:
            candidates = [x for x in remaining if remaining[x] > 0]
            if scenario == "vague" and lang in vague_pending:
                paired_vague = vague_pending.pop(lang)
                nid = paired_vague["node_id"]
                candidates = [nid]
            if scenario == "cwd" and lang in cwd_pending:
                paired_cwd = cwd_pending.pop(lang)
                nid = paired_cwd["node_id"]
                candidates = [nid]
            if scenario == "chain":
                eligible = [x for x in candidates if chain[x]]
                if eligible: candidates = eligible
                else: report["chain_split_fallback"] += 1; scenario = "single"
            if scenario == "error_fix":
                eligible = [x for x in candidates if fixes[x]]
                if eligible: candidates = eligible
                else: rejected["error_fix_fallback"] += 1; scenario = "single"
            if scenario == "danger":
                eligible = [x for x in candidates if nodes[x].get("danger")]
                if eligible: candidates = eligible
                else: rejected["danger_fallback"] += 1; scenario = "single"
            if scenario == "vague":
                eligible = [x for x in candidates if paired_vague or any(
                    remaining[other] > 0 for other in compatible_alternatives(x, nodes, splits, alternatives))]
                if eligible: candidates = eligible
                else: rejected["vague_fallback"] += 1; scenario = "single"
            if paired_vague or paired_cwd:
                nid = (paired_vague or paired_cwd)["node_id"]
            else:
                nid = rng.choices(candidates, weights=[remaining[x] for x in candidates])[0]
                remaining[nid] -= 1
            split = splits[nid]
        serials[nid, lang, scenario, pair] += 1
        serial = serials[nid, lang, scenario, pair]
        if nid is None:
            chosen_seed_id = f"generated:ood:{lang}:{serial}"
            query = (("thoi tiet hom nay the nao", "ke mot cau chuyen ngan", "ban co khoe khong") if lang != "en" else
                     ("What is the weather today", "Tell me a short story", "How are you"))[serial % 3]
            query += f" {serial}"
            template = "none"
            target = "none"
            values = {}
            missing = []
            context = None
            chain_ids = None
            danger = False
        else:
            node = nodes[nid]
            values = {}
            if paired_vague or paired_cwd:
                values = dict((paired_vague or paired_cwd)["values"])
                for slot in node["slots"]:
                    if "default" not in slot and slot["name"] in values:
                        sampled_frequencies[slot["type"]][values[slot["name"]]] += 1
            else:
                for slot in node["slots"]:
                    values[slot["name"]] = choose_slot(slot)
            missing = []
            if scenario == "missing_arg":
                required = [s["name"] for s in node["slots"] if s["required"]]
                if required:
                    missing = [required[serial % len(required)]]
                    values.pop(missing[0])
                else:
                    rejected["missing_arg_fallback"] += 1
                    scenario = "single"
            query, chosen_seed_id = query_text(node, lang, values, seeds, serial, rng)
            if paired_vague or paired_cwd:
                query = (paired_vague or paired_cwd)["query"]
                chosen_seed_id = (paired_vague or paired_cwd)["seed_id"]
            if scenario == "error_fix": query += "\n" + FIX_ERRORS[serial % len(FIX_ERRORS)]
            context = None
            if scenario == "cwd":
                flavor = node["tool"] if node["tool"] in MARKERS else list(MARKERS)[serial % len(MARKERS)]
                context = context_line(flavor, paired_cwd["serial"] if paired_cwd else serial // len(MARKERS))
            elif pair == "hard_neg" and serial % 2 == 0:
                mismatches = [flavor for flavor in MARKERS if flavor != node["tool"]
                              and MARKERS[flavor] != MARKERS.get(node["tool"], ())]
                context = context_line(mismatches[serial % len(mismatches)], serial // len(MARKERS))
            chain_ids = None
            template = node["template"]
            target = render(node, values, missing)
            danger = bool(node.get("danger", False))
            if scenario == "vague" and may_start_pair and not paired_vague:
                eligible = [x for x in compatible_alternatives(nid, nodes, splits, alternatives)
                            if remaining[x] > 0]
                if eligible:
                    alternate = eligible[serial % len(eligible)]
                    remaining[alternate] -= 1
                    vague_pending[lang] = {"node_id": alternate, "values": dict(values),
                                           "query": query, "seed_id": chosen_seed_id}
            if scenario == "cwd" and may_start_pair and not paired_cwd and node["tool"] in MARKERS:
                eligible = [x for x in compatible_alternatives(nid, nodes, splits, alternatives)
                            if remaining[x] > 0 and nodes[x]["tool"] in MARKERS
                            and MARKERS[nodes[x]["tool"]] != MARKERS[node["tool"]]]
                if eligible:
                    alternate = eligible[serial % len(eligible)]
                    remaining[alternate] -= 1
                    cwd_pending[lang] = {"node_id": alternate, "values": dict(values), "query": query,
                                         "seed_id": chosen_seed_id,
                                         "serial": serial // len(MARKERS)}
            if scenario == "chain":
                other = nodes[chain[nid][serial % len(chain[nid])]]
                other_values = {}
                for slot in other["slots"]:
                    other_values[slot["name"]] = choose_slot(slot)
                query += " then " + query_text(other, lang, other_values, seeds, serial, rng)[0]
                values.update({f"next_{k}": v for k, v in other_values.items()})
                chain_ids = [nid, other["id"]]
                template += " && " + other["template"]
                target = "[CHAIN] " + target + " && " + render(other, other_values, [])
            if pair == "hard_neg":
                eligible = hard[nid]
                if eligible:
                    wrong = nodes[eligible[serial % len(eligible)]]
                    # Negative templates have no target. Slot values describe the query only.
                    template = wrong["template"]
                    target = "none"
                else:
                    pair = "easy_neg"
                    scenario = "easy_neg"
                    report["downgraded_hard_negatives"] += 1
            if pair == "easy_neg" and scenario == "different_tool":
                wrongs = [x for x in nodes if splits[x] == split and nodes[x]["tool"] != node["tool"]]
                if wrongs: template = nodes[wrongs[serial % len(wrongs)]]["template"]
                target = "none"
                scenario = "easy_neg"
        row = {"id": "", "node_id": nid, "seed_id": chosen_seed_id,
               "chain_node_ids": chain_ids, "query": query,
               "context": context, "template": template, "target": target, "slots": values,
               "missing_slots": missing, "lang": lang, "scenario": scenario, "pair_type": pair,
               "danger": danger, "is_noisy": False, "clean_query": None}
        # Vary the query surface when an identical pair or near-duplicate is already full.
        for attempt in range(100):
            key = (row["query"], row["context"], row["template"])
            near_key = (nid, lang, scenario, pair, normalize(row["query"]))
            if key not in seen and near[near_key] < 3: break
            rejected["duplicate_retry"] += 1
            row["query"] += f" {'please' if lang == 'en' else 'giup'} {attempt + 1}"
        else:
            raise ValueError("unable to make unique query/template pair")
        seen.add(key); near[near_key] += 1
        if scenario == "vague" and not paired_vague and lang in vague_pending:
            vague_pending[lang]["query"] = row["query"]
        if scenario == "cwd" and not paired_cwd and lang in cwd_pending:
            cwd_pending[lang]["query"] = row["query"]
        records[split].append(row)
    if vague_pending or cwd_pending:
        raise ValueError("unpaired context or vague alternatives remain")
    # In-place augmentation: only query text changes, with the clean mate retained.
    all_rows = [row for rows in records.values() for row in rows]
    noise_target = round(total * .09)
    chosen = rng.sample(all_rows, len(all_rows))
    noisy = 0
    for row in chosen:
        if noisy >= noise_target: break
        protected = list(row["slots"].values())
        if row["scenario"] == "error_fix": protected.extend(FIX_ERRORS)
        changed = mutate(row["query"], protected, row["lang"], rng)
        if changed != row["query"]:
            row["clean_query"] = row["query"]
            row["query"] = changed
            row["is_noisy"] = True
            noisy += 1
    if noisy < round(total * .08): raise ValueError("noise coverage below 8%")
    # Stable IDs are hashes of all content other than ID.
    final_seen = set()
    final_near = Counter()
    slot_frequencies = defaultdict(Counter)
    templates_by_split = {split: {node["template"] for nid, node in nodes.items() if splits[nid] == split}
                          for split in records}
    for split, rows in records.items():
        for row in rows:
            row["query"] = unicodedata.normalize("NFC", row["query"])
            row["id"] = hashlib.sha256(json.dumps({k: v for k, v in row.items() if k != "id"},
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
            validate_record(row, nodes, splits, split)
            key = (row["query"], row["context"], row["template"])
            if key in final_seen: raise ValueError("duplicate query/context/template after noise")
            final_seen.add(key)
            near_key = (row["node_id"], row["lang"], row["scenario"], row["pair_type"], normalize(row["query"]))
            final_near[near_key] += 1
            if final_near[near_key] > 3: raise ValueError("near-duplicate cap exceeded")
            if row["node_id"] is not None:
                related = row["chain_node_ids"] or [row["node_id"]]
                for index, related_id in enumerate(related):
                    for slot in nodes[related_id]["slots"]:
                        key = ("next_" if index else "") + slot["name"]
                        raw = row["slots"].get(key)
                        if raw is not None and raw != slot.get("default"):
                            slot_frequencies[slot["type"]][raw] += 1
                if row["pair_type"] == "hard_neg":
                    matches = [x for x in nodes if nodes[x]["template"] == row["template"]]
                    if not matches or any(x in alternatives[row["node_id"]] for x in matches):
                        raise ValueError("hard negative matches an alternative")
                elif row["pair_type"] == "positive":
                    if row["template"] != " && ".join(nodes[x]["template"] for x in related):
                        raise ValueError("positive template differs from query node")
                    if row["scenario"] == "danger" and not row["danger"]:
                        raise ValueError("danger scenario lacks danger node")
            if row["template"] != "none":
                template_ids = row["chain_node_ids"] or []
                if template_ids:
                    leaked = any(nodes[nid]["template"] not in templates_by_split[split] for nid in template_ids)
                else:
                    leaked = row["template"] not in templates_by_split[split]
                if leaked:
                    raise ValueError("template split leakage")
    for kind, frequency in slot_frequencies.items():
        occurrences = sum(frequency.values())
        # A required two-record vague/CWD pair alone exceeds 3% below 67 samples.
        if occurrences >= 67 and max(frequency.values()) / occurrences > .03:
            raise ValueError(f"slot value concentration exceeds 3% for {kind}: {max(frequency.values())}/{occurrences}")
    return records, report


def print_report(records: dict, report: dict) -> None:
    all_rows = [r for rows in records.values() for r in rows]
    node_counts = Counter(r["node_id"] for r in all_rows if r["node_id"] not in (None, "synthetic-copy"))
    grams = defaultdict(list)
    for row in all_rows:
        words = row["query"].split()
        grams[row["lang"]].extend(zip(words, words[1:], words[2:]))
    summary = {
        "total": len(all_rows),
        "scenario": dict(Counter(r["scenario"] for r in all_rows)),
        "lang": dict(Counter(r["lang"] for r in all_rows)),
        "pair_type": dict(Counter(r["pair_type"] for r in all_rows)),
        "split": {k: len(v) for k, v in records.items()},
        "noise": dict(Counter("noisy" if r["is_noisy"] else "clean" for r in all_rows)),
        "records_per_node": {"min": min(node_counts.values()), "median": statistics.median(node_counts.values()),
                             "max": max(node_counts.values())},
        "distinct_word_3gram_ratio": {k: round(len(set(v)) / len(v), 4) if v else 0 for k, v in grams.items()},
        "fallback_nodes": report["fallback_nodes"],
        "rejected": dict(report["rejected"]),
        "downgraded_hard_negatives": report["downgraded_hard_negatives"],
        "chain_split_fallback": report["chain_split_fallback"],
        "eval_split": dict(Counter("noisy" if r["is_noisy"] else "clean" for r in records["test"])),
        "copy_drills": dict(Counter(r["pair_type"] for r in records["train"] if r["scenario"] == "copy_drill")),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def generate_with_drills(nodes: dict, edges: list, seeds: dict, total: int, seed: int,
                         copy_drill_share: float = .15) -> tuple[dict, dict]:
    """Reserve part of the total budget for train-only synthetic copy drills."""
    if not math.isfinite(copy_drill_share) or not 0 <= copy_drill_share < 1:
        raise ValueError("copy drill share must be in [0, 1)")
    drill_count = round(total * copy_drill_share)
    graph_count = total - drill_count
    records, report = generate(nodes, edges, seeds, graph_count, seed)
    if drill_count:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from gen_copy_drills import generate_drills
        splits = split_nodes(nodes, random.Random(seed))
        drills = generate_drills(drill_count, "A", nodes, splits, seed)
        records["train"].extend(drills)
    report["copy_drills"] = drill_count
    if sum(map(len, records.values())) != total:
        raise ValueError("copy drill allocation changed the requested total")
    return records, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/graph.json"))
    parser.add_argument("--seeds", type=Path, default=Path("data/seeds/queries.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--total", type=int, default=70000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-drill-share", type=float, default=.15)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--split-seeds-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        nodes, edges = load_graph(args.graph)
        if args.split_seeds_only:
            print(json.dumps(split_seed_file(args.seeds, args.seeds.parent / "index_seeds.jsonl",
                                             args.seeds.parent / "eval_seeds.jsonl")))
            return 0
        seeds = load_seeds(args.seeds if args.seeds.exists() else None, nodes)
        records, report = generate_with_drills(nodes, edges, seeds,
                                               min(args.total, 2000) if args.dry_run else args.total,
                                               args.seed, args.copy_drill_share)
        if report["fallback_nodes"]:
            print("WARNING: fallback queries used for nodes: " + ", ".join(report["fallback_nodes"]), file=sys.stderr)
        print_report(records, report)
        if not args.dry_run:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            for split, filename in (("train", "train.jsonl"), ("val", "val.jsonl"), ("test", "test_auto.jsonl")):
                with (args.out_dir / filename).open("w", encoding="utf-8") as stream:
                    for row in records[split]: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate validated natural-language query seeds for the cmd-s dataset builder."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
import unicodedata
from urllib import error, request
from urllib.parse import urlparse

from build_dataset_70k import load_graph

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT = "You write realistic requests that developers type into a terminal assistant. Reply with JSON only."
ECOSYSTEM_TOOLS = frozenset("pip pip3 poetry uv pipenv conda npm pnpm yarn bun cargo go mvn gradle composer bundle gem dotnet".split())
ENGLISH_TECH_TERMS = frozenset("api app branch build cache commit config container database deploy docker file git image install log merge package port project pull push repo run server service test version web".split())
VI_STOPWORDS = frozenset("cho cần có của để được giúp hãy mình muốn này những như sao tôi trong và với xin".split())
KIND_ORDER = ("direct", "situational", "terse", "agnostic")
BASE_QUOTAS = {
    "direct": {"vi": 6, "en": 5, "mix": 2},
    "situational": {"vi": 3, "en": 2, "mix": 1},
    "terse": {"vi": 3, "en": 2, "mix": 1},
    "agnostic": {"vi": 3, "en": 2, "mix": 1},
}
VAGUE_QUOTAS = {"vague": {"vi": 6, "en": 4, "mix": 2}}
ERROR_QUOTAS = {"error": {"vi": 4, "en": 3, "mix": 1}}
GLOBAL_QUOTAS = {"ood": 150, "chat": 100, "missing_tool": 150}
GLOBAL_LANG_SHARE = {"vi": .45, "en": .35, "mix": .20}
QUERY_FIELDS = ("node_id", "node_ids", "lang", "kind", "text", "error_text")
GLOBAL_FIELDS = ("lang", "kind", "text")
PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
SHELL_SYNTAX = ("`", "|", "&&", ";", "$(")
CLI_FLAG = re.compile(r"(?<!\S)-[A-Za-z]")
# These are fixed, commonly emitted tool messages. Unmapped fixes_error edges are skipped.
ERROR_TEXT_BY_FIX_ID = {
    "pkg-apt-fix-broken": "E: Unmet dependencies. Try 'apt --fix-broken install' with no packages (or specify a solution).",
}


def strip_diacritics(value: str) -> str:
    value = value.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(
        char for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"))


def normalized(value: str) -> str:
    return " ".join(strip_diacritics(value).casefold().split())


def quotas_for(node: dict) -> dict[str, dict[str, int]]:
    return {kind: dict(values) for kind, values in BASE_QUOTAS.items()
            if kind != "agnostic" or node["tool"].casefold() in ECOSYSTEM_TOOLS}


def alternative_components(nodes: dict, edges: list[dict]) -> tuple[list[list[str]], dict[str, list[str]]]:
    neighbours = defaultdict(set)
    for edge in edges:
        if edge["edge_type"] == "alternative":
            a, b = edge["source"], edge["target"]
            neighbours[a].add(b)
            neighbours[b].add(a)
    components = []
    seen = set()
    for nid in sorted(neighbours):
        if nid in seen:
            continue
        todo = [nid]
        member = []
        seen.add(nid)
        while todo:
            current = todo.pop()
            member.append(current)
            for other in sorted(neighbours[current]):
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
        if len(member) >= 2:
            components.append(sorted(member))
    return components, {nid: sorted(neighbours[nid]) for nid in nodes}


def prompt_for_node(node: dict, neighbours: list[dict], quotas: dict) -> str:
    data = {key: node[key] for key in ("tool", "domain", "tags", "summary_vi", "summary_en", "template")}
    data["slots"] = [{key: slot[key] for key in ("name", "type", "required")} for slot in node["slots"]]
    data["alternative_neighbour_summaries"] = [
        {"id": other["id"], "summary_vi": other["summary_vi"], "summary_en": other["summary_en"]}
        for other in neighbours]
    return ("Write query seeds for exactly this graph node.\n"
            + json.dumps(data, ensure_ascii=False, indent=2) + "\nQuotas by kind and language:\n"
            + json.dumps(quotas, ensure_ascii=False, indent=2)
            + "\nRules: Each query asks for exactly this node's action and must not be equally satisfied by an alternative neighbour command. "
              "Use {slot_name} placeholders instead of concrete values; at least 60% of direct queries include all required slots, at varied positions. "
              "Never include the command itself, flags, backticks, or shell syntax. "
              "vi is natural Vietnamese with full diacritics; developer terms such as commit, branch, container, and pull may stay English. "
              "en is natural English. mix is a Vietnamese sentence with English technical terms. "
              "Vary openings and mood (order, question, story). Use 2-20 words, no emoji. "
              "Reply with {\"queries\":[{\"lang\":\"vi|en|mix\",\"kind\":\"direct|situational|terse|agnostic\",\"text\":\"...\"}]}."
              " Do not produce commands, targets, or training records.")


def prompt_for_vague(members: list[dict], common_slots: set[str]) -> str:
    compact = [{key: node[key] for key in ("id", "tool", "summary_vi", "summary_en", "template")}
               for node in members]
    return ("Write vague user requests that ALL listed alternative commands can satisfy. "
            "Do not name a member's tool or a distinguishing action. Use only common slot placeholders. "
            "Use 2-20 words, natural vi/en/mix language, varied openings, no command syntax or emoji.\n"
            + json.dumps({"members": compact, "common_slots": sorted(common_slots), "quotas": VAGUE_QUOTAS}, ensure_ascii=False)
            + '\nReply with {"queries":[{"lang":"vi|en|mix","kind":"vague","text":"..."}]}')


def prompt_for_error(fixing: dict, broken: dict, error_text: str) -> str:
    return ("Write natural troubleshooting requests for the fixing node. Each text contains exactly one {error} placeholder. "
            "The error_text field is supplied separately and must not be rewritten. "
            "Use 2-20 words around the placeholder, no command syntax or emoji.\n"
            + json.dumps({"fixing_node": fixing["id"], "tool": fixing["tool"],
                          "broken_node": broken["id"], "error_text": error_text,
                          "summary_vi": fixing["summary_vi"], "summary_en": fixing["summary_en"],
                          "quotas": ERROR_QUOTAS}, ensure_ascii=False)
            + '\nReply with {"queries":[{"lang":"vi|en|mix","kind":"error","text":"... {error} ..."}]}')


def prompt_for_global(kind: str, language_counts: dict[str, int], graph_tools: set[str], batch_index: int) -> str:
    meaning = {
        "ood": "Requests for explanations, writing, or other tasks that are not terminal command requests.",
        "chat": "Greetings, thanks, and questions about the assistant, never terminal tasks.",
        "missing_tool": "Linux terminal tasks requiring a tool absent from the graph.",
    }[kind]
    return (f"Write {sum(language_counts.values())} {kind} queries: {meaning} "
            "Do not use any command template in the graph. Use natural vi/en/mix language, varied openings, and no shell syntax.\n"
            + json.dumps({"kind": kind, "batch_index": batch_index, "language_counts": language_counts,
                          "forbidden_graph_tools": sorted(graph_tools)}, ensure_ascii=False)
            + '\nReply with {"queries":[{"lang":"vi|en|mix","kind":"' + kind + '","text":"..."}]}')


def connection_settings() -> tuple[str, str, str]:
    # Reuse the distillation pipeline's endpoint and credential resolution.
    sys.path.insert(0, str(ROOT / "trainer" / "distill"))
    try:
        from common import settings
        return settings()
    except (ImportError, ValueError):
        base = os.environ.get("KHOAI_LLM_BASE_URL", "").rstrip("/")
        model = os.environ.get("KHOAI_LLM_MODEL", "")
        key = os.environ.get("KHOAI_LLM_API_KEY", "")
        if not base or not model or urlparse(base).scheme not in {"http", "https"}:
            raise ValueError("configure the distillation client or KHOAI_LLM_BASE_URL and KHOAI_LLM_MODEL")
        return (base if base.endswith("/chat/completions") else base + "/chat/completions", key, model)


def request_llm(system: str, user: str) -> dict:
    url, key, model = connection_settings()
    payload = json.dumps({"model": model, "messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": user}],
                          "temperature": .9, "response_format": {"type": "json_object"}}).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    last_error = None
    for attempt in range(4):
        try:
            with request.urlopen(request.Request(url, payload, headers), timeout=90) as response:
                envelope = json.load(response)
            content = envelope["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ValueError("API response content is not an object")
            return parsed
        except (error.HTTPError, error.URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    # Do not include response bodies, request headers, or credentials in errors.
    raise RuntimeError(f"LLM request failed after four attempts ({type(last_error).__name__})")


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_query(item: object, *, kinds: set[str], slots: set[str], tool: str | None,
                   graph_tools: set[str], seen: set[str], openings: set[tuple[str, str]],
                   error_text: str | None = None, template: str | None = None) -> str | None:
    if not isinstance(item, dict) or not {"lang", "kind", "text"} <= item.keys():
        return "schema"
    lang, kind, text = item["lang"], item["kind"], item["text"]
    if lang not in ("vi", "en", "mix") or kind not in kinds or not isinstance(text, str):
        return "schema"
    if not text.strip() or text != unicodedata.normalize("NFC", text) or "\n" in text:
        return "text"
    placeholders = PLACEHOLDER.findall(text)
    allowed = slots | ({"error"} if kind == "error" else set())
    if set(placeholders) - allowed or text.count("{") != len(placeholders) or text.count("}") != len(placeholders):
        return "placeholder"
    if kind == "error" and (placeholders.count("error") != 1 or not error_text):
        return "error_placeholder"
    if kind != "error" and "error" in placeholders:
        return "error_placeholder"
    if any(syntax in text for syntax in SHELL_SYNTAX) or CLI_FLAG.search(text):
        return "shell_syntax"
    if template and normalized(template) in normalized(text):
        return "command_leakage"
    words = text.split()
    if not 2 <= len(words) <= 20 or (kind == "terse" and len(words) > 4):
        return "length"
    without_slots = PLACEHOLDER.sub("", text)
    lower = without_slots.casefold()
    if kind == "agnostic":
        banned = ECOSYSTEM_TOOLS | ({tool.casefold()} if tool else set())
        if any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lower) for name in banned):
            return "agnostic_tool_leakage"
    if kind == "missing_tool" and any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lower) for name in graph_tools):
        return "graph_tool_leakage"
    has_diacritic = strip_diacritics(without_slots) != without_slots
    if lang == "vi" and len(words) > 3 and not has_diacritic:
        return "language"
    if lang == "en" and (has_diacritic or set(re.findall(r"\b\w+\b", lower)) & VI_STOPWORDS):
        return "language"
    if lang == "mix" and (not has_diacritic or not set(re.findall(r"\b\w+\b", lower)) & ENGLISH_TECH_TERMS):
        return "language"
    key = normalized(text)
    if key in seen:
        return "duplicate"
    opening = (lang, " ".join(normalized(text).split()[:3]))
    if opening in openings:
        return "opening_duplicate"
    seen.add(key)
    openings.add(opening)
    return None


def items_from_response(response: object) -> list:
    if not isinstance(response, dict) or not isinstance(response.get("queries"), list):
        raise ValueError("LLM response must be JSON with a queries array")
    return response["queries"]


def accept_items(responses: list[dict], quotas: dict, *, node_id: str | None,
                 node_ids: list[str] | None, slots: set[str], tool: str | None,
                 graph_tools: set[str], error_text: str | None = None,
                 template: str | None = None,
                 required_slots: set[str] | None = None) -> tuple[list[dict], list[dict], Counter]:
    accepted, rejected = [], []
    actual = Counter()
    direct_without_required = Counter()
    seen, openings = set(), set()
    for response in responses:
        try:
            items = items_from_response(response)
        except ValueError:
            rejected.append({"node_id": node_id, "node_ids": node_ids,
                             "item": response, "reason": "invalid_json"})
            continue
        for item in items:
            reason = validate_query(item, kinds=set(quotas), slots=slots, tool=tool,
                                    graph_tools=graph_tools, seen=seen, openings=openings,
                                    error_text=error_text, template=template)
            if reason is None:
                key = (item["kind"], item["lang"])
                if actual[key] >= quotas[item["kind"]][item["lang"]]:
                    reason = "quota_full"
                elif (item["kind"] == "direct" and required_slots
                      and not required_slots <= set(PLACEHOLDER.findall(item["text"]))
                      and direct_without_required[item["lang"]] >= math.floor(.4 * quotas["direct"][item["lang"]])):
                    reason = "direct_required_slot_share"
                else:
                    row = {"node_id": node_id, "node_ids": node_ids, "lang": item["lang"],
                           "kind": item["kind"], "text": item["text"],
                           "error_text": error_text if item["kind"] == "error" else None}
                    accepted.append(row)
                    actual[key] += 1
                    if item["kind"] == "direct" and required_slots and not required_slots <= set(PLACEHOLDER.findall(item["text"])):
                        direct_without_required[item["lang"]] += 1
            if reason is not None:
                rejected.append({"node_id": node_id, "node_ids": node_ids,
                                 "item": item, "reason": reason})
    return accepted, rejected, actual


def missing_quotas(quotas: dict, actual: Counter) -> dict:
    return {kind: {lang: expected - actual[kind, lang] for lang, expected in languages.items()
                   if expected > actual[kind, lang]}
            for kind, languages in quotas.items()
            if any(expected > actual[kind, lang] for lang, expected in languages.items())}


def weak_languages(quotas: dict, actual: Counter) -> list[str]:
    languages = {lang for values in quotas.values() for lang in values}
    return sorted(lang for lang in languages if
                  sum(actual[kind, lang] for kind in quotas) < math.ceil(.8 * sum(values.get(lang, 0) for values in quotas.values())))


def cached_node(node: dict, prompt: str, quotas: dict, client, cache_dir: Path,
                neighbours: list[dict], graph_tools: set[str]) -> tuple[list[dict], list[dict], list[str]]:
    path = cache_dir / f"{node['id']}.json"
    fingerprint = hashlib.sha256(prompt.encode()).hexdigest()
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == fingerprint and isinstance(saved.get("responses"), list):
            responses = saved["responses"]
        else:
            responses = [client(SYSTEM_PROMPT, prompt)]
    else:
        responses = [client(SYSTEM_PROMPT, prompt)]
    slots = {slot["name"] for slot in node["slots"]}
    required_slots = {slot["name"] for slot in node["slots"] if slot["required"]}
    accepted, rejected, actual = accept_items(responses, quotas, node_id=node["id"], node_ids=None,
                                               slots=slots, tool=node["tool"], graph_tools=graph_tools,
                                               template=node["template"], required_slots=required_slots)
    if len(responses) == 1 and weak_languages(quotas, actual):
        topup = missing_quotas(quotas, actual)
        topup_prompt = prompt_for_node(node, neighbours, topup)
        responses.append(client(SYSTEM_PROMPT, topup_prompt))
        accepted, rejected, actual = accept_items(responses, quotas, node_id=node["id"], node_ids=None,
                                                   slots=slots, tool=node["tool"], graph_tools=graph_tools,
                                                   template=node["template"], required_slots=required_slots)
    write_json_atomic(path, {"fingerprint": fingerprint, "responses": responses})
    return accepted, rejected, weak_languages(quotas, actual)


def request_cached(key: str, prompt: str, client, cache_dir: Path) -> dict:
    path = cache_dir / f"{key}.json"
    fingerprint = hashlib.sha256(prompt.encode()).hexdigest()
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == fingerprint:
            return saved["response"]
    response = client(SYSTEM_PROMPT, prompt)
    write_json_atomic(path, {"fingerprint": fingerprint, "response": response})
    return response


def round_counts(total: int, shares: dict[str, float]) -> dict[str, int]:
    raw = {key: total * share / sum(shares.values()) for key, share in shares.items()}
    answer = {key: int(value) for key, value in raw.items()}
    for key in sorted(raw, key=lambda key: (raw[key] - answer[key], key), reverse=True)[:total - sum(answer.values())]:
        answer[key] += 1
    return answer


def build_global_tasks(graph_tools: set[str]) -> list[tuple[str, dict, str]]:
    tasks = []
    for kind, total in GLOBAL_QUOTAS.items():
        tokens = [lang for lang, count in round_counts(total, GLOBAL_LANG_SHARE).items() for _ in range(count)]
        for index, start in enumerate(range(0, len(tokens), 25)):
            allocation = dict(Counter(tokens[start:start + 25]))
            tasks.append((f"global-{kind}-{index:02d}", allocation,
                          prompt_for_global(kind, allocation, graph_tools, index)))
    return tasks


def accept_global(responses: list[tuple[str, dict, dict]], graph_tools: set[str],
                  initial: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    accepted, rejected = list(initial or []), []
    seen = {normalized(row["text"]) for row in accepted}
    openings = {(row["lang"], " ".join(normalized(row["text"]).split()[:3])) for row in accepted}
    for key, quotas, response in responses:
        kind = key.split("-")[1]
        actual = Counter()
        try:
            items = items_from_response(response)
        except ValueError:
            rejected.append({"scope": key, "item": response, "reason": "invalid_json"})
            continue
        for item in items:
            reason = validate_query(item, kinds={kind}, slots=set(), tool=None,
                                    graph_tools=graph_tools, seen=seen, openings=openings)
            if reason is None:
                lang = item["lang"]
                if actual[lang] >= quotas.get(lang, 0):
                    reason = "quota_full"
                else:
                    accepted.append({"lang": lang, "kind": kind, "text": item["text"]})
                    actual[lang] += 1
            if reason:
                rejected.append({"scope": key, "item": item, "reason": reason})
    return accepted, rejected


def review_sample(rows: list[dict], nodes: dict, count: int, rng: random.Random) -> str:
    groups = defaultdict(list)
    for row in rows:
        groups[row["lang"], row["kind"]].append(row)
    for values in groups.values():
        rng.shuffle(values)
    order = deque(sorted(groups))
    sample = []
    while order and len(sample) < count:
        key = order.popleft()
        if groups[key]:
            sample.append(groups[key].pop())
        if groups[key]:
            order.append(key)
    output = ["| node_id | lang | kind | text | template |",
              "| --- | --- | --- | --- | --- |"]
    for row in sample:
        ids = row["node_ids"] or [row["node_id"]]
        template = "; ".join(nodes[nid]["template"] for nid in ids)
        fields = (row["node_id"] or ",".join(ids), row["lang"], row["kind"], row["text"], template)
        output.append("| " + " | ".join(str(field).replace("|", "\\|").replace("\n", " ") for field in fields) + " |")
    return "\n".join(output) + "\n"


def report(rows: list[dict], global_rows: list[dict], rejected: list[dict],
           weak: list[dict], skipped_edges: list[dict], nodes: dict) -> dict:
    per_node = Counter(row["node_id"] for row in rows if row["node_id"] is not None)
    grams = defaultdict(list)
    first = defaultdict(Counter)
    for row in rows + global_rows:
        words = row["text"].split()
        grams[row["lang"]].extend(zip(words, words[1:], words[2:]))
        if words:
            first[row["lang"]][normalized(words[0])] += 1
    by_lang = Counter(row["lang"] for row in rows + global_rows)
    first_share = {lang: max(first[lang].values()) / count for lang, count in by_lang.items() if count}
    distribution = [per_node[nid] for nid in nodes]
    return {
        "accepted": len(rows), "ood_accepted": len(global_rows),
        "by_lang": dict(by_lang), "by_kind": dict(Counter(row["kind"] for row in rows + global_rows)),
        "per_node_accepted": {"min": min(distribution) if distribution else 0,
                              "median": statistics.median(distribution) if distribution else 0,
                              "max": max(distribution) if distribution else 0},
        "rejected_by_reason": dict(Counter(row["reason"] for row in rejected)),
        "weak_nodes": weak, "skipped_fixes_error_edges": skipped_edges,
        "distinct_word_3gram_ratio": {lang: len(set(values)) / len(values) if values else 0
                                       for lang, values in grams.items()},
        "most_common_first_word_share": first_share,
        "first_word_over_20_percent": sorted(lang for lang, value in first_share.items() if value > .20),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args, client=request_llm) -> dict | None:
    nodes, edges = load_graph(args.graph)
    selected = sorted(nodes)
    if args.nodes:
        requested = set(part.strip() for part in args.nodes.split(",") if part.strip())
        missing = requested - nodes.keys()
        if missing:
            raise ValueError("unknown node IDs: " + ", ".join(sorted(missing)))
        selected = sorted(requested)
    if args.limit_nodes is not None:
        if args.limit_nodes < 1:
            raise ValueError("--limit-nodes must be positive")
        selected = selected[:args.limit_nodes]
    if not selected:
        raise ValueError("no nodes selected")
    unsafe_ids = [nid for nid in selected if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", nid) is None]
    if unsafe_ids:
        raise ValueError("node IDs cannot be used as cache filenames: " + ", ".join(unsafe_ids))
    components, neighbours = alternative_components(nodes, edges)
    plans = [(nid, quotas_for(nodes[nid]), prompt_for_node(nodes[nid],
              [nodes[other] for other in neighbours[nid]], quotas_for(nodes[nid]))) for nid in selected]
    if args.dry_run:
        print("SYSTEM:\n" + SYSTEM_PROMPT + "\nUSER:\n" + plans[0][2])
        return None
    graph_tools = {node["tool"].casefold() for node in nodes.values()}
    cache_dir = args.out_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    accepted, rejected, weak = [], [], []

    def process(plan):
        nid, quotas, prompt = plan
        return cached_node(nodes[nid], prompt, quotas, client, cache_dir,
                           [nodes[other] for other in neighbours[nid]], graph_tools)

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for nid, result in zip(selected, executor.map(process, plans)):
            valid, invalid, short = result
            accepted.extend(valid)
            rejected.extend(invalid)
            if short:
                weak.append({"node_id": nid, "languages": short})

    selected_set = set(selected)
    vague_tasks = []
    for component in components:
        if not set(component) <= selected_set:
            continue
        common_slots = set.intersection(*({slot["name"] for slot in nodes[nid]["slots"]} for nid in component))
        key = "vague-" + hashlib.sha256(",".join(component).encode()).hexdigest()[:16]
        vague_tasks.append((key, component, common_slots,
                            prompt_for_vague([nodes[nid] for nid in component], common_slots)))
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        vague_responses = list(executor.map(lambda task: request_cached(task[0], task[3], client, cache_dir), vague_tasks))
    for (key, component, slots, prompt), response in zip(vague_tasks, vague_responses):
        valid, invalid, actual = accept_items([response], VAGUE_QUOTAS, node_id=None,
                                               node_ids=component, slots=slots, tool=None,
                                               graph_tools=graph_tools)
        accepted.extend(valid)
        rejected.extend(invalid)
        if weak_languages(VAGUE_QUOTAS, actual):
            weak.append({"node_ids": component, "languages": weak_languages(VAGUE_QUOTAS, actual)})

    skipped_edges = []
    error_tasks = []
    for edge in edges:
        if edge["edge_type"] != "fixes_error" or edge["source"] not in selected_set:
            continue
        fixing, broken = nodes[edge["source"]], nodes[edge["target"]]
        error_text = ERROR_TEXT_BY_FIX_ID.get(fixing["id"])
        if not error_text:
            skipped_edges.append({"source": fixing["id"], "target": broken["id"]})
            continue
        prompt = prompt_for_error(fixing, broken, error_text)
        key = "error-" + hashlib.sha256((fixing["id"] + "->" + broken["id"]).encode()).hexdigest()[:16]
        error_tasks.append((key, fixing, broken, error_text, prompt))
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        error_responses = list(executor.map(lambda task: request_cached(task[0], task[4], client, cache_dir), error_tasks))
    for (key, fixing, broken, error_text, prompt), response in zip(error_tasks, error_responses):
        valid, invalid, actual = accept_items([response], ERROR_QUOTAS, node_id=fixing["id"],
                                               node_ids=None, slots={slot["name"] for slot in fixing["slots"]},
                                               tool=fixing["tool"], graph_tools=graph_tools,
                                               error_text=error_text)
        accepted.extend(valid)
        rejected.extend(invalid)
        if weak_languages(ERROR_QUOTAS, actual):
            weak.append({"node_id": fixing["id"], "kind": "error", "languages": weak_languages(ERROR_QUOTAS, actual)})

    global_tasks = build_global_tasks(graph_tools)
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        global_responses = list(executor.map(lambda task: request_cached(task[0], task[2], client, cache_dir), global_tasks))
    global_rows, global_rejected = accept_global(
        [(task[0], task[1], response) for task, response in zip(global_tasks, global_responses)], graph_tools)
    rejected.extend(global_rejected)
    expected_global = {(kind, lang): count for kind, total in GLOBAL_QUOTAS.items()
                       for lang, count in round_counts(total, GLOBAL_LANG_SHARE).items()}
    for attempt in range(1, 5):
        actual_global = Counter((row["kind"], row["lang"]) for row in global_rows)
        missing = {(kind, lang): count - actual_global[kind, lang]
                   for (kind, lang), count in expected_global.items() if actual_global[kind, lang] < count}
        if not missing:
            break
        if attempt == 4:
            raise ValueError(f"global seed quotas remain short after top-ups: {missing}")
        topup_tasks = []
        for kind in GLOBAL_QUOTAS:
            languages = [lang for lang in GLOBAL_LANG_SHARE for _ in range(missing.get((kind, lang), 0))]
            for index, start in enumerate(range(0, len(languages), 25)):
                allocation = dict(Counter(languages[start:start + 25]))
                batch_index = 100 * attempt + index
                topup_tasks.append((f"global-{kind}-topup-{batch_index}", allocation,
                                    prompt_for_global(kind, allocation, graph_tools, batch_index)))
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            responses = list(executor.map(lambda task: request_cached(task[0], task[2], client, cache_dir), topup_tasks))
        global_rows, topup_rejected = accept_global(
            [(task[0], task[1], response) for task, response in zip(topup_tasks, responses)],
            graph_tools, global_rows)
        rejected.extend(topup_rejected)
    unique_rows = []
    seen_text = set()
    for row in accepted:
        key = normalized(row["text"])
        if key in seen_text:
            rejected.append({"node_id": row["node_id"], "node_ids": row["node_ids"],
                             "item": row, "reason": "duplicate_global"})
        else:
            seen_text.add(key)
            unique_rows.append(row)
    accepted = unique_rows
    rng = random.Random(args.seed)
    sample = review_sample(accepted, nodes, 150, rng)
    write_jsonl(args.out_dir / "queries.jsonl", accepted)
    write_jsonl(args.out_dir / "ood.jsonl", global_rows)
    write_jsonl(args.out_dir / "rejected.jsonl", rejected)
    (args.out_dir / "review_sample.md").write_text(sample, encoding="utf-8")
    summary = report(accepted, global_rows, rejected, weak, skipped_edges,
                     {nid: nodes[nid] for nid in selected})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None, client=request_llm) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/graph.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/seeds"))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit-nodes", type=int)
    parser.add_argument("--nodes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        run(args, client)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

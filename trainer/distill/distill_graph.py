#!/usr/bin/env python3
"""Turn raw seed items into the JSON graph accepted by graph_tool.py."""

import argparse
import json
import math
from pathlib import Path
import re

from common import ROOT, chat_json, nonempty, read_json, write_json_atomic

# Customize these two prompts for the domain of your downstream application.
# Keep the requested JSON keys: graph_tool.py compiles this exact node/edge shape.
SYSTEM_PROMPT = """You extract a directed knowledge graph from one seed item.
Return only a JSON object with nodes and edges arrays. Each node has string
id, tool, label, command, summary, template and string arrays tags and slots.
Use {name} placeholders in template for dynamic arguments, and list each name
once in slots. For static commands, copy command to template and use [].
Summaries are concise Vietnamese with diacritics. Each edge has string source,
target, and edge_type
(next_step, fixes_error, alternative, or requires) plus a weight from 0.5 to 1.0.
Use existing node IDs to connect facts when appropriate. Do not invent unsupported facts."""
SLOT_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_-]*)\}")
SLOT_NAME_RE = re.compile(r"[a-z][a-z0-9_]*\Z")
NODE_FIELDS = frozenset(("id", "tool", "label", "command", "summary", "tags", "template", "slots"))
USER_PROMPT_TEMPLATE = """Seed item:
{seed}

Existing node IDs that may be linked:
{existing_ids}

Return only {{"nodes": [...], "edges": [...]}}."""


def seed_id(seed: dict) -> str:
    for key in ("seed_id", "id", "node_id"):
        if key in seed:
            return nonempty(seed[key], key)
    raise ValueError("each seed needs seed_id, id, or node_id")


def load_seeds(path: Path) -> list[dict]:
    data = read_json(path)
    if isinstance(data, dict):
        data = data.get("seeds", data.get("nodes"))
    if not isinstance(data, list):
        raise ValueError("seed file must be a list or an object with seeds or nodes")
    seen = set()
    for seed in data:
        if not isinstance(seed, dict):
            raise ValueError("each seed must be a JSON object")
        identifier = seed_id(seed)
        if identifier in seen:
            raise ValueError(f"duplicate seed ID: {identifier}")
        seen.add(identifier)
    return data


def validate_graph(data: dict) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("nodes"), list) or not isinstance(data.get("edges"), list):
        raise ValueError("graph must contain nodes and edges arrays")
    nodes = []
    ids = set()
    for raw in data["nodes"]:
        if not isinstance(raw, dict):
            raise ValueError("graph node must be an object")
        if set(raw) != NODE_FIELDS:
            raise ValueError("curated graph nodes must have exactly eight fields")
        node = {key: nonempty(raw.get(key), key) for key in ("id", "tool", "label", "command", "summary", "template")}
        tags = raw.get("tags")
        if not isinstance(tags, list) or not tags or any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError("node tags must be a nonempty array of strings")
        node["tags"] = tags
        slots = raw["slots"]
        if not isinstance(slots, list) or any(not isinstance(slot, str) or
               SLOT_NAME_RE.fullmatch(slot) is None for slot in slots):
            raise ValueError("node slots must be an array of lowercase placeholder names")
        if len(slots) != len(set(slots)) or set(slots) != set(SLOT_RE.findall(node["template"])):
            raise ValueError(f"node {node['id']} template and slots differ")
        node["slots"] = slots
        if node["id"] in ids:
            raise ValueError(f"duplicate node ID: {node['id']}")
        ids.add(node["id"])
        nodes.append(node)
    edges = []
    for raw in data["edges"]:
        if not isinstance(raw, dict):
            raise ValueError("graph edge must be an object")
        edge = {key: nonempty(raw.get(key), key) for key in ("source", "target", "edge_type")}
        if edge["source"] not in ids or edge["target"] not in ids:
            raise ValueError("edge endpoint is absent from nodes")
        if edge["edge_type"] not in ("next_step", "fixes_error", "alternative", "requires"):
            raise ValueError("unsupported edge type")
        weight = raw.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0.5 <= weight <= 1.0:
            raise ValueError("edge weight must be between 0.5 and 1.0")
        edge["weight"] = weight
        edges.append(edge)
    return {"nodes": nodes, "edges": edges}


def merge_graph(existing: dict, generated: dict) -> dict:
    # Validate the combined graph so new edges may refer to either old or new IDs.
    old = validate_graph(existing)
    if not isinstance(generated, dict) or not isinstance(generated.get("nodes"), list) or not isinstance(generated.get("edges"), list):
        raise ValueError("API result must contain nodes and edges arrays")
    nodes = {node["id"]: node for node in old["nodes"]}
    generated_ids = set()
    for raw in generated["nodes"]:
        if not isinstance(raw, dict):
            raise ValueError("API node must be an object")
        node = validate_graph({"nodes": [raw], "edges": []})["nodes"][0]
        if node["id"] in generated_ids:
            raise ValueError(f"API returned duplicate node ID: {node['id']}")
        generated_ids.add(node["id"])
        prior = nodes.get(node["id"])
        if prior is not None and prior != node:
            raise ValueError(f"API node {node['id']} conflicts with an existing node")
        nodes[node["id"]] = node
    if not generated["nodes"]:
        raise ValueError("API result must contain at least one node")
    edges = old["edges"][:]
    known = {(edge["source"], edge["target"], edge["edge_type"]) for edge in edges}
    for edge in generated["edges"]:
        candidate = validate_graph({"nodes": list(nodes.values()), "edges": [edge]})["edges"][0]
        identity = (candidate["source"], candidate["target"], candidate["edge_type"])
        if identity not in known:
            edges.append(candidate)
            known.add(identity)
    return validate_graph({"nodes": list(nodes.values()), "edges": edges})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/seeds.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/graph.json")
    parser.add_argument("--state", type=Path, default=ROOT / "data/raw/.distill_graph_progress.json")
    parser.add_argument("--limit", type=int, help="process at most this many new seeds")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    seeds = load_seeds(args.input)
    output_exists = args.output.exists()
    graph = validate_graph(read_json(args.output)) if output_exists else {"nodes": [], "edges": []}
    state = read_json(args.state) if output_exists and args.state.exists() else {"processed_seed_ids": []}
    if not isinstance(state, dict) or not isinstance(state.get("processed_seed_ids"), list):
        raise ValueError("progress state must contain processed_seed_ids array")
    if not all(isinstance(item, str) and item for item in state["processed_seed_ids"]):
        raise ValueError("processed_seed_ids must contain nonempty strings")
    processed = set(state["processed_seed_ids"])
    count = 0
    for seed in seeds:
        identifier = seed_id(seed)
        if identifier in processed:
            continue
        prompt = USER_PROMPT_TEMPLATE.format(seed=json.dumps(seed, ensure_ascii=False, indent=2),
                                             existing_ids=json.dumps([node["id"] for node in graph["nodes"]]))
        graph = merge_graph(graph, chat_json(SYSTEM_PROMPT, prompt))
        write_json_atomic(args.output, graph)
        processed.add(identifier)
        write_json_atomic(args.state, {"processed_seed_ids": sorted(processed)})
        count += 1
        print(f"distilled graph seed {identifier}")
        if args.limit is not None and count >= args.limit:
            break
    print(f"graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges; {count} new seeds")


if __name__ == "__main__":
    main()

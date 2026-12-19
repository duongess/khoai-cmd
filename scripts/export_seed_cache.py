#!/usr/bin/env python3
"""Validate cached node responses and export seed files without network access."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from gen_seeds import accept_items, load_graph, normalized, quotas_for, write_jsonl


def review_sample(rows: list[dict], nodes: dict, count: int = 30) -> str:
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[nodes[row["node_id"]]["domain"]].append(row)
    # One node per domain first; rotate kind/language choices for a varied sample.
    chosen = []
    pair_counts, lang_counts, kind_counts = Counter(), Counter(), Counter()
    for domain in sorted(by_domain, key=lambda name: (-len(by_domain[name]), name)):
        if len(chosen) == count:
            break
        row = min(by_domain[domain], key=lambda item: (
            pair_counts[item["kind"], item["lang"]],
            lang_counts[item["lang"]], kind_counts[item["kind"]],
            item["node_id"], item["kind"], item["lang"], item["text"]))
        chosen.append(row)
        pair_counts[row["kind"], row["lang"]] += 1
        lang_counts[row["lang"]] += 1
        kind_counts[row["kind"]] += 1
    if len(chosen) < count:
        used_nodes = {row["node_id"] for row in chosen}
        for row in rows:
            if row["node_id"] not in used_nodes:
                chosen.append(row)
                used_nodes.add(row["node_id"])
                if len(chosen) == count:
                    break

    def cell(value: str) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    output = ["| domain | node_id | lang | kind | text | template |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in chosen:
        node = nodes[row["node_id"]]
        output.append("| " + " | ".join(map(cell, (node["domain"], row["node_id"],
            row["lang"], row["kind"], row["text"], node["template"]))) + " |")
    return "\n".join(output) + "\n"


def export(graph: Path, out_dir: Path) -> dict:
    nodes, _ = load_graph(graph)
    cache_dir = out_dir / ".cache"
    files = sorted(cache_dir.glob("*.json"))
    graph_tools = {node["tool"].casefold() for node in nodes.values()}
    accepted, rejected, malformed = [], [], []
    present = set()
    for path in files:
        node_id = path.stem
        if node_id not in nodes:
            malformed.append({"file": path.name, "reason": "unknown_node_id"})
            continue
        present.add(node_id)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            malformed.append({"file": path.name, "reason": type(exc).__name__})
            continue
        if not isinstance(saved, dict) or not isinstance(saved.get("responses"), list):
            malformed.append({"file": path.name, "reason": "invalid_cache_schema"})
            continue
        node = nodes[node_id]
        try:
            valid, invalid, _ = accept_items(
                saved["responses"], quotas_for(node), node_id=node_id, node_ids=None,
                slots={slot["name"] for slot in node["slots"]}, tool=node["tool"],
                graph_tools=graph_tools, template=node["template"],
                required_slots={slot["name"] for slot in node["slots"] if slot["required"]})
        except (KeyError, TypeError, ValueError) as exc:
            malformed.append({"file": path.name, "reason": type(exc).__name__})
            continue
        accepted.extend(valid)
        rejected.extend(invalid)

    # Match the generator's final cross-node duplicate pass.
    unique, seen = [], set()
    for row in accepted:
        key = normalized(row["text"])
        if key in seen:
            rejected.append({"node_id": row["node_id"], "node_ids": None,
                             "item": row, "reason": "duplicate_global"})
        else:
            seen.add(key)
            unique.append(row)

    named = sum(bool(re.search(r"(?<!\w)" + re.escape(nodes[row["node_id"]]["tool"]) + r"(?!\w)",
                               row["text"], re.IGNORECASE)) for row in unique)
    hidden_share = 1 - named / len(unique) if unique else None
    write_jsonl(out_dir / "queries.jsonl", unique)
    write_jsonl(out_dir / "rejected.jsonl", rejected)
    (out_dir / "review_sample.md").write_text(review_sample(unique, nodes), encoding="utf-8")
    return {
        "cache_files_processed": len(files),
        "valid_queries": len(unique),
        "rejected_queries": len(rejected),
        "rejected_by_reason": dict(sorted(Counter(row["reason"] for row in rejected).items())),
        "missing_node_files": sorted(nodes.keys() - present),
        "malformed_node_files": malformed,
        # This is prompt guidance, not a rejection rule in gen_seeds.py.
        "tool_name_hidden_share": round(hidden_share, 4) if hidden_share is not None else None,
        "tool_name_hidden_target_met": .60 <= hidden_share <= .70 if hidden_share is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/graph.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/seeds"))
    args = parser.parse_args()
    print(json.dumps(export(args.graph, args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

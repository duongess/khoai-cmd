#!/usr/bin/env python3
"""Tune tool-aware BM25F on validation nodes and report held-out retrieval once."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import unicodedata

from eval_retrieval import KS, diagnostics, load_records, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
GIT_QUERY = "Liệt kê các file đang thay đổi trong git"
ALIASES = {"k8s": "kubectl", "kube": "kubectl", "k8": "kubectl",
           "docker compose": "docker-compose", "dc": "docker-compose"}
GRID = (
    (2, 4, 0, 0.3, 0.5),
    (2, 4, 4, 0.3, 0.5),
    (2, 4, 1, 0.3, 0.05), (2, 4, 2, 0.3, 0.1),
    (2, 5, 2, 0.3, 0.1), (3, 4, 2, 0.3, 0.1),
)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def mentioned_tools(query: str, tools: set[str]) -> set[str]:
    padded = " " + fold(query) + " "
    found = {tool for tool in tools if " " + fold(tool) + " " in padded}
    return found | {tool for alias, tool in ALIASES.items()
                    if tool in tools and " " + fold(alias) + " " in padded}


def flags(config: tuple[float, float, float, float, float], seeds: Path | None = None) -> tuple[str, ...]:
    tool, body, seed, mismatch, cap = config
    result = ("--soft", "--w-tool", str(tool), "--w-text", str(body),
              "--w-field-seed", str(seed), "--other-tool-factor", str(mismatch),
              "--seed-cap", str(cap))
    return result + (("--index-seeds", str(seeds), "--seed-mode", "per-seed") if seeds else ())


def score(rows: list[dict], cli: Path, graph: Path, options: tuple[str, ...]) -> list[dict]:
    result = []
    for row, report in zip(rows, diagnostics(rows, cli, graph, options), strict=True):
        selected = report["selected_ids"]
        gold = set(row["gold_ids"])
        result.append({"id": row["id"], "node_id": row["node_id"], "lang": row["lang"],
                       "is_noisy": row["is_noisy"], "kind": row["kind"],
                       "tool_mention": bool(report["mentioned_tools"]),
                       "zero_score": report["gold_bm25"] == 0,
                       **{f"hit@{k}": bool(gold.intersection(selected[:k])) for k in KS}})
    return result


def metrics(rows: list[dict]) -> dict:
    count = len(rows)
    return {"count": count, "zero_score_count": sum(item["zero_score"] for item in rows),
            **{f"recall@{k}": sum(item[f"hit@{k}"] for item in rows) / count if count else 0.0
               for k in KS}}


def grouped(rows: list[dict]) -> dict:
    result = {"overall": metrics(rows)}
    for field in ("tool_mention", "lang", "is_noisy", "kind"):
        buckets = defaultdict(list)
        for row in rows:
            buckets[str(row[field]).lower()].append(row)
        result["by_" + field] = {key: metrics(bucket) for key, bucket in sorted(buckets.items())}
    return result


def hidden_set(nodes: set[str], draw: int) -> set[str]:
    return {node for node in nodes
            if int(hashlib.sha256(f"hidden-v3:{draw}:{node}".encode()).hexdigest(), 16) % 5 == 0}


def write_visible_seeds(source: list[dict], hidden: set[str], path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for seed in source:
            if seed["node_id"] not in hidden:
                stream.write(json.dumps(seed, ensure_ascii=False) + "\n")


def rank_git_status(cli: Path, graph: Path, options: tuple[str, ...]) -> dict:
    command = [str(cli), "--retrieve-only", "--json", "--top-k", "1100", *options,
               str(graph), GIT_QUERY]
    report = json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))
    for rank, candidate in enumerate(report["candidates"], 1):
        if candidate["id"] == "git-status":
            return {"rank": rank, "score": candidate["score"], "reason": candidate["reason"]}
    raise ValueError("git-status is absent from the graph")


def seed_tool_shares(seeds: list[dict], graph_tools: dict[str, str]) -> dict:
    per_lang = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for seed in seeds:
        node, lang = seed["node_id"], seed["lang"]
        named = graph_tools[node] in mentioned_tools(seed["text"], set(graph_tools.values()))
        per_lang[lang][node][0] += named
        per_lang[lang][node][1] += 1
    result = {}
    for lang, nodes in sorted(per_lang.items()):
        fractions = [match / total for match, total in nodes.values()]
        result[lang] = {"nodes": len(nodes), "seeds": sum(total for _, total in nodes.values()),
                        "mention_share_per_node_mean": statistics.mean(fractions),
                        "mention_share_per_node_sd": statistics.pstdev(fractions),
                        "mention_share_micro": sum(match for match, _ in nodes.values()) /
                                               sum(total for _, total in nodes.values())}
    return result


def print_grouped(name: str, data: dict) -> None:
    for group in ("overall", "by_tool_mention", "by_lang", "by_is_noisy", "by_kind"):
        items = {"all": data[group]} if group == "overall" else data[group]
        for key, item in items.items():
            values = " ".join(f"R@{k}={item[f'recall@{k}']:.2%}" for k in KS)
            print(f"{name} {group}/{key} n={item['count']} {values}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/graph.kgraph")
    parser.add_argument("--query-cli", type=Path, default=ROOT / "build/khoai_query")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/retrieval_eval_v3.json")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    cli, graph = args.query_cli.resolve(), args.graph.resolve()
    with graph.open("rb") as stream:
        if struct.unpack("<II", stream.read(8)) != (0x5052474B, 3):
            raise ValueError("evaluation requires a compiled KGRP v3 graph")
    index_seeds = read_jsonl(ROOT / "data/seeds/index_seeds.jsonl")
    eval_seeds = read_jsonl(ROOT / "data/seeds/eval_seeds.jsonl")
    graph_nodes = json.loads((ROOT / "data/graph.json").read_text(encoding="utf-8"))["nodes"]
    graph_tools = {node["id"]: node["tool"] for node in graph_nodes}
    tools = set(graph_tools.values())
    records, provenance, counts = load_records(ROOT / "data/seeds/eval_seeds.jsonl",
                                                ROOT / "data/seeds/index_seeds.jsonl")
    seed_by_id = {row["seed_id"]: row for row in eval_seeds}
    for split in records.values():
        for row in split:
            row["kind"] = seed_by_id[row["seed_id"]]["kind"]
    eval_mention_share = sum(bool(mentioned_tools(seed["text"], tools)) for seed in eval_seeds) / len(eval_seeds)
    val, test = records["val"], records["test_auto"]
    baseline_flags = ("--soft", "--no-seeds")
    baseline_val = score(val, cli, graph, baseline_flags)
    all_nodes = set(graph_tools)
    val_nodes = {row["node_id"] for row in val}
    test_nodes = {row["node_id"] for row in test}
    with tempfile.TemporaryDirectory(prefix="khoai_v3_eval_") as directory:
        temporary = Path(directory)
        validation_draws = []
        for draw in range(5):
            hidden = hidden_set(all_nodes, draw) & val_nodes
            path = temporary / f"val_visible_{draw}.jsonl"
            write_visible_seeds(index_seeds, hidden, path)
            selected = [row for row in val if row["node_id"] in hidden]
            baseline = [item for item in baseline_val if item["node_id"] in hidden]
            validation_draws.append((hidden, path, selected, metrics(baseline)["recall@5"]))
        baseline_hidden = statistics.mean(item[3] for item in validation_draws)
        grid = []
        for config in GRID:
            ordinary = grouped(score(val, cli, graph, flags(config)))
            hidden_recalls = [metrics(score(rows, cli, graph, flags(config, path)))["recall@5"]
                              for _, path, rows, _ in validation_draws]
            hidden_mean = statistics.mean(hidden_recalls)
            grid.append({"config": config, "validation": ordinary,
                         "hidden_recall@5": hidden_recalls, "hidden_mean@5": hidden_mean,
                         "eligible": hidden_mean >= baseline_hidden - 0.03})
        eligible = [item for item in grid if item["eligible"]]
        if not eligible:
            raise RuntimeError("no validation configuration meets the hidden-seed R@5 constraint")
        chosen = max(eligible, key=lambda item: (item["validation"]["overall"]["recall@1"],
                                                 item["validation"]["overall"]["recall@5"],
                                                 -item["config"][2]))
        selected_config = tuple(chosen["config"])
        if args.validation_only:
            for item in grid:
                print(item["config"], item["validation"]["overall"]["recall@1"],
                      item["hidden_mean@5"], item["eligible"])
            print("baseline hidden R@5", baseline_hidden, "selected", selected_config)
            return
        definitions = {"seedless_baseline": baseline_flags,
                       "bm25f_default": flags(GRID[1]),
                       "bm25f_tuned": flags(selected_config)}
        test_results = {name: grouped(score(test, cli, graph, options))
                        for name, options in definitions.items()}
        simulations = []
        for draw in range(5):
            hidden = hidden_set(all_nodes, draw) & test_nodes
            path = temporary / f"test_visible_{draw}.jsonl"
            write_visible_seeds(index_seeds, hidden, path)
            subset = [row for row in test if row["node_id"] in hidden]
            simulations.append({"draw": draw, "nodes": len(hidden),
                                **metrics(score(subset, cli, graph, flags(selected_config, path)))})
    simulation_stats = {f"recall@{k}": {"mean": statistics.mean(item[f"recall@{k}"] for item in simulations),
                                       "sd": statistics.pstdev(item[f"recall@{k}"] for item in simulations)}
                        for k in KS}
    ranks = {name: rank_git_status(cli, graph, options) for name, options in definitions.items()}
    report = {"protocol": {"graph_version": 3, "validation_only_tuning": True,
                           "hidden_draws": 5, "hidden_rule": "SHA256(hidden-v3:draw:node_id) modulo 5 equals zero",
                           "hidden_constraint": "validation mean hidden-seed R@5 >= seedless baseline minus 0.03",
                           "test_scored_after_selection": True},
              "counts": counts, "provenance": provenance,
              "eval_seed_tool_mention_share": eval_mention_share,
              "seed_tool_mention_by_lang": seed_tool_shares(index_seeds + eval_seeds, graph_tools),
              "validation": {"baseline_hidden_mean@5": baseline_hidden, "grid": grid,
                             "selected": chosen},
              "test": test_results, "test_hidden_draws": simulations,
              "test_hidden_mean_sd": simulation_stats, "git_status_ranks": ranks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Eval seed queries mentioning a graph tool: {eval_mention_share:.2%}")
    print(f"Validation hidden-seed R@5 baseline {baseline_hidden:.2%}; selected {selected_config}, "
          f"hidden R@5 {chosen['hidden_mean@5']:.2%}")
    print("Test results (reported once after validation selection):")
    for name, data in test_results.items():
        print_grouped(name, data)
    print("Five-draw hidden-node simulation:", simulation_stats)
    print("git-status ranks:", ranks)
    print("Seed tool-mention share per language:", report["seed_tool_mention_by_lang"])
    print("JSON report:", args.output)


if __name__ == "__main__":
    main()

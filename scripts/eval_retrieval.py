#!/usr/bin/env python3
"""Evaluate fixed soft retrieval and optional seed indexes without loading a model."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10, 20, 50)
SOFT = ("--soft", "--w-domain", "0", "--w-intent", "3",
        "--abs-floor", "2", "--ratio", "0.2")
D = ("--min-score", "0", "--no-domain-filter", "--no-intent-filter")
SEED_WEIGHTS = (0.5, 1.0, 2.0, 4.0)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def record_id_without_seed(row: dict) -> str:
    payload = {key: value for key, value in row.items() if key not in ("id", "seed_id")}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]


def load_records(eval_seeds: Path, index_seeds: Path) -> tuple[dict, dict, dict]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_dataset_70k as builder

    eval_rows, index_rows = read_jsonl(eval_seeds), read_jsonl(index_seeds)
    eval_by_id = {row["seed_id"]: row for row in eval_rows}
    index_ids = {row["seed_id"] for row in index_rows}
    if len(eval_by_id) != len(eval_rows) or len(index_ids) != len(index_rows) or index_ids & eval_by_id.keys():
        raise ValueError("seed manifests contain duplicates or overlapping IDs")
    nodes, edges = builder.load_graph(ROOT / "data/graph.json")
    source = builder.load_seeds(ROOT / "data/seeds/queries.jsonl", nodes)
    generated, _ = builder.generate(nodes, edges, source, 70000, 42)
    records = {}
    provenance_counts = {}
    for split, generated_key in (("train", "train"), ("val", "val"), ("test_auto", "test")):
        actual = read_jsonl(ROOT / "data/processed" / f"{split}.jsonl")
        by_id = {row["id"]: row for row in actual}
        if len(by_id) != len(actual):
            raise ValueError(f"duplicate record IDs in {split}")
        source_by_id = {record_id_without_seed(row): row for row in generated[generated_key]}
        if by_id.keys() != source_by_id.keys():
            raise ValueError(f"{split} does not match deterministic builder provenance")
        selected = []
        index_excluded = 0
        for record_id, row in by_id.items():
            source_row = source_by_id[record_id]
            seed_id = source_row["seed_id"]
            if row["is_noisy"] and (not row.get("clean_query") or
                                    row["clean_query"] != source_row["clean_query"]):
                raise ValueError(f"noisy record has incorrect clean_query provenance: {record_id}")
            if seed_id in index_ids:
                index_excluded += 1
                continue
            if seed_id not in eval_by_id:
                continue
            if not isinstance(row.get("node_id"), str):
                raise ValueError(f"eval seed record has no node_id: {record_id}")
            enriched = dict(row, seed_id=seed_id, split=split)
            seed = eval_by_id[seed_id]
            enriched["gold_ids"] = sorted(set(seed.get("node_ids") or [row["node_id"]])) if row.get("scenario") == "vague" else [row["node_id"]]
            if any(node_id not in nodes for node_id in enriched["gold_ids"]):
                raise ValueError(f"gold ID absent from graph: {record_id}")
            selected.append(enriched)
        records[split] = selected
        provenance_counts[split] = {"source_records": len(actual), "eval_seed_records": len(selected),
                                    "index_seed_records_excluded": index_excluded,
                                    "noisy_eval_seed_records": sum(row["is_noisy"] for row in selected)}
    val_nodes = {row["node_id"] for row in records["val"]}
    test_nodes = {row["node_id"] for row in records["test_auto"]}
    if val_nodes & test_nodes:
        raise ValueError("validation and test node IDs overlap")
    return records, provenance_counts, {"graph_nodes": len(nodes),
                                        "index_seeds": len(index_rows), "eval_seeds": len(eval_rows),
                                        "validation_nodes": len(val_nodes), "test_nodes": len(test_nodes)}


def diagnostics(rows: list[dict], cli: Path, graph: Path, flags: tuple[str, ...] | list[str]):
    if not rows:
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt") as stream:
        for row in rows:
            query = row["query"]
            stream.write(json.dumps({"gold": ",".join(row["gold_ids"]), "query": query},
                                    ensure_ascii=False) + "\n")
        stream.flush()
        command = [str(cli), "--retrieve-only", "--eval-batch-file", stream.name,
                   "--top-k", "50", "--json", *flags, str(graph)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", bufsize=1)
        assert process.stdout is not None
        try:
            for row in rows:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("retrieve-only evaluation batch ended early")
                result = json.loads(line)
                if result["query"] != row["query"] or result["gold_bm25"] < 0:
                    raise ValueError("retrieval result does not match query or gold ID")
                yield result
            if process.stdout.readline():
                raise ValueError("retrieve-only evaluation batch returned extra rows")
        finally:
            process.stdout.close()
            stderr = process.stderr.read() if process.stderr else ""
            if process.wait() != 0:
                raise RuntimeError(f"retrieve-only evaluation failed: {stderr}")


def score_rows(rows: list[dict], cli: Path, graph: Path, flags: tuple[str, ...] | list[str]) -> list[dict]:
    scored = []
    for row, report in zip(rows, diagnostics(rows, cli, graph, flags), strict=True):
        selected = report["selected_ids"]
        gold = set(row["gold_ids"])
        scored.append({"lang": row["lang"], "is_noisy": row["is_noisy"],
                       "scenario": row["scenario"], "node_id": row["node_id"],
                       "zero_score": report["gold_bm25"] == 0,
                       **{f"hit@{k}": bool(gold.intersection(selected[:k])) for k in KS}})
    return scored


def summary(rows: list[dict]) -> dict:
    count = len(rows)
    return {"count": count, "zero_score_count": sum(row["zero_score"] for row in rows),
            **{f"recall@{k}": sum(row[f"hit@{k}"] for row in rows) / count if count else 0.0 for k in KS}}


def grouped(rows: list[dict], field: str) -> dict:
    buckets = defaultdict(list)
    for row in rows:
        buckets[str(row[field]).lower()].append(row)
    return {key: summary(buckets[key]) for key in sorted(buckets)}


def aggregate(rows: list[dict]) -> dict:
    return {"overall": summary(rows), "by_lang": grouped(rows, "lang"),
            "by_is_noisy": grouped(rows, "is_noisy"), "by_scenario": grouped(rows, "scenario")}


def tune_seed_weight(rows: list[dict], cli: Path, graph: Path, index_seeds: Path) -> tuple[float, list[dict]]:
    candidates = []
    for weight in SEED_WEIGHTS:
        flags = (*SOFT, "--index-seeds", str(index_seeds), "--seed-mode", "per-seed", "--w-seed", str(weight))
        metrics = aggregate(score_rows(rows, cli, graph, flags))["overall"]
        candidates.append({"w_seed": weight, "validation": metrics})
    chosen = max(candidates, key=lambda item: (item["validation"]["recall@1"],
                                               item["validation"]["recall@5"], -item["w_seed"]))
    return chosen["w_seed"], candidates


def print_tables(split: str, configs: dict):
    for scope in ("all", "hidden_nodes"):
        for group_key in ("overall", "by_lang", "by_is_noisy", "by_scenario"):
            print(f"\n### {split} / {scope} / {group_key}\n")
            print("| Config | Group | N | Zero score | " + " | ".join(f"R@{k}" for k in KS) + " |")
            print("|---|---|---:|---:|" + "---:|" * len(KS))
            for name, config in configs.items():
                data = config if scope == "all" else config["hidden_nodes"]
                groups = {"all": data["overall"]} if group_key == "overall" else data[group_key]
                for group, metrics in groups.items():
                    print(f"| {name} | {group} | {metrics['count']} | {metrics['zero_score_count']} | " +
                          " | ".join(f"{metrics[f'recall@{k}']:.2%}" for k in KS) + " |")


def render_tables(report: dict) -> str:
    stream = StringIO()
    with redirect_stdout(stream):
        print("# Retrieval evaluation tables\n")
        print("Graph metadata:", report["metadata"])
        print("Seed provenance:", report["provenance"])
        print("Hidden nodes:", report["hidden_nodes"])
        print("Fixed soft defaults:", report["protocol"]["soft_defaults"])
        print("Validation-selected w_seed:", report["tuning"]["w_seed"],
              "grid:", report["tuning"]["grid"])
        for split in ("train", "val", "test_auto"):
            print_tables(split, report["splits"][split]["configs"])
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/graph.kgraph")
    parser.add_argument("--query-cli", type=Path, default=ROOT / "build/khoai_query")
    parser.add_argument("--index-seeds", type=Path, default=ROOT / "data/seeds/index_seeds.jsonl")
    parser.add_argument("--eval-seeds", type=Path, default=ROOT / "data/seeds/eval_seeds.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/retrieval_eval.json")
    args = parser.parse_args()

    records, provenance, counts = load_records(args.eval_seeds, args.index_seeds)
    graph_nodes = json.loads((ROOT / "data/graph.json").read_text(encoding="utf-8"))["nodes"]
    metadata = {"nodes": len(graph_nodes),
                "nonempty_aliases": sum(bool(node.get("aliases")) for node in graph_nodes),
                "nonempty_tags": sum(bool(node.get("tags")) for node in graph_nodes)}
    hidden_nodes = {node["id"] for node in graph_nodes
                    if int(hashlib.sha256(node["id"].encode()).hexdigest(), 16) % 5 == 0}
    index_rows = read_jsonl(args.index_seeds)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".jsonl") as hidden_index:
        for row in index_rows:
            if row["node_id"] not in hidden_nodes:
                hidden_index.write(json.dumps(row, ensure_ascii=False) + "\n")
        hidden_index.flush()

        weight, grid = tune_seed_weight(records["val"], args.query_cli, args.graph, args.index_seeds)
        definitions = {
            "D_metadata_off": (*D, "--no-graph-metadata"),
            "D_metadata_on": D,
            "soft_no_seeds": SOFT,
            "concat": (*SOFT, "--index-seeds", str(args.index_seeds), "--seed-mode", "concat"),
            "per_seed": (*SOFT, "--index-seeds", str(args.index_seeds), "--seed-mode", "per-seed", "--w-seed", str(weight)),
            "soft_no_seeds_metadata_off": (*SOFT, "--no-graph-metadata"),
        }
        report = {"protocol": {
            "soft_defaults": {"w_domain": 0, "w_intent": 3, "abs_floor": 2, "ratio": 0.2},
            "gold_rule": "Every eval-seed record, including negative pairs, uses its query source node_id; vague records accept source seed node_ids; chain records use the primary node_id.",
            "seed_rule": "Reconstruct deterministic builder seed_id for every record; verify noisy clean_query provenance; include only eval_seeds IDs and exclude every index_seeds ID.",
            "hidden_nodes_rule": "SHA256(node_id) modulo 5 equals 0; remove every seed for those nodes from a temporary index for concat and per-seed; score only records from those nodes.",
            "seed_bm25": "Per-seed BM25 uses a separate seed-document corpus; node score is max(original node BM25, w_seed times best seed BM25).",
            "weight_selection": "Maximize validation-node R@1, then R@5; break ties toward smaller w_seed. Soft defaults are fixed."},
            "metadata": metadata, "counts": counts,
            "provenance": provenance,
            "hidden_nodes": {"count": len(hidden_nodes), "index_seeds_removed": sum(row["node_id"] in hidden_nodes for row in index_rows)},
            "tuning": {"w_seed": weight, "source": "val eval-seed records only", "grid": grid},
            "splits": {}}
        for split in ("train", "val", "test_auto"):
            rows = records[split]
            hidden_rows = [row for row in rows if row["node_id"] in hidden_nodes]
            configs = {}
            for name, flags in definitions.items():
                scored = score_rows(rows, args.query_cli, args.graph, flags)
                config = {"flags": list(flags), **aggregate(scored)}
                if name in ("concat", "per_seed"):
                    hidden_flags = tuple(str(hidden_index.name) if item == str(args.index_seeds) else item for item in flags)
                    hidden_scored = score_rows(hidden_rows, args.query_cli, args.graph, hidden_flags)
                else:
                    hidden_scored = [row for row in scored if row["node_id"] in hidden_nodes]
                config["hidden_nodes"] = aggregate(hidden_scored)
                configs[name] = config
            report["splits"][split] = {"count": len(rows), "hidden_node_record_count": len(hidden_rows),
                                       "configs": configs}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tables_path = args.output.with_name("retrieval_eval_tables.md")
        tables = render_tables(report)
        tables_path.write_text(tables, encoding="utf-8")
        report["tables_path"] = str(tables_path)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(tables, end="")
    print("\nJSON report:", args.output)
    print("Tables:", tables_path)


if __name__ == "__main__":
    main()

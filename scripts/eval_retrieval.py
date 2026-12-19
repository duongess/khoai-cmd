#!/usr/bin/env python3
"""Evaluate legacy, pure BM25, and validation-tuned soft graph retrieval."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10, 20, 50)
GRID = [(wd, wi, floor, ratio)
        for wd in (0.0, 3.0) for wi in (0.0, 3.0)
        for floor in (0.0, 2.0) for ratio in (0.0, 0.2)]


def positives(path):
    return [row for line in path.open(encoding="utf-8") if line.strip()
            if (row := json.loads(line)).get("pair_type") == "positive"
            and isinstance(row.get("node_id"), str)
            and row.get("scenario") not in ("ood", "chat")]


def gold(row):
    if row.get("scenario") == "vague" and row.get("node_ids"):
        return set(row["node_ids"])
    return {row["node_id"]}


def diagnostics(rows, cli, graph, flags):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt") as stream:
        for row in rows:
            if "\n" in row["query"]:
                raise ValueError("batch retrieval requires single-line queries")
            stream.write(row["query"] + "\n")
        stream.flush()
        cmd = [str(cli), "--retrieve-only", "--batch-file", stream.name,
               "--top-k", "50", "--json", *flags, str(graph)]
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", bufsize=1)
        assert process.stdout is not None
        try:
            for row in rows:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("retrieve-only batch ended early")
                report = json.loads(line)
                if report["query"] != row["query"]:
                    raise ValueError("retrieve-only batch query mismatch")
                yield report
            if process.stdout.readline():
                raise ValueError("retrieve-only batch returned extra rows")
        finally:
            process.stdout.close()
            stderr = process.stderr.read() if process.stderr else ""
            if process.wait() != 0:
                raise RuntimeError(f"retrieve-only batch failed: {stderr}")


def soft_rank(candidates, gold_ids, parameters):
    wd, wi, floor, ratio = parameters
    scored = [(c["bm25"] + wd * c["domain_match"] + wi * c["intent_match"], c["id"])
              for c in candidates]
    top = max((score for score, _ in scored), default=0.0)
    threshold = max(floor, ratio * top)
    ranked = sorted(scored, key=lambda item: (-item[0], item[1]))
    selected = [node_id for score, node_id in ranked if score >= threshold][:50]
    return selected


def tune(validation_rows, cli, graph):
    counts = {params: [0, 0] for params in GRID}
    for row, report in zip(validation_rows, diagnostics(validation_rows, cli, graph,
            ["--min-score", "0", "--no-domain-filter", "--no-intent-filter"]), strict=True):
        gold_ids = gold(row)
        candidates = report["candidates"]
        for params in GRID:
            selected = soft_rank(candidates, gold_ids, params)
            counts[params][0] += bool(gold_ids.intersection(selected[:1]))
            counts[params][1] += bool(gold_ids.intersection(selected[:5]))
    chosen = max(GRID, key=lambda p: (counts[p][0], counts[p][1], p[2], p[3], -p[0], -p[1]))
    return chosen, [{"w_domain": p[0], "w_intent": p[1], "abs_floor": p[2], "ratio": p[3],
                     "hits@1": counts[p][0], "hits@5": counts[p][1]}
                    for p in GRID]


def provenance(test_rows, eval_seeds):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_dataset_70k as builder
    nodes, edges = builder.load_graph(ROOT / "data/graph.json")
    seeds = builder.load_seeds(ROOT / "data/seeds/queries.jsonl", nodes)
    generated, _ = builder.generate(nodes, edges, seeds, 70000, 42)
    legacy_ids = {}
    for row in generated["test"]:
        payload = {key: value for key, value in row.items() if key not in ("id", "seed_id")}
        old_id = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
        legacy_ids[old_id] = row["seed_id"]
    if any(row["id"] not in legacy_ids for row in test_rows):
        raise ValueError("test_auto does not match deterministic builder provenance")
    hidden_ids = {json.loads(line)["seed_id"] for line in eval_seeds.open(encoding="utf-8")}
    return {row["id"]: legacy_ids[row["id"]] in hidden_ids for row in test_rows}


def summary(rows):
    count = len(rows)
    output = {"count": count, "zero_score_count": sum(row["zero_score"] for row in rows)}
    for k in KS:
        output[f"recall@{k}"] = sum(row[f"hit@{k}"] for row in rows) / count if count else 0.0
    return output


def groups(rows, field):
    buckets = defaultdict(list)
    for row in rows:
        buckets[str(row[field]).lower()].append(row)
    return {key: summary(buckets[key]) for key in sorted(buckets)}


def evaluate(rows, cli, graph, flags, hidden, config_name):
    results = []
    failures = Counter()
    worst = []
    for row, report in zip(rows, diagnostics(rows, cli, graph, flags), strict=True):
        ids = gold(row)
        accepted = [c["id"] for c in report["candidates"] if c["reason"] == "accepted"]
        selected = accepted[:50]
        candidates = [c for c in report["candidates"] if c["id"] in ids]
        if not candidates:
            raise ValueError(f"gold node absent from graph: {ids}")
        zero_score = all(c["bm25"] == 0 for c in candidates)
        result = {"lang": row["lang"], "is_noisy": row["is_noisy"],
                  "scenario": row["scenario"], "hidden_seed": hidden[row["id"]],
                  "zero_score": zero_score}
        for k in KS:
            result[f"hit@{k}"] = bool(ids.intersection(selected[:k]))
        results.append(result)
        if config_name == "A_old" and not result["hit@5"]:
            if zero_score: reason = "score_0"
            else:
                gold_candidate = min(candidates, key=lambda c: (0 if c["reason"] == "accepted" else 1, -c["score"]))
                reason = gold_candidate["reason"]
                if reason == "accepted": reason = "ranked_gt_5"
            failures[reason] += 1
            worst.append({"record_id": row["id"], "query": row["query"],
                          "gold": sorted(ids), "reason": reason,
                          "gold_bm25": max(c["bm25"] for c in candidates),
                          "selected_top5": selected[:5]})
    output = {"flags": flags, "overall": summary(results),
              "by_lang": groups(results, "lang"),
              "by_is_noisy": groups(results, "is_noisy"),
              "by_scenario": groups(results, "scenario")}
    hidden_rows = [result for result in results if result["hidden_seed"]]
    output["hidden_seed"] = {"overall": summary(hidden_rows),
                             "by_lang": groups(hidden_rows, "lang"),
                             "by_is_noisy": groups(hidden_rows, "is_noisy"),
                             "by_scenario": groups(hidden_rows, "scenario")}
    if config_name == "A_old":
        output["failure_counts"] = dict(failures)
        output["worst_misses"] = sorted(worst, key=lambda r: (r["gold_bm25"], r["record_id"]))[:30]
    return output


def print_tables(report):
    for scope in ("all", "hidden_seed"):
        for group_key in ("overall", "by_lang", "by_is_noisy", "by_scenario"):
            print(f"\n{scope} / {group_key}")
            print("| Config | Group | N | Zero BM25 | " + " | ".join(f"R@{k}" for k in KS) + " |")
            print("|---|---|---:|---:|" + "---:|" * len(KS))
            for name, config in report["configs"].items():
                data = config if scope == "all" else config["hidden_seed"]
                groups_to_print = {"all": data["overall"]} if group_key == "overall" else data[group_key]
                for group, metrics in groups_to_print.items():
                    print(f"| {name} | {group} | {metrics['count']} | {metrics['zero_score_count']} | " +
                          " | ".join(f"{metrics[f'recall@{k}']:.2%}" for k in KS) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/test_auto.jsonl")
    parser.add_argument("--validation", type=Path, default=ROOT / "data/processed/val.jsonl")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/graph.kgraph")
    parser.add_argument("--query-cli", type=Path, default=ROOT / "build/khoai_query")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/retrieval_eval.json")
    args = parser.parse_args()
    validation, test = positives(args.validation), positives(args.input)
    val_nodes = {row["node_id"] for row in validation}
    test_nodes = {row["node_id"] for row in test}
    if val_nodes & test_nodes:
        raise ValueError("validation/test node overlap; grid search refused")
    params, grid = tune(validation, args.query_cli, args.graph)
    held = provenance(test, ROOT / "data/seeds/eval_seeds.jsonl")
    old = ["--no-graph-metadata"]
    soft = ["--soft", "--w-domain", str(params[0]), "--w-intent", str(params[1]),
            "--abs-floor", str(params[2]), "--ratio", str(params[3])]
    configs = {
        "A_old": evaluate(test, args.query_cli, args.graph, old, held, "A_old"),
        "D_pure_bm25": evaluate(test, args.query_cli, args.graph,
                                old + ["--min-score", "0", "--no-domain-filter", "--no-intent-filter"],
                                held, "D_pure_bm25"),
        "soft": evaluate(test, args.query_cli, args.graph, soft, held, "soft"),
    }
    report = {"input": str(args.input), "validation": str(args.validation),
              "graph": str(args.graph), "gold_rule": {
                  "ordinary": "node_id", "vague": "any node in node_ids, falling back to node_id",
                  "chain": "first node_id only; later chain_node_ids are not counted"},
              "hidden_seed_rule": "test records whose deterministic source seed_id is in eval_seeds.jsonl; seeds are not indexed",
              "tuning": {"source": str(args.validation), "validation_nodes": len(val_nodes),
                         "test_nodes": len(test_nodes), "node_overlap": 0,
                         "objective": "maximize validation recall@1, then recall@5",
                         "chosen": {"w_domain": params[0], "w_intent": params[1],
                                    "abs_floor": params[2], "ratio": params[3]}, "grid": grid},
              "configs": configs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Validation-tuned soft parameters:", report["tuning"]["chosen"])
    print_tables(report)
    print("\nConfig A failure counts:", configs["A_old"]["failure_counts"])
    print("JSON report:", args.output)


if __name__ == "__main__":
    main()

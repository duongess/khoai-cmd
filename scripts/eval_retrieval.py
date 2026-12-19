#!/usr/bin/env python3
"""Evaluate graph retrieval recall against positive cmd-s test queries."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def positive_records(path: Path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (isinstance(row.get("node_id"), str) and row.get("pair_type") == "positive"
                    and row.get("scenario") not in {"ood", "chat"}):
                if not isinstance(row.get("query"), str) or not row["query"]:
                    raise ValueError(f"{path}:{line_number}: positive record has no query")
                yield row


def summarize(results):
    count = len(results)
    return {
        "count": count,
        "recall@1": sum(item["hit@1"] for item in results) / count if count else 0.0,
        "recall@5": sum(item["hit@5"] for item in results) / count if count else 0.0,
    }


def grouped(results, field):
    groups = defaultdict(list)
    for item in results:
        value = item[field]
        if isinstance(value, bool):
            value = str(value).lower()
        groups[str(value)].append(item)
    return {key: summarize(groups[key]) for key in sorted(groups)}


CONFIGS = {
    "A_default": [],
    "B_min_score_0": ["--min-score", "0"],
    "C_no_intent_filter": ["--min-score", "0", "--no-intent-filter"],
    "D_pure_bm25": ["--min-score", "0", "--no-domain-filter", "--no-intent-filter"],
}


def evaluate(input_path: Path, graph_path: Path, query_cli: Path):
    results = {name: [] for name in CONFIGS}
    min_scores = {}
    misses = []
    failure_counts = {key: 0 for key in ("below_min_score", "domain_filter", "intent_filter",
                                        "ranked_gt_5", "score_0")}
    rank_distribution = {key: 0 for key in ("top1", "top5", "top10", "top20", "top50",
                                            "rank_gt_50", "score_0_or_not_matched")}
    retrieval_env = os.environ.copy()
    retrieval_env.pop("KHOAI_MIN_SCORE", None)
    for row in positive_records(input_path):
        for name, flags in CONFIGS.items():
            command = [str(query_cli), "--retrieve-only", "--top-k", "5", "--json", *flags,
                       str(graph_path), row["query"]]
            process = subprocess.run(command, capture_output=True, text=True, check=False,
                                     env=retrieval_env)
            if process.returncode:
                raise RuntimeError(f"retrieve-only {name} failed for {row['id']}: {process.stderr.strip()}")
            diagnosis = json.loads(process.stdout)
            if diagnosis.get("top_k") != 5:
                raise ValueError("retrieve-only did not return top_k=5")
            if name in min_scores and diagnosis["min_score"] != min_scores[name]:
                raise ValueError(f"retrieve-only min_score changed during {name} evaluation")
            min_scores[name] = diagnosis["min_score"]
            selected = diagnosis["selected_ids"]
            expected = row["node_id"]
            hit1 = expected in selected[:1]
            hit5 = expected in selected[:5]
            results[name].append({
                "hit@1": hit1, "hit@5": hit5, "lang": row["lang"],
                "is_noisy": row["is_noisy"], "scenario": row["scenario"],
            })
            candidate = next((item for item in diagnosis["candidates"] if item["id"] == expected), None)
            if candidate is None:
                raise ValueError(f"target node {expected} is absent from compiled graph")
            if name == "A_default" and not hit5:
                reason = candidate["reason"]
                if candidate["score"] == 0:
                    failure_counts["score_0"] += 1
                elif reason == "accepted":
                    failure_counts["ranked_gt_5"] += 1
                else:
                    failure_counts[reason] += 1
                accepted = [item["id"] for item in diagnosis["candidates"] if item["reason"] == "accepted"]
                misses.append({
                    "record_id": row["id"], "query": row["query"], "node_id": expected,
                    "lang": row["lang"], "is_noisy": row["is_noisy"],
                    "scenario": row["scenario"], "target_score": candidate["score"],
                    "top_score": diagnosis["top_score"], "rejection_reason": reason,
                    "accepted_rank": accepted.index(expected) + 1 if expected in accepted else None,
                    "retrieved_top5": selected,
                })
            if name == "D_pure_bm25":
                if candidate["score"] == 0:
                    rank_distribution["score_0_or_not_matched"] += 1
                else:
                    accepted = [item["id"] for item in diagnosis["candidates"]
                                if item["reason"] == "accepted"]
                    rank = accepted.index(expected) + 1
                    for limit in (1, 5, 10, 20, 50):
                        if rank <= limit:
                            rank_distribution[f"top{limit}"] += 1
                    if rank > 50:
                        rank_distribution["rank_gt_50"] += 1
    misses.sort(key=lambda item: (item["target_score"],
                                   -(item["accepted_rank"] or 0), item["record_id"]))
    configs = {}
    for name, rows in results.items():
        configs[name] = {
            "flags": CONFIGS[name], "min_score": min_scores.get(name),
            "overall": summarize(rows), "by_lang": grouped(rows, "lang"),
            "by_is_noisy": grouped(rows, "is_noisy"),
            "by_scenario": grouped(rows, "scenario"),
        }
    configs["A_default"]["failure_counts"] = failure_counts
    configs["A_default"]["worst_misses"] = misses[:30]
    configs["D_pure_bm25"]["gold_rank_distribution"] = rank_distribution
    return {"input": str(input_path), "graph": str(graph_path), "configs": configs}


def print_tables(report):
    def rate(value):
        return f"{100 * value:.2f}%"

    def table(title, rows):
        print(f"\n{title}")
        print("| Config | Group | Count | Recall@1 | Recall@5 |")
        print("|---|---|---:|---:|---:|")
        for name, group, metrics in rows:
            print(f"| {name} | {group} | {metrics['count']} | "
                  f"{rate(metrics['recall@1'])} | {rate(metrics['recall@5'])} |")

    configs = report["configs"]
    table("Overall", ((name, "all", data["overall"]) for name, data in configs.items()))
    for field in ("by_lang", "by_is_noisy", "by_scenario"):
        table(field, ((name, group, metrics) for name, data in configs.items()
                      for group, metrics in data[field].items()))
    print("\nConfig A failures (mutually exclusive)")
    print("| Reason | Count |")
    print("|---|---:|")
    for reason, count in configs["A_default"]["failure_counts"].items():
        print(f"| {reason} | {count} |")
    print("\nConfig D gold node rank (top buckets are cumulative)")
    print("| Bucket | Count |")
    print("|---|---:|")
    for bucket, count in configs["D_pure_bm25"]["gold_rank_distribution"].items():
        print(f"| {bucket} | {count} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/test_auto.jsonl")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/graph.kgraph")
    parser.add_argument("--query-cli", type=Path, default=ROOT / "build/khoai_query")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/processed/retrieval_eval.json",
                        help="write the JSON report (default: data/processed/retrieval_eval.json)")
    args = parser.parse_args()
    report = evaluate(args.input.resolve(), args.graph.resolve(), args.query_cli.resolve())
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print_tables(report)
    print(f"\nJSON report: {args.output}")


if __name__ == "__main__":
    main()

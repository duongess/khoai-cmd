#!/usr/bin/env python3
"""Evaluate graph retrieval recall against positive cmd-s test queries."""

import argparse
from collections import defaultdict
import json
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


def evaluate(input_path: Path, graph_path: Path, query_cli: Path):
    results = []
    misses = []
    min_score = None
    for row in positive_records(input_path):
        command = [str(query_cli), "--retrieve-only", "--top-k", "5", "--json",
                   str(graph_path), row["query"]]
        process = subprocess.run(command, capture_output=True, text=True, check=False)
        if process.returncode:
            raise RuntimeError(f"retrieve-only failed for {row['id']}: {process.stderr.strip()}")
        diagnosis = json.loads(process.stdout)
        if diagnosis.get("top_k") != 5:
            raise ValueError("retrieve-only did not return top_k=5")
        if min_score is None:
            min_score = diagnosis["min_score"]
        elif diagnosis["min_score"] != min_score:
            raise ValueError("retrieve-only min_score changed during evaluation")
        selected = diagnosis["selected_ids"]
        expected = row["node_id"]
        hit1 = expected in selected[:1]
        hit5 = expected in selected[:5]
        results.append({
            "hit@1": hit1, "hit@5": hit5, "lang": row["lang"],
            "is_noisy": row["is_noisy"], "scenario": row["scenario"],
        })
        if not hit5:
            candidate = next((item for item in diagnosis["candidates"] if item["id"] == expected), None)
            if candidate is None:
                raise ValueError(f"target node {expected} is absent from compiled graph")
            accepted = [item["id"] for item in diagnosis["candidates"] if item["reason"] == "accepted"]
            misses.append({
                "record_id": row["id"], "query": row["query"], "node_id": expected,
                "lang": row["lang"], "is_noisy": row["is_noisy"],
                "scenario": row["scenario"], "target_score": candidate["score"],
                "top_score": diagnosis["top_score"], "rejection_reason": candidate["reason"],
                "accepted_rank": accepted.index(expected) + 1 if expected in accepted else None,
                "retrieved_top5": selected,
            })
    misses.sort(key=lambda item: (item["target_score"],
                                   -(item["accepted_rank"] or 0), item["record_id"]))
    return {
        "input": str(input_path), "graph": str(graph_path), "min_score": min_score,
        "overall": summarize(results),
        "by_lang": grouped(results, "lang"),
        "by_is_noisy": grouped(results, "is_noisy"),
        "by_scenario": grouped(results, "scenario"),
        "worst_misses": misses[:30],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/test_auto.jsonl")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/graph.kgraph")
    parser.add_argument("--query-cli", type=Path, default=ROOT / "build/khoai_query")
    parser.add_argument("--output", type=Path, help="write the JSON report to a file")
    args = parser.parse_args()
    report = evaluate(args.input.resolve(), args.graph.resolve(), args.query_cli.resolve())
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

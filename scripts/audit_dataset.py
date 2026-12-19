#!/usr/bin/env python3
"""Read-only quality audit of the generated graph-query dataset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
import re

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None
from build_dataset_70k import SLOT_VALIDATORS


GENERIC = re.compile(r"[a-z]+\d+\Z")
SUSPICIOUS_SLOT = re.compile(r"(?:^value_|\d$)")
PATTERNS = SLOT_VALIDATORS


class JsonBpeCounter:
    """Count Metaspace BPE tokens when the optional tokenizers wheel is absent."""

    def __init__(self, path: Path):
        model = json.loads(path.read_text(encoding="utf-8"))
        self.merges = {tuple(pair): rank for rank, pair in enumerate(model["model"]["merges"])}
        self.special = {item["content"] for item in model["added_tokens"] if item["special"]}
        self.special.add("<|template|>")
        self.splitter = re.compile("(" + "|".join(re.escape(x) for x in sorted(self.special, key=len, reverse=True)) + ")")

    @lru_cache(maxsize=100_000)
    def piece_count(self, piece: str) -> int:
        parts = list(piece)
        while len(parts) > 1:
            candidates = [(self.merges[(a, b)], i) for i, (a, b) in
                          enumerate(zip(parts, parts[1:])) if (a, b) in self.merges]
            if not candidates:
                break
            _, index = min(candidates)
            parts[index:index + 2] = [parts[index] + parts[index + 1]]
        return len(parts)

    def count(self, value: str) -> int:
        count = 0
        for segment in self.splitter.split(value):
            if not segment:
                continue
            if segment in self.special:
                count += 1
                continue
            processed = ("" if segment.startswith(" ") else "▁") + segment.replace(" ", "▁")
            count += sum(self.piece_count(piece) for piece in re.findall(r"▁[^▁]*|[^▁]+", processed))
        return count


def token_count(tokenizer, value: str) -> int:
    if isinstance(tokenizer, JsonBpeCounter):
        return tokenizer.count(value)
    # The current vocabulary lacks this reserved marker. Count it as one
    # control token, matching the proposed layout after vocabulary rebuild.
    return sum(1 if part == "<|template|>" else len(tokenizer.encode(part).ids)
               for part in re.split(r"(<\|template\|>)", value) if part)


def prompt(row: dict) -> str:
    system = row.get("system") or ""
    context = row.get("context") or ""
    return ((system + "\n" if system else "")
            + ("<|context|>" + context if context else "")
            + "<|template|>" + row["template"]
            + "<|query|>" + row["query"] + "<|response|>")


def percentile(sorted_lengths: list[int], fraction: float) -> int:
    return sorted_lengths[round((len(sorted_lengths) - 1) * fraction)]


def audit(graph_path: Path, data_dir: Path, tokenizer_path: Path,
          max_seq_len: int, seed: int) -> None:
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    template_tools = defaultdict(set)
    for node in nodes.values():
        template_tools[node["template"]].add(node["tool"])
    tokenizer = ((Tokenizer.from_file(str(tokenizer_path)) if Tokenizer else JsonBpeCounter(tokenizer_path))
                 if tokenizer_path.exists() else None)
    print(f"tokenizer: {tokenizer_path if tokenizer else 'unavailable'}; max_seq_len: {max_seq_len}")
    if tokenizer:
        print("lengths use the current vocabulary and count <|template|> as one control token")

    positives = []
    conflicts = defaultdict(set)
    suspicious = []
    suspicious_templates = set()
    all_counts = Counter()
    for split in ("train", "val", "test_auto"):
        counts = Counter()
        lengths = []
        with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                counts["records"] += 1
                node = nodes.get(row.get("node_id"))
                slot_types = {slot["name"]: slot["type"] for slot in node["slots"]} if node else {}
                chain_ids = row.get("chain_node_ids") or []
                if len(chain_ids) > 1 and chain_ids[1] in nodes:
                    slot_types.update({"next_" + slot["name"]: slot["type"]
                                       for slot in nodes[chain_ids[1]]["slots"]})
                bad_generic = bad_type = False
                for name, value in row.get("slots", {}).items():
                    if name in row.get("missing_slots", []):
                        continue
                    kind = slot_types.get(name)
                    if GENERIC.fullmatch(value):
                        bad_generic = True
                    if kind is None or kind not in PATTERNS or re.fullmatch(PATTERNS[kind], value) is None:
                        bad_type = True
                    counts["filled_values"] += 1
                counts["generic_records"] += bad_generic
                counts["invalid_type_records"] += bad_type
                counts["either_records"] += bad_generic or bad_type
                # Inspect placeholder names, not digits in literal command text.
                names = re.findall(r"\{([A-Za-z_]\w*)\}", row["template"])
                if any(SUSPICIOUS_SLOT.search(name) for name in names):
                    counts["suspicious_records"] += 1
                    suspicious_templates.add(row["template"])
                    if len(suspicious) < 20:
                        suspicious.append((split, row["template"]))
                if row.get("pair_type") == "hard_neg":
                    counts["hard_neg"] += 1
                    source_tool = node["tool"] if node else None
                    candidate_tools = template_tools.get(row["template"], set())
                    counts["hard_neg_different_tool"] += bool(source_tool and candidate_tools
                                                          and source_tool not in candidate_tools)
                    counts["hard_neg_unknown_template"] += not bool(candidate_tools)
                if row["target"] == "none":
                    counts["none"] += 1
                if row.get("pair_type") == "positive":
                    positives.append((split, row["template"], row["target"]))
                conflicts[(row["query"], row.get("context"))].add(row["target"])
                if tokenizer:
                    length = token_count(tokenizer, prompt(row)) + token_count(tokenizer, row["target"] + "<|eos|>")
                    lengths.append(length)
                    counts["over_limit"] += length > max_seq_len + 1
        all_counts.update(counts)
        total = counts["records"]
        def share(name: str, denom: int = total) -> str:
            return f"{counts[name]}/{denom} ({counts[name] / denom:.2%})" if denom else "0/0"
        print(f"\n[{split}] records={total} filled_values={counts['filled_values']}")
        print(f"generic records={share('generic_records')}; type-invalid records={share('invalid_type_records')}; either={share('either_records')}")
        print(f"suspicious-slot records={counts['suspicious_records']}; none targets={share('none')}")
        print(f"hard_neg different tool={share('hard_neg_different_tool', counts['hard_neg'])}; unknown template={counts['hard_neg_unknown_template']}")
        if lengths:
            lengths.sort()
            print("tokens min/p50/p90/p95/p99/max=" + "/".join(str(percentile(lengths, p)) for p in (0, .5, .9, .95, .99, 1)))
            print(f"tokens over max_seq_len={share('over_limit')}")

    print(f"\n[all] records={all_counts['records']}; suspicious-slot templates={len(suspicious_templates)}; suspicious-slot records={all_counts['suspicious_records']}")
    print(f"(query, context) pairs with multiple targets={sum(len(targets) > 1 for targets in conflicts.values())}/{len(conflicts)}")
    print("suspicious template examples (up to 20):")
    for split, template in suspicious:
        print(f"  {split}: {template}")
    print("random positive template -> target examples (30):")
    for split, template, target in random.Random(seed).sample(positives, min(30, len(positives))):
        print(f"  {split}: {template} -> {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/graph.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("trainer/tokenizer/khoai_tokenizer.json"))
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    audit(args.graph, args.data_dir, args.tokenizer, args.max_seq_len, args.seed)

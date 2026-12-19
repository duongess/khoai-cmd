"""Evaluate the current cmd-s checkpoint on graph slot-filling JSONL records.

Bucket priority is none, first, eos, template literal, query copy, other.
The first answer token is reported separately even when it copies a template.
"""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import shlex
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from config import KhoaiConfig, MODEL_PATH, PROCESSED_PATH, TOKENIZER_JSON_PATH
from data.prepare_corpus import encode_sft_sample, load_records, prompt_for
from model.architecture import KhoaiLM

PLACEHOLDER = re.compile(r"\{[a-z][a-z0-9_]*\}")
FREQUENCY_BUCKETS = ("0", "1-9", "10-99", ">=100")
CE_BUCKETS = ("none_token", "first_token", "eos", "template_literal", "query_copied", "other")


def frequency_bucket(count: int) -> str:
    return "0" if count == 0 else "1-9" if count < 10 else "10-99" if count < 100 else ">=100"


def literal_spans(record: dict) -> list[tuple[int, int]]:
    """Align template literals to the target, including shell quote normalization."""
    template, target = record["template"], record["assistant"]
    pieces = []
    literal_source = []
    source_at = 0
    for match in PLACEHOLDER.finditer(template):
        literal = template[source_at:match.start()]
        pieces.append(literal)
        literal_source.extend([True] * len(literal))
        name = match.group()[1:-1]
        value = match.group() if name in record.get("missing_slots", []) else record.get("slots", {}).get(name)
        if not isinstance(value, str):
            return []
        pieces.append(value)
        literal_source.extend([False] * len(value))
        source_at = match.end()
    literal = template[source_at:]
    pieces.append(literal)
    literal_source.extend([True] * len(literal))
    filled = "".join(pieces)
    literal_target = [False] * len(target)
    for block in SequenceMatcher(None, filled, target, autojunk=False).get_matching_blocks():
        for i in range(block.size):
            literal_target[block.b + i] = literal_source[block.a + i]
    spans = []
    start = None
    for i, is_literal in enumerate([*literal_target, False]):
        if is_literal and start is None:
            start = i
        elif not is_literal and start is not None:
            spans.append((start, i))
            start = None
    return spans


def token_bucket(record: dict, token_id: int, index: int, eos_id: int,
                 offset: tuple[int, int], spans: list[tuple[int, int]], query_ids: set[int]) -> str:
    if record["assistant"] == "none":
        return "eos" if token_id == eos_id else "none_token"
    if token_id == eos_id:
        return "eos"
    if index == 0:
        return "first_token"
    start, end = offset
    if start < end and any(left <= start and end <= right for left, right in spans):
        return "template_literal"
    if token_id in query_ids:
        return "query_copied"
    return "other"


def finish(stats: dict) -> dict:
    out = {"records": stats["records"], "exact_match": stats["exact"] / stats["records"] if stats["records"] else None}
    out["exact_matches"] = stats["exact"]
    out["distinct_nodes"] = len(stats["nodes"])
    out["distinct_templates"] = len(stats["templates"])
    out["cross_entropy"] = {key: {"tokens": stats["ce"][key][1],
        "mean": stats["ce"][key][0] / stats["ce"][key][1] if stats["ce"][key][1] else None}
        for key in CE_BUCKETS}
    out["template_frequency"] = {key: {"tokens": stats["freq"][key][1],
        "mean_ce": stats["freq"][key][0] / stats["freq"][key][1] if stats["freq"][key][1] else None,
        "distinct_val_token_types": len(stats["types"][key])} for key in FREQUENCY_BUCKETS}
    return out


def new_stats() -> dict:
    return {"records": 0, "exact": 0, "ce": defaultdict(lambda: [0.0, 0]),
            "freq": defaultdict(lambda: [0.0, 0]), "types": defaultdict(set),
            "nodes": set(), "templates": set()}


def add(stats: dict, record: dict, exact: bool, losses: list[float], labels: list[str],
        ids: list[int], train_counts: Counter) -> None:
    stats["records"] += 1
    stats["exact"] += bool(exact)
    stats["nodes"].add(record.get("node_id"))
    stats["templates"].add(record["template"])
    for loss, label, token_id in zip(losses, labels, ids):
        stats["ce"][label][0] += loss
        stats["ce"][label][1] += 1
        if label == "template_literal":
            key = frequency_bucket(train_counts[token_id])
            stats["freq"][key][0] += loss
            stats["freq"][key][1] += 1
            stats["types"][key].add(token_id)


@torch.inference_mode()
def greedy(model: KhoaiLM, prompt_ids: list[int], tokenizer: Tokenizer,
           max_seq_len: int, max_new_tokens: int, expected: str,
           first_token_id: int) -> str:
    eos_id = tokenizer.token_to_id("<|eos|>")
    ids = list(prompt_ids)
    answer = []
    for step in range(min(max_new_tokens, max_seq_len - len(ids))):
        if step == 0:
            token_id = first_token_id
        else:
            logits, _ = model(torch.tensor(ids, dtype=torch.long, device=next(model.parameters()).device))
            token_id = int(logits[0, -1].argmax())
        if token_id == eos_id:
            break
        answer.append(token_id)
        ids.append(token_id)
        # Decoding only appends text, so an impossible prefix cannot become an exact match.
        if not expected.startswith(tokenizer.decode(answer, skip_special_tokens=False)):
            break
    return tokenizer.decode(answer, skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "val_copy", "test_auto"), default="val")
    parser.add_argument("--file", type=Path, help="evaluate an arbitrary graph-record JSONL")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed_v2/baseline.json")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_PATH)
    parser.add_argument("--tokenizer-json", type=Path, default=TOKENIZER_JSON_PATH)
    parser.add_argument("--run-name", default=os.environ.get("RUN_NAME", ""))
    parser.add_argument("--scenario", help="evaluate only records with this scenario")
    parser.add_argument("--limit", type=int, help="evaluate the first N selected records")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("--run-name must be a single directory name")
    checkpoint_dir = args.model_dir / args.run_name if args.run_name else args.model_dir
    checkpoint = checkpoint_dir / "khoai_cmd-s.pt"
    torch.set_num_threads(min(8, torch.get_num_threads()))
    cfg = KhoaiConfig.load_metadata(args.data_dir / "config.json", "cmd-s")
    cfg.validate_vocab_file(args.model_dir / "vocab.bin")
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    if tokenizer.get_vocab_size() != cfg.vocab_size:
        raise ValueError("tokenizer does not match checkpoint profile")
    pad_id, eos_id = tokenizer.token_to_id("<|pad|>"), tokenizer.token_to_id("<|eos|>")
    model = KhoaiLM(cfg).to(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    model.eval()
    train = load_records([args.data_dir / "train.jsonl"])
    train_counts = Counter()
    train_tools = set()
    for record in train:
        train_counts.update(tokenizer.encode(prompt_for(record) + record["assistant"] + "<|eos|>").ids)
        train_tools.add(record["template"].split()[0])
    input_file = args.file or args.data_dir / f"{args.split}.jsonl"
    rows = load_records([input_file])
    if args.scenario:
        rows = [row for row in rows if row.get("scenario") == args.scenario]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("no evaluation records selected")
    overall = new_stats()
    groups = {name: defaultdict(new_stats) for name in
              ("scenario", "pair_type", "tool_presence", "scenario_pair_type", "slot_count", "template_length")}
    for number, record in enumerate(rows, 1):
        x, y = encode_sft_sample(tokenizer, record, cfg.max_seq_len, pad_id)
        width = sum(value != pad_id for value in x)
        supervised = [i for i, value in enumerate(y[:width]) if value != -100]
        logits, _ = model(torch.tensor(x[:width], dtype=torch.long, device=args.device))
        losses = F.cross_entropy(logits[0, supervised].float(),
                                 torch.tensor([y[i] for i in supervised], device=args.device),
                                 reduction="none").tolist()
        answer_encoding = tokenizer.encode(record["assistant"] + "<|eos|>")
        answer_ids = answer_encoding.ids
        if answer_ids != [y[i] for i in supervised]:
            raise ValueError(f"answer alignment failed at row {number}")
        spans = literal_spans(record)
        query_ids = set(tokenizer.encode(record["user"]).ids)
        labels = [token_bucket(record, token_id, i, eos_id, offset, spans, query_ids)
                  for i, (token_id, offset) in enumerate(zip(answer_ids, answer_encoding.offsets))]
        prompt_ids = tokenizer.encode(prompt_for(record)).ids
        first_token_id = int(logits[0, len(prompt_ids) - 1].argmax())
        prediction = greedy(model, prompt_ids, tokenizer, cfg.max_seq_len, args.max_new_tokens,
                            record["assistant"], first_token_id)
        exact = prediction == record["assistant"]
        add(overall, record, exact, losses, labels, answer_ids, train_counts)
        tool_presence = "tool_in_train" if record["template"].split()[0] in train_tools else "tool_not_in_train"
        slot_count = len(set(PLACEHOLDER.findall(record["template"])))
        template_length = len(shlex.split(record["template"]))
        for name, key in (("scenario", record.get("scenario", "unknown")),
                          ("pair_type", record.get("pair_type", "unknown")),
                          ("tool_presence", tool_presence),
                          ("scenario_pair_type", (record.get("scenario", "unknown"), record.get("pair_type", "unknown"))),
                          ("slot_count", str(slot_count)), ("template_length", str(template_length))):
            add(groups[name][key], record, exact, losses, labels, answer_ids, train_counts)
        if number % 100 == 0:
            print(f"evaluated {number}/{len(rows)}", flush=True)
    report = {"split": args.split if not args.file else input_file.stem, "file": str(input_file),
              "records": len(rows), "checkpoint": str(checkpoint),
              "tokenizer": str(args.tokenizer_json), "scenario_filter": args.scenario,
              "limit": args.limit, "bucket_priority": list(CE_BUCKETS),
              "train_token_frequency_basis": "tokenized training prompt plus target plus eos",
              "exact_match_rule": "decoded greedy response equals target exactly; no BOS",
              "overall": finish(overall),
              **{name: {" | ".join(key) if isinstance(key, tuple) else key: finish(value)
                        for key, value in sorted(section.items())}
                 for name, section in groups.items()}}
    report["template_literal_frequency_token_counts"] = {
        bucket: overall["freq"][bucket][1] for bucket in FREQUENCY_BUCKETS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n| Scenario | Pair type | Records | Exact matches | Exact match | "
          + " | ".join(CE_BUCKETS) + " |")
    print("|---|---|---:|---:|---:|" + "---:|" * len(CE_BUCKETS))
    for key, stats in report["scenario_pair_type"].items():
        scenario, pair_type = key.split(" | ", 1)
        losses = [stats["cross_entropy"][bucket] for bucket in CE_BUCKETS]
        cells = [f"{loss['mean']:.3f} ({loss['tokens']})" if loss["mean"] is not None else "— (0)"
                 for loss in losses]
        print(f"| {scenario} | {pair_type} | {stats['records']} | {stats['exact_matches']} | "
              f"{stats['exact_match']:.3%} | " + " | ".join(cells) + " |")
    print("\n| Train token frequency | Template literal token count | Distinct token types | Mean CE |")
    print("|---|---:|---:|---:|")
    for bucket, stats in report["overall"]["template_frequency"].items():
        mean = f"{stats['mean_ce']:.3f}" if stats["mean_ce"] is not None else "—"
        print(f"| {bucket} | {stats['tokens']} | {stats['distinct_val_token_types']} | {mean} |")


if __name__ == "__main__":
    main()

"""Prepare instruction or graph-query JSONL for BPE, pretraining and SFT."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import KhoaiConfig, PROCESSED_PATH, MODEL_PATH, TOKENIZER_JSON_PATH
from emend_reporter import install_excepthook
from tokenizer.train_bpe import train_tokenizer
from tokenizer.export_vocab import export_vocab_to_bin
from data.manifest import write_manifest


GRAPH_PATH = PROCESSED_PATH.parent / "graph.json"


def load_records(paths: list[Path]) -> list[dict]:
    records = []
    graph_templates = None
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            if "query" in record or "target" in record:
                # The generated slot dataset uses nullable context and keeps
                # graph metadata alongside the query and target text.
                values = {
                    "system": record.get("system", ""),
                    "context": "" if record.get("context") is None else record["context"],
                    "user": record.get("query"),
                    "assistant": record.get("target"),
                }
                if not isinstance(record.get("template"), str) or not record["template"]:
                    raise ValueError(f"{path}:{number}: graph record requires nonempty template")
                if (not isinstance(record.get("id"), str)
                        or not (record.get("node_id") is None or isinstance(record["node_id"], str))
                        or not (record.get("chain_node_ids") is None
                                or (isinstance(record["chain_node_ids"], list)
                                    and all(isinstance(node, str) for node in record["chain_node_ids"])))):
                    raise ValueError(f"{path}:{number}: invalid graph record metadata")
                if record.get("chain_node_ids"):
                    if graph_templates is None:
                        graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
                        graph_templates = {node["id"]: node["template"] for node in graph["nodes"]}
                    try:
                        joined = " && ".join(graph_templates[node_id] for node_id in record["chain_node_ids"])
                    except KeyError as exc:
                        raise ValueError(f"{path}:{number}: unknown chain node {exc}") from exc
                    if record["template"] != joined:
                        raise ValueError(f"{path}:{number}: chain template differs from node templates")
            else:
                values = {key: record.get(key, "") for key in ("system", "context", "user", "assistant")}
            if not all(isinstance(value, str) for value in values.values()) or not values["user"] or not values["assistant"]:
                raise ValueError(f"{path}:{number}: expected nonempty user/assistant or query/target strings")
            records.append({**record, **values})
    if not records:
        raise ValueError("no instruction records found")
    return records


def prompt_for(record: dict[str, str]) -> str:
    system = record["system"] + "\n" if record["system"] else ""
    context = "<|context|>" + record["context"] if record["context"] else ""
    template = "<|template|>" + record["template"] if record.get("template") else ""
    return system + context + template + "<|query|>" + record["user"] + "<|response|>"


def encode_sft_sample(tokenizer: Tokenizer, record: dict[str, str], max_seq_len: int,
                      pad_id: int) -> tuple[list[int], list[int]]:
    prompt = tokenizer.encode(prompt_for(record)).ids
    answer = tokenizer.encode(record["assistant"] + "<|eos|>").ids
    if len(prompt) + len(answer) > max_seq_len + 1:
        raise ValueError("instruction exceeds max_seq_len; shorten the record")
    full = prompt + answer
    targets = [-100] * len(prompt) + answer
    x, y = full[:-1], targets[1:]
    x.extend([pad_id] * (max_seq_len - len(x)))
    y.extend([-100] * (max_seq_len - len(y)))
    return x, y


def build_dataset(paths: list[Path], profile: str, keep_tokenizer: bool,
                  preserve_splits: bool = False, data_dir: Path | None = None,
                  model_dir: Path | None = None, tokenizer_json: Path | None = None,
                  jsonl_only: bool = False) -> None:
    data_dir = data_dir or PROCESSED_PATH
    model_dir = model_dir or MODEL_PATH
    tokenizer_json = tokenizer_json or TOKENIZER_JSON_PATH
    config = KhoaiConfig.from_profile(profile)
    if preserve_splits:
        if len(paths) != 2:
            raise ValueError("preserve_splits requires train and validation JSONL paths")
        train_records, val_records = load_records([paths[0]]), load_records([paths[1]])
        records = train_records + val_records
    else:
        records = load_records(paths)
        if len(records) < 2:
            raise ValueError("at least two records are needed for an SFT validation split")
        record_split = max(1, min(len(records) - 1, int(len(records) * 0.9)))
        train_records, val_records = records[:record_split], records[record_split:]
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    corpus = data_dir / "_tokenizer_corpus.txt"
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    graph_text = [value for node in graph["nodes"] for key in
                  ("template", "summary", "summary_vi", "summary_en")
                  if isinstance(value := node.get(key), str) and value]
    corpus.write_text("\n".join([*(prompt_for(r) + r["assistant"] for r in records), *graph_text]),
                      encoding="utf-8")
    if keep_tokenizer and not tokenizer_json.exists():
        raise FileNotFoundError(f"kept tokenizer does not exist: {tokenizer_json}")
    if not keep_tokenizer:
        train_tokenizer([str(corpus)], save_path=str(tokenizer_json),
                        vocab_size=config.vocab_size)
    export_vocab_to_bin(str(tokenizer_json), str(model_dir / "vocab.bin"),
                        expected_vocab_size=config.vocab_size)
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("tokenizer does not match the active profile")
    config.validate_vocab_file(model_dir / "vocab.bin")
    pad_id = tokenizer.token_to_id("<|pad|>")
    if pad_id is None:
        raise ValueError("tokenizer lacks <|pad|>")
    def encode_stream(source: list[dict]) -> list[int]:
        ids = []
        for record in source:
            ids.extend(tokenizer.encode(prompt_for(record) + record["assistant"] + "<|eos|>\n").ids)
        return ids

    if preserve_splits:
        train_ids, val_ids = encode_stream(train_records), encode_stream(val_records)
    else:
        ids = encode_stream(records)
        if len(ids) < 2:
            raise ValueError("corpus is too small")
        split = max(1, min(len(ids) - 1, int(len(ids) * 0.9)))
        train_ids, val_ids = ids[:split], ids[split:]
    np.asarray(train_ids, dtype=np.uint16).tofile(data_dir / "train.bin")
    np.asarray(val_ids, dtype=np.uint16).tofile(data_dir / "val.bin")
    if not jsonl_only:
        sft_x = np.memmap(data_dir / "sft_x.bin", mode="w+", dtype=np.uint16,
                          shape=(len(records), config.max_seq_len))
        sft_y = np.memmap(data_dir / "sft_y.bin", mode="w+", dtype=np.int32,
                          shape=(len(records), config.max_seq_len))
        for index, record in enumerate(records):
            sft_x[index], sft_y[index] = encode_sft_sample(tokenizer, record, config.max_seq_len, pad_id)
        sft_x.flush()
        sft_y.flush()
    config.save_metadata(data_dir / "config.json", profile)
    (data_dir / "sft_splits.json").write_text(
        json.dumps({"train": len(train_records), "val": len(val_records),
                    "total": len(records), "max_seq_len": config.max_seq_len}, indent=2) + "\n",
        encoding="utf-8")
    corpus.unlink(missing_ok=True)
    if all((data_dir / f"{name}.jsonl").exists() for name in ("train", "val", "test_auto", "val_copy")):
        print(f"manifest: {write_manifest(data_dir, model_dir, tokenizer_json)}")
    if preserve_splits:
        print(f"prepared {len(records)} records (train: {len(train_records)}, val: {len(val_records)})")
    else:
        print(f"prepared {len(records)} instruction records")
    print(f"tokens: train {len(train_ids)}, val {len(val_ids)}; SFT samples: {len(records)}")


if __name__ == "__main__":
    install_excepthook()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="instruction JSONL files")
    parser.add_argument("--profile", default="dev", choices=KhoaiConfig.PROFILES)
    parser.add_argument("--keep-tokenizer", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_PATH)
    parser.add_argument("--tokenizer-json", type=Path, default=TOKENIZER_JSON_PATH)
    parser.add_argument("--jsonl-only", action="store_true", help="skip pre-generated SFT arrays")
    parser.add_argument("--preserve-splits", action="store_true",
                        help="use the first input for train.bin and the second for val.bin")
    args = parser.parse_args()
    build_dataset(args.inputs, args.profile, args.keep_tokenizer, args.preserve_splits,
                  args.data_dir, args.model_dir, args.tokenizer_json, args.jsonl_only)

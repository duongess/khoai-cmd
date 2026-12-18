"""Prepare generic instruction/context JSONL for BPE, pretraining and SFT."""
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


def load_records(paths: list[Path]) -> list[dict[str, str]]:
    records = []
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            values = {key: record.get(key, "") for key in ("system", "context", "user", "assistant")}
            if not all(isinstance(value, str) for value in values.values()) or not values["user"] or not values["assistant"]:
                raise ValueError(f"{path}:{number}: expected nonempty user/assistant strings")
            records.append(values)
    if not records:
        raise ValueError("no instruction records found")
    return records


def prompt_for(record: dict[str, str]) -> str:
    system = record["system"] + "\n" if record["system"] else ""
    context = "<|context|>" + record["context"] if record["context"] else ""
    return system + context + "<|query|>" + record["user"] + "<|response|>"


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


def build_dataset(paths: list[Path], profile: str, keep_tokenizer: bool) -> None:
    config = KhoaiConfig.from_profile(profile)
    records = load_records(paths)
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    corpus = PROCESSED_PATH / "_tokenizer_corpus.txt"
    corpus.write_text("\n".join(prompt_for(r) + r["assistant"] for r in records), encoding="utf-8")
    if not keep_tokenizer or not TOKENIZER_JSON_PATH.exists():
        train_tokenizer([str(corpus)], save_path=str(TOKENIZER_JSON_PATH),
                        vocab_size=config.vocab_size)
    export_vocab_to_bin(str(TOKENIZER_JSON_PATH), str(MODEL_PATH / "vocab.bin"),
                        expected_vocab_size=config.vocab_size)
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON_PATH))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("tokenizer does not match the active profile")
    config.validate_vocab_file(MODEL_PATH / "vocab.bin")
    pad_id = tokenizer.token_to_id("<|pad|>")
    if pad_id is None:
        raise ValueError("tokenizer lacks <|pad|>")
    ids = []
    for record in records:
        ids.extend(tokenizer.encode(prompt_for(record) + record["assistant"] + "<|eos|>\n").ids)
    if len(ids) < 2:
        raise ValueError("corpus is too small")
    split = max(1, min(len(ids) - 1, int(len(ids) * 0.9)))
    np.asarray(ids[:split], dtype=np.uint16).tofile(PROCESSED_PATH / "train.bin")
    np.asarray(ids[split:], dtype=np.uint16).tofile(PROCESSED_PATH / "val.bin")
    rows = [encode_sft_sample(tokenizer, record, config.max_seq_len, pad_id) for record in records]
    np.asarray([x for x, _ in rows], dtype=np.uint16).tofile(PROCESSED_PATH / "sft_x.bin")
    np.asarray([y for _, y in rows], dtype=np.int32).tofile(PROCESSED_PATH / "sft_y.bin")
    config.save_metadata(PROCESSED_PATH / "config.json", profile)
    corpus.unlink(missing_ok=True)
    print(f"prepared {len(records)} instruction records")


if __name__ == "__main__":
    install_excepthook()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="instruction JSONL files")
    parser.add_argument("--profile", default="dev", choices=KhoaiConfig.PROFILES)
    parser.add_argument("--keep-tokenizer", action="store_true")
    args = parser.parse_args()
    build_dataset(args.inputs, args.profile, args.keep_tokenizer)

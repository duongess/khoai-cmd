#!/usr/bin/env python3
"""Generate append-only SFT JSONL from graph nodes or seed topics."""

import argparse
import json
import os
from pathlib import Path

from common import ROOT, chat_json, nonempty, read_json

# Customize these prompts for the questions and answers your downstream app needs.
# Keep the response keys user and assistant; prepare_corpus.py requires both.
SYSTEM_PROMPT = """Create one useful training question and a factual answer from
the supplied knowledge. Return only a JSON object with nonempty string user
and assistant fields. Ground the answer in the supplied content. Do not invent
unsupported facts."""
USER_PROMPT_TEMPLATE = """Knowledge item:
{topic}

Return only {{"user": "...", "assistant": "..."}}."""
TRAINING_SYSTEM_PROMPT = "Answer using the supplied context."


def topics_from(path: Path) -> list[tuple[str, dict]]:
    data = read_json(path)
    if isinstance(data, dict):
        data = data.get("nodes", data.get("seeds"))
    if not isinstance(data, list):
        raise ValueError("input must contain graph nodes or seed topics")
    topics = []
    seen = set()
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("each topic must be a JSON object")
        identifier = next((item[key] for key in ("node_id", "seed_id", "id") if key in item), None)
        identifier = nonempty(identifier, "topic ID")
        if identifier in seen:
            raise ValueError(f"duplicate topic ID: {identifier}")
        seen.add(identifier)
        topics.append((identifier, item))
    return topics


def processed_ids(path: Path) -> set[str]:
    """Recover progress from the append-only records, including after a crash."""
    processed = set()
    if not path.exists():
        return processed
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSONL") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: expected an object")
        nonempty(record.get("user"), "user")
        nonempty(record.get("assistant"), "assistant")
        if not isinstance(record.get("system", ""), str) or not isinstance(record.get("context", ""), str):
            raise ValueError(f"{path}:{number}: system and context must be strings")
        context = record.get("context", "")
        if isinstance(context, str) and context.startswith("Source ID: "):
            processed.add(context.split("\n", 1)[0].removeprefix("Source ID: "))
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/graph.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/instructions.jsonl")
    parser.add_argument("--training-system", default=TRAINING_SYSTEM_PROMPT,
                        help="system text stored in each SFT record")
    parser.add_argument("--limit", type=int, help="process at most this many new topics")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    topics = topics_from(args.input)
    processed = processed_ids(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    for identifier, item in topics:
        if identifier in processed:
            continue
        answer = chat_json(SYSTEM_PROMPT, USER_PROMPT_TEMPLATE.format(
            topic=json.dumps(item, ensure_ascii=False, indent=2)))
        user = nonempty(answer.get("user"), "user")
        assistant = nonempty(answer.get("assistant"), "assistant")
        context = f"Source ID: {identifier}\n{item.get('content') or item.get('description') or item.get('label') or item.get('topic') or identifier}"
        record = {"system": args.training_system, "context": context,
                  "user": user, "assistant": assistant}
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        processed.add(identifier)
        count += 1
        print(f"distilled Q&A topic {identifier}")
        if args.limit is not None and count >= args.limit:
            break
    print(f"Q&A: {count} new records in {args.output}")


if __name__ == "__main__":
    main()

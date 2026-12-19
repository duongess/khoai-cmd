#!/usr/bin/env python3
"""Generate copy drills from held-out, train-node CLI template shapes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import shlex
import sys

FIELDS = ("id", "node_id", "seed_id", "chain_node_ids", "query", "context", "template", "target",
          "slots", "missing_slots", "lang", "scenario", "pair_type", "danger", "is_noisy", "clean_query")
LANGS = {"vi": .40, "vi_nodau": .25, "en": .25, "mix": .10}
SLOT = re.compile(r"\{([a-z][a-z0-9_]*)\}")
WORD = re.compile(r"[a-z][a-z0-9_-]{2,}")
KINDS = {"port", "path", "filename", "branch", "container", "user", "int",
         "pattern", "host", "package", "image", "url", "version", "mode",
         "duration", "commit"}


def dataset_builder():
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import build_dataset_70k
    return build_dataset_70k


def quotas(total: int, weights: dict[str, float]) -> dict[str, int]:
    raw = {key: total * weight / sum(weights.values()) for key, weight in weights.items()}
    result = {key: int(value) for key, value in raw.items()}
    for key in sorted(raw, key=lambda key: (raw[key] - result[key], key), reverse=True)[:total - sum(result.values())]:
        result[key] += 1
    return result


def make_pools(nodes: dict, splits: dict[str, str], seed: int) -> dict[str, tuple[str, ...]]:
    """Keep train-node shell words disjoint for optional pool-level checks."""
    words = sorted({word for nid, node in nodes.items() if splits[nid] == "train"
                    for word in WORD.findall(node["template"].lower())
                    if not word.startswith("value_")})
    random.Random(seed ^ 0xC0F1).shuffle(words)
    return {"A": tuple(words[::2]), "B": tuple(words[1::2])}


def frame_pools(nodes: dict, splits: dict[str, str], seed: int) -> dict[str, dict[int, list[dict]]]:
    """Partition real train-node templates by slot count, keeping shapes held out."""
    frames: dict[str, dict[int, list[dict]]] = {"A": defaultdict(list), "B": defaultdict(list)}
    unique = {}
    for nid, node in sorted(nodes.items()):
        if splits[nid] != "train":
            continue
        template, slots = node["template"], node["slots"]
        names = SLOT.findall(template)
        if not 1 <= len(slots) <= 3 or len(names) != len(set(names)):
            continue
        if set(names) != {slot["name"] for slot in slots} or any(slot["type"] not in KINDS for slot in slots):
            continue
        try:
            words = shlex.split(template)
        except ValueError:
            continue
        if not 2 <= len(words) <= 12 or len(template) > 100:
            continue
        unique.setdefault(template, {**node, "tool": words[0]})
    by_count: dict[int, list[dict]] = defaultdict(list)
    for node in unique.values():
        by_count[len(node["slots"])].append(node)
    rng = random.Random(seed ^ 0xF2A9)
    for count, rows in by_count.items():
        rng.shuffle(rows)
        if len(rows) == 1:
            frames["A"][count].extend(rows)
            frames["B"][count].extend(rows)
        else:
            midpoint = len(rows) // 2
            frames["A"][count].extend(rows[:midpoint])
            frames["B"][count].extend(rows[midpoint:])
    return frames


def real_template_sets(nodes: dict) -> list[set[str]]:
    return [set(shlex.split(node["template"])) for node in nodes.values()]


def typed_value(kind: str, serial: int, rng: random.Random) -> str:
    choices = dataset_builder().slot_pool(kind)
    return choices[(serial * 37 + rng.randrange(len(choices))) % len(choices)]


def fill(template: str, values: dict[str, str], missing: list[str]) -> str:
    # Match graph-record rendering: a quoted placeholder supplies its own shell quoting.
    template = re.sub(r"(['\"])\{([a-z][a-z0-9_]*)\}\1",
                      lambda match: "{" + match[2] + "}", template)
    return SLOT.sub(lambda match: "<" + match[1] + ">" if match[1] in missing
                    else shlex.quote(values[match[1]]), template)


def action_words(template: str) -> str:
    words = shlex.split(template)
    return " ".join(word for word in words[1:] if not SLOT.search(word))


def query_for(frame: dict, values: dict[str, str], missing: list[str], lang: str,
              rng: random.Random, reorder: bool) -> str:
    entries = [f"{name} {value}" for name, value in values.items()]
    if reorder and len(entries) > 1:
        entries.reverse()
    elif len(entries) > 1 and rng.randrange(2):
        rng.shuffle(entries)
    lead = {
        "vi": ("Hãy chạy", "Tôi cần dùng", "Giúp tôi chạy"),
        "vi_nodau": ("Hay chay", "Toi can dung", "Giup toi chay"),
        "en": ("Please run", "I need to run", "Use"),
        "mix": ("Giúp tôi run", "Please dùng", "Tôi cần run"),
    }[lang]
    with_word = {"vi": "với", "vi_nodau": "voi", "en": "with", "mix": "with"}[lang]
    action = action_words(frame["template"])
    query = f"{rng.choice(lead)} {frame['tool']} {action}".strip()
    if entries:
        query += f" {with_word} " + ", ".join(entries)
    if missing:
        query += " " + {"vi": "để trống", "vi_nodau": "de trong",
                        "en": "leave missing", "mix": "leave missing"}[lang]
        query += " " + ", ".join(missing)
    return query


def validate_drill(row: dict, seen: set[tuple[str, str]], real_sets: list[set[str]] | None = None,
                   slot_kinds: dict[str, str] | None = None) -> None:
    if tuple(row) != FIELDS or row["node_id"] != "synthetic-copy" or row["scenario"] != "copy_drill":
        raise ValueError("invalid copy drill schema")
    template = row["template"]
    try:
        words = shlex.split(template)
        target_words = shlex.split(row["target"]) if row["target"] != "none" else []
    except ValueError as exc:
        raise ValueError("copy drill is not shlex-parsable") from exc
    if not 2 <= len(words) <= 12 or (row["query"], template) in seen or not words[0]:
        raise ValueError("copy drill template length or uniqueness gate failed")
    slot_names = SLOT.findall(template)
    if not 1 <= len(set(slot_names)) <= 3 or len(slot_names) != len(set(slot_names)):
        raise ValueError("invalid copy drill placeholders")
    if row["pair_type"] == "positive":
        if (set(row["slots"]) | set(row["missing_slots"])) != set(slot_names):
            raise ValueError("copy drill slots do not match template")
        if set(row["slots"]) & set(row["missing_slots"]):
            raise ValueError("copy drill slot both filled and missing")
        if row["target"] != fill(template, row["slots"], row["missing_slots"]):
            raise ValueError("copy drill target does not fill template")
        if any(value not in row["query"] or value not in " ".join(target_words)
               for value in row["slots"].values()):
            raise ValueError("copy drill value is not verbatim in query and target")
        if slot_kinds is not None:
            if any(not dataset_builder().valid_slot_value(slot_kinds[name], value)
                   for name, value in row["slots"].items()):
                raise ValueError("copy drill value has invalid type")
    elif row["pair_type"] in ("hard_neg", "easy_neg"):
        if row["target"] != "none" or row["slots"] or row["missing_slots"]:
            raise ValueError("negative copy drill must target none")
        if row["pair_type"] == "easy_neg" and words[0] in row["query"].split():
            raise ValueError("easy negative names the template tool")
        if row["pair_type"] == "hard_neg" and words[0] not in row["query"].split():
            raise ValueError("hard negative omits the template tool")
    else:
        raise ValueError("invalid copy drill pair type")


def generate_drills(count: int, pool_name: str, nodes: dict, splits: dict[str, str],
                    seed: int, seen_templates: set[str] | None = None) -> list[dict]:
    if count < 0 or pool_name not in ("A", "B"):
        raise ValueError("invalid copy drill count or pool")
    rng = random.Random(seed ^ (0xA11 if pool_name == "A" else 0xB22))
    frames = frame_pools(nodes, splits, seed)[pool_name]
    if not any(frames.values()):
        raise ValueError("no eligible train-node CLI frames for copy drills")
    all_frames = [node for group in frames.values() for node in group]
    by_tool: dict[str, list[dict]] = defaultdict(list)
    for node in all_frames:
        by_tool[node["tool"]].append(node)
    positive = round(count * .70)
    missing_left = round(positive * .20)
    types = ["positive"] * positive + ["hard_neg"] * round((count - positive) * 2 / 3)
    types += ["easy_neg"] * (count - len(types))
    rng.shuffle(types)
    langs = [lang for lang, amount in quotas(count, LANGS).items() for _ in range(amount)]
    rng.shuffle(langs)
    seen: set[tuple[str, str]] = set()
    rows = []
    for serial, (pair_type, lang) in enumerate(zip(types, langs)):
        available = [n for n in (1, 2, 3) if frames[n]]
        weights = {1: 45, 2: 40, 3: 15}
        slot_count = rng.choices(available, weights=[weights[n] for n in available])[0]
        for attempt in range(1000):
            frame = rng.choice(frames[slot_count])
            template = frame["template"]
            if template in (seen_templates or ()):
                continue
            kinds = {slot["name"]: slot["type"] for slot in frame["slots"]}
            names = list(kinds)
            missing = [rng.choice(names)] if pair_type == "positive" and missing_left else []
            values = {name: typed_value(kind, serial * 4 + offset + attempt, rng)
                      for offset, (name, kind) in enumerate(kinds.items()) if name not in missing}
            if pair_type == "positive":
                query_frame = frame
                query_values = values
            elif pair_type == "hard_neg":
                alternatives = [node for node in by_tool[frame["tool"]]
                                if node["template"] != template and action_words(node["template"]) != action_words(template)]
                query_frame = (rng.choice(alternatives) if alternatives else
                               {"tool": frame["tool"], "template": frame["tool"] + " --version",
                                "slots": []})
                query_values = {slot["name"]: typed_value(slot["type"], serial * 4 + offset + attempt, rng)
                                for offset, slot in enumerate(query_frame["slots"])}
                values, missing = {}, []
            else:
                alternatives = [node for node in all_frames if node["tool"] != frame["tool"]]
                if not alternatives:
                    continue
                query_frame = rng.choice(alternatives)
                query_values = {slot["name"]: typed_value(slot["type"], serial * 4 + offset + attempt, rng)
                                for offset, slot in enumerate(query_frame["slots"])}
                values, missing = {}, []
            reorder = pair_type == "positive" and len(values) > 1 and rng.random() < .6
            query = query_for(query_frame, query_values, missing, lang, rng, reorder)
            if pair_type == "easy_neg" and frame["tool"] in query.split():
                continue
            if (query, template) in seen:
                query += f" in project-{serial}"
            if (query, template) not in seen:
                break
        else:
            raise ValueError("unable to generate distinct realistic copy drill")
        if missing:
            missing_left -= 1
        target = fill(template, values, missing) if pair_type == "positive" else "none"
        row = dict(zip(FIELDS, ("", "synthetic-copy", f"synthetic-copy:{pool_name}:{serial}", None,
                                query, None, template, target, values, missing, lang,
                                "copy_drill", pair_type, False, False, None)))
        row["id"] = hashlib.sha256(json.dumps({key: value for key, value in row.items() if key != "id"},
                                              sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        validate_drill(row, seen, slot_kinds=kinds)
        seen.add((query, template))
        rows.append(row)
    return rows


def main() -> None:
    import build_dataset_70k as builder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/graph.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed_v3/val_copy.jsonl"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool", choices=("A", "B"), default="B")
    args = parser.parse_args()
    nodes, _ = builder.load_graph(args.graph)
    splits = builder.split_nodes(nodes, random.Random(args.seed))
    rows = generate_drills(args.count, args.pool, nodes, splits, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"file": str(args.output), "records": len(rows),
                      "pair_type": dict(Counter(r["pair_type"] for r in rows))}))


if __name__ == "__main__":
    main()

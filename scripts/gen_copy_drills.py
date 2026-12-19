#!/usr/bin/env python3
"""Generate isolated synthetic copy drills using only train-node shell vocabulary."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import shlex
import string

FIELDS = ("id", "node_id", "seed_id", "chain_node_ids", "query", "context", "template", "target",
          "slots", "missing_slots", "lang", "scenario", "pair_type", "danger", "is_noisy", "clean_query")
KINDS = ("port", "path", "filename", "branch", "name", "number")
LANGS = {"vi": .40, "vi_nodau": .25, "en": .25, "mix": .10}
SLOT = re.compile(r"\{([a-z][a-z0-9_]*)\}")
WORD = re.compile(r"[a-z][a-z0-9_-]{2,}")


def quotas(total: int, weights: dict[str, float]) -> dict[str, int]:
    raw = {key: total * weight / sum(weights.values()) for key, weight in weights.items()}
    result = {key: int(value) for key, value in raw.items()}
    for key in sorted(raw, key=lambda key: (raw[key] - result[key], key), reverse=True)[:total - sum(result.values())]:
        result[key] += 1
    return result


def make_pools(nodes: dict, splits: dict[str, str], seed: int) -> dict[str, tuple[str, ...]]:
    """Partition train-node shell words and synthetic identifiers into disjoint pools."""
    rng = random.Random(seed ^ 0xC0F1)
    shell_words = sorted({word for nid, node in nodes.items() if splits[nid] == "train"
                          for word in WORD.findall(node["template"].lower())
                          if not word.startswith("value_")})
    rng.shuffle(shell_words)
    a_shell = shell_words[::2]
    b_shell = shell_words[1::2]
    # Prefixes make the large synthetic parts disjoint even across different seeds.
    alphabet = string.ascii_lowercase + string.digits
    a_random = ["qa" + "".join(rng.choices(alphabet, k=7)) for _ in range(6000)]
    b_random = ["qb" + "".join(rng.choices(alphabet, k=7)) for _ in range(6000)]
    pools = {"A": tuple(dict.fromkeys(a_random + a_shell)),
             "B": tuple(dict.fromkeys(b_random + b_shell))}
    if set(pools["A"]) & set(pools["B"]):
        raise ValueError("copy drill word pools overlap")
    return pools


def real_template_sets(nodes: dict) -> list[set[str]]:
    return [set(shlex.split(node["template"])) for node in nodes.values()]


def real_index(sets: list[set[str]]) -> dict[str, list[set[str]]]:
    index = defaultdict(list)
    for words in sets:
        for word in words:
            index[word].append(words)
    return index


def too_close(words: set[str], index: dict[str, list[set[str]]]) -> bool:
    candidates = {id(real): real for word in words for real in index.get(word, ())}
    return any(len(words & real) / len(words | real) > .8 for real in candidates.values())


def typed_value(kind: str, serial: int, rng: random.Random) -> str:
    # These generators have typed structures; template-word pools are never used as values.
    number = serial * 17 + rng.randrange(17)
    if kind == "port": return str(1024 + number % 60000)
    if kind == "path": return f"./work_{number % 10000}/item_{number // 10000}"
    if kind == "filename": return f"report_{number}.txt"
    if kind == "branch": return f"feature/copy_{number}"
    if kind == "name": return f"owner_{number}"
    if kind == "number": return str(1 + number % 100000)
    raise ValueError(f"unsupported copy drill slot type: {kind}")


def template_candidate(pool: tuple[str, ...], rng: random.Random, require_slot: bool,
                       pool_name: str) -> tuple[str, dict[str, str]]:
    word = lambda: rng.choice(pool)
    tool = word()
    subcommands = [word() for _ in range(rng.randrange(3))]
    kinds = rng.sample(KINDS, rng.randrange(1 if require_slot else 0, 4))
    slots = {f"{kind}_{re.sub(r'[^a-z0-9_]', '_', word())}": kind for kind in kinds}
    flags = []
    short_letters = "abcdefghijklm" if pool_name == "A" else "nopqrstuvwxyz"
    for _ in range(rng.randrange(1, 5)):
        if rng.randrange(2):
            flag = "--" + word()
            flags.append(flag + ("=" + word() if rng.randrange(3) == 0 else ""))
        else:
            flag = "-" + rng.choice(short_letters)
            flags.append(flag)
            if rng.randrange(3) == 0:
                flags.append(word())
    parts = [tool, *subcommands, *flags]
    for name in slots:
        placeholder = "{" + name + "}"
        if rng.randrange(3) == 0:
            parts.append("--" + word() + "=" + placeholder)
        else:
            parts.append(placeholder)
    return " ".join(parts), slots


def fill(template: str, values: dict[str, str], missing: list[str]) -> str:
    return SLOT.sub(lambda match: "<" + match[1] + ">" if match[1] in missing
                    else shlex.quote(values[match[1]]), template)


def query_for(template: str, slot_kinds: dict[str, str], values: dict[str, str],
              missing: list[str], pair_type: str, lang: str, pool: tuple[str, ...],
              rng: random.Random) -> str:
    parts = shlex.split(template)
    tool = parts[0]
    action = " ".join(piece for piece in parts[1:] if "{" not in piece)
    if pair_type == "hard_neg":
        if slot_kinds and rng.randrange(3) == 0:
            wrong = f"{rng.choice(KINDS)}_{rng.choice(pool)}"
            while wrong in slot_kinds:
                wrong = f"{rng.choice(KINDS)}_{rng.choice(pool)}"
            action += f" {wrong} {typed_value(wrong.split('_', 1)[0], rng.randrange(100000), rng)}"
            # Explicitly request the wrong slot instead of the template's slots.
            action += " only"
        else:
            wrong_action = rng.choice(pool)
            while wrong_action in template:
                wrong_action = rng.choice(pool)
            action = wrong_action
    elif pair_type == "easy_neg":
        wrong_tool = rng.choice(pool)
        while wrong_tool == tool or wrong_tool in template:
            wrong_tool = rng.choice(pool)
        tool = wrong_tool
    entries = [f"{name} {value}" for name, value in values.items()]
    rng.shuffle(entries)
    lead = {
        "vi": ("Hãy chạy", "Tôi cần", "Giúp tôi dùng"),
        "vi_nodau": ("Hay chay", "Toi can", "Giup toi dung"),
        "en": ("Please run", "I need", "Use"),
        "mix": ("Giúp tôi run", "Please dùng", "Tôi cần run"),
    }[lang]
    middle = {
        "vi": "với", "vi_nodau": "voi", "en": "with", "mix": "with",
    }[lang]
    ending = (f" {middle} " + ", ".join(entries)) if entries else ""
    if missing:
        ending += {"vi": " để trống ", "vi_nodau": " de trong ",
                   "en": " leave missing ", "mix": " leave missing "}[lang] + ", ".join(missing)
    return f"{rng.choice(lead)} {tool} {action}{ending}".strip()


def validate_drill(row: dict, seen: set[str], real_sets: list[set[str]],
                   index: dict[str, list[set[str]]] | None = None) -> None:
    if tuple(row) != FIELDS or row["node_id"] != "synthetic-copy" or row["scenario"] != "copy_drill":
        raise ValueError("invalid copy drill schema")
    template = row["template"]
    try:
        words = shlex.split(template)
        target_words = shlex.split(row["target"]) if row["target"] != "none" else []
    except ValueError as exc:
        raise ValueError("copy drill is not shlex-parsable") from exc
    if not 1 <= len(words) <= 12 or template in seen or not words[0]:
        raise ValueError("copy drill template length or uniqueness gate failed")
    word_set = set(words)
    if too_close(word_set, index if index is not None else real_index(real_sets)):
        raise ValueError("copy drill template is too close to a real node")
    slot_names = SLOT.findall(template)
    if len(slot_names) != len(set(slot_names)) or len(slot_names) > 3:
        raise ValueError("invalid copy drill placeholders")
    if row["pair_type"] == "positive" and (set(row["slots"]) | set(row["missing_slots"])) != set(slot_names):
        raise ValueError("copy drill slots do not match template")
    if row["pair_type"] == "positive":
        if set(row["slots"]) & set(row["missing_slots"]):
            raise ValueError("copy drill slot both filled and missing")
        if row["target"] != fill(template, row["slots"], row["missing_slots"]):
            raise ValueError("copy drill target does not fill template")
        if any(value not in row["query"] or value not in " ".join(target_words)
               for value in row["slots"].values()):
            raise ValueError("copy drill value is not verbatim in query and target")
        for name, value in row["slots"].items():
            kind = name.split("_", 1)[0]
            patterns = {"port": r"[1-9]\d{3,4}", "path": r"\./work_\d+/item_\d+",
                        "filename": r"report_\d+\.txt", "branch": r"feature/copy_\d+",
                        "name": r"owner_\d+", "number": r"[1-9]\d*"}
            if kind not in patterns or not re.fullmatch(patterns[kind], value):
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
    pool = make_pools(nodes, splits, seed)[pool_name]
    real_sets = real_template_sets(nodes)
    lookup = real_index(real_sets)
    seen = set(seen_templates or ())
    positive = round(count * .70)
    missing = round(positive * .20)
    types = ["positive"] * positive + ["hard_neg"] * round((count - positive) * 2 / 3)
    types += ["easy_neg"] * (count - len(types))
    rng.shuffle(types)
    langs = [lang for lang, amount in quotas(count, LANGS).items() for _ in range(amount)]
    rng.shuffle(langs)
    rows = []
    for serial, (pair_type, lang) in enumerate(zip(types, langs)):
        require_slot = pair_type == "positive" and missing > 0
        for _ in range(1000):
            template, slot_kinds = template_candidate(pool, rng, require_slot, pool_name)
            if not 1 <= len(shlex.split(template)) <= 12 or template in seen:
                continue
            if too_close(set(shlex.split(template)), lookup):
                continue
            break
        else:
            raise ValueError("unable to generate isolated copy drill template")
        missing_slots = [rng.choice(list(slot_kinds))] if require_slot else []
        if missing_slots: missing -= 1
        values = {name: typed_value(kind, serial * 4 + offset, rng)
                  for offset, (name, kind) in enumerate(slot_kinds.items()) if name not in missing_slots}
        if pair_type != "positive":
            values, missing_slots = {}, []
        query = query_for(template, slot_kinds, values, missing_slots, pair_type, lang, pool, rng)
        target = fill(template, values, missing_slots) if pair_type == "positive" else "none"
        row = dict(zip(FIELDS, ("", "synthetic-copy", f"synthetic-copy:{pool_name}:{serial}", None,
                                query, None, template, target, values, missing_slots, lang,
                                "copy_drill", pair_type, False, False, None)))
        row["id"] = hashlib.sha256(json.dumps({key: value for key, value in row.items() if key != "id"},
                                              sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        validate_drill(row, seen, real_sets, lookup)
        seen.add(template)
        rows.append(row)
    return rows


def main() -> None:
    import build_dataset_70k as builder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/graph.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed_v2/val_copy.jsonl"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool", choices=("A", "B"), default="B")
    args = parser.parse_args()
    nodes, _ = builder.load_graph(args.graph)
    splits = builder.split_nodes(nodes, random.Random(args.seed))
    rows = generate_drills(args.count, args.pool, nodes, splits, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"file": str(args.output), "records": len(rows), "pair_type": dict(Counter(r["pair_type"] for r in rows))}))


if __name__ == "__main__":
    main()

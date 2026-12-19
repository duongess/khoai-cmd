"""Copy drill isolation, ratio, and validation gates."""

from __future__ import annotations

from collections import Counter
import copy
import importlib.util
from pathlib import Path
import random
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gen_copy_drills", ROOT / "scripts/gen_copy_drills.py")
drills = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(drills)
SPEC_BUILDER = importlib.util.spec_from_file_location("build_dataset_70k", ROOT / "scripts/build_dataset_70k.py")
builder = importlib.util.module_from_spec(SPEC_BUILDER)
SPEC_BUILDER.loader.exec_module(builder)


def graph():
    nodes = {
        f"node-{i}": {"id": f"node-{i}", "tool": f"tool{i % 3}", "domain": "shell",
                     "tags": [f"task-{i}"], "summary_vi": f"xử lý {i}",
                     "summary_en": f"process {i}", "template": f"tool{i % 3} action{i} {{path}}",
                     "slots": [{"name": "path", "type": "path", "required": True}]}
        for i in range(12)
    }
    return nodes


def test_fixed_seed_determinism_and_pool_isolation():
    nodes = graph()
    splits = builder.split_nodes(nodes, random.Random(42))
    a = drills.generate_drills(100, "A", nodes, splits, 42)
    b = drills.generate_drills(100, "B", nodes, splits, 42)
    assert a == drills.generate_drills(100, "A", nodes, splits, 42)
    assert b == drills.generate_drills(100, "B", nodes, splits, 42)
    pools = drills.make_pools(nodes, splits, 42)
    assert set(pools["A"]).isdisjoint(pools["B"])
    assert set(row["template"] for row in a).isdisjoint(row["template"] for row in b)
    held_only = ({word for nid, node in nodes.items() if splits[nid] != "train"
                  for word in drills.WORD.findall(node["template"])}
                 - {word for nid, node in nodes.items() if splits[nid] == "train"
                    for word in drills.WORD.findall(node["template"])})
    assert set(pools["A"]).isdisjoint(held_only)
    assert all(not any(re.search(rf"\b{re.escape(word)}\b", row["template"])
                       for word in held_only) for row in a)


def test_drill_ratios_schema_and_train_only_budget():
    nodes = graph()
    splits = builder.split_nodes(nodes, random.Random(7))
    rows = drills.generate_drills(1000, "A", nodes, splits, 7)
    pair = Counter(row["pair_type"] for row in rows)
    assert pair == {"positive": 700, "hard_neg": 200, "easy_neg": 100}
    assert sum(bool(row["missing_slots"]) for row in rows) == 140
    assert all(tuple(row) == builder.FIELDS and row["scenario"] == "copy_drill"
               and row["node_id"] == "synthetic-copy" for row in rows)
    assert len({(row["query"], row["template"]) for row in rows}) == len(rows)
    assert all(row["template"] in {node["template"] for node in nodes.values()} for row in rows)
    records, _ = builder.generate_with_drills(nodes, [], {}, 1200, 7)
    assert sum(map(len, records.values())) == 1200
    assert sum(row["scenario"] == "copy_drill" for row in records["train"]) == 180
    assert all(row["scenario"] != "copy_drill" for row in records["val"] + records["test"])


def test_gates_reject_malformed_examples():
    nodes = graph()
    splits = builder.split_nodes(nodes, random.Random(3))
    row = next(row for row in drills.generate_drills(100, "B", nodes, splits, 3)
               if row["pair_type"] == "positive" and row["slots"])
    real = drills.real_template_sets(nodes)
    bad = copy.deepcopy(row)
    bad["template"] += " '"
    with pytest.raises(ValueError, match="shlex"):
        drills.validate_drill(bad, set(), real)
    with pytest.raises(ValueError, match="uniqueness"):
        drills.validate_drill(row, {(row["query"], row["template"])}, real)
    bad = copy.deepcopy(row)
    bad["query"] = "value omitted"
    with pytest.raises(ValueError, match="verbatim"):
        drills.validate_drill(bad, set(), real)
    bad = copy.deepcopy(row)
    bad["target"] = "not the filled template"
    with pytest.raises(ValueError, match="fill template"):
        drills.validate_drill(bad, set(), real)
    bad = copy.deepcopy(row)
    bad["slots"] = {"unknown": "./work"}
    with pytest.raises(ValueError, match="slots do not match"):
        drills.validate_drill(bad, set(), real)


def test_real_frames_include_reordered_multi_slot_values():
    nodes, _ = builder.load_graph(ROOT / "data/graph.json")
    splits = builder.split_nodes(nodes, random.Random(42))
    rows = drills.generate_drills(1000, "A", nodes, splits, 42)
    multi = [row for row in rows if row["pair_type"] == "positive" and len(row["slots"]) > 1]
    reordered = [row for row in multi if
                 [row["query"].index(value) for value in row["slots"].values()] !=
                 sorted(row["query"].index(value) for value in row["slots"].values())]
    assert len(multi) >= 250
    assert len(reordered) >= 100
    assert all(row["template"] in {node["template"] for node in nodes.values()} for row in rows)

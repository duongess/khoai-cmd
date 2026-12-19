"""Contract tests for the graph-grounded slot-filling dataset builder."""

from __future__ import annotations

from collections import Counter
import copy
import importlib.util
import json
from pathlib import Path
import random
import shlex

import pytest


SPEC = importlib.util.spec_from_file_location(
    "build_dataset_70k", Path(__file__).resolve().parents[1] / "scripts" / "build_dataset_70k.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def fixture_graph(size=20):
    nodes = {}
    edges = []
    for i in range(size):
        nid = f"n{i:03d}"
        nodes[nid] = {
            "id": nid, "tool": f"tool{i // 4}", "domain": "commands",
            "tags": [f"intent-{i}"], "summary_vi": f"xử lý tập tin {i}",
            "summary_en": f"process file {i}", "template": f"cmd{i} {{path}} {{pattern}}",
            "slots": [{"name": "path", "type": "path", "required": True},
                      {"name": "pattern", "type": "pattern", "required": True}],
            "danger": i % 10 == 0,
        }
        if i:
            edges.append({"source": f"n{i-1:03d}", "target": nid, "edge_type": "next_step"})
            edges.append({"source": f"n{i-1:03d}", "target": nid, "edge_type": "alternative"})
            edges.append({"source": f"n{i-1:03d}", "target": nid, "edge_type": "fixes_error"})
    return nodes, edges


def flatten(records):
    return [row for rows in records.values() for row in rows]


def test_same_seed_identical_output():
    nodes, edges = fixture_graph()
    a, _ = builder.generate(nodes, edges, {}, 1200, 42)
    b, _ = builder.generate(nodes, edges, {}, 1200, 42)
    assert a == b
    assert all(isinstance(row["seed_id"], str) and row["seed_id"]
               for row in flatten(a))


def test_seed_split_is_deterministic_and_disjoint_per_node(tmp_path):
    source = tmp_path / "queries.jsonl"
    rows = [{"node_id": node, "lang": "en", "kind": "direct", "text": f"query {i}",
             "node_ids": None, "error_text": None}
            for node in ("first", "second") for i in range(10)]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    index, held = tmp_path / "index.jsonl", tmp_path / "eval.jsonl"
    assert builder.split_seed_file(source, index, held) == {"index": 14, "eval": 6}
    first = (index.read_bytes(), held.read_bytes())
    assert builder.split_seed_file(source, index, held) == {"index": 14, "eval": 6}
    assert first == (index.read_bytes(), held.read_bytes())
    for path, expected in ((index, 7), (held, 3)):
        result = [json.loads(line) for line in path.open()]
        assert Counter(row["node_id"] for row in result) == {"first": expected, "second": expected}
    assert not ({json.loads(line)["seed_id"] for line in index.open()} &
                {json.loads(line)["seed_id"] for line in held.open()})


def test_slot_verbatim_unicode_spaces_and_missing_slots():
    nodes, edges = fixture_graph()
    rows = flatten(builder.generate(nodes, edges, {}, 1600, 11)[0])
    paths = set()
    for row in rows:
        if row["target"] == "none":
            continue
        query = row["clean_query"] or row["query"]
        for raw in row["slots"].values():
            assert raw in query
            paths.add(raw)
        for segment in row["target"].removeprefix("[CHAIN] ").split(" && "):
            shlex.split(segment)
        assert not builder.PLACEHOLDER.search(row["target"])
        assert set(builder.ANGLE.findall(row["target"])) <= set(row["missing_slots"])
    assert any(" " in path for path in paths)
    assert any("-" in path for path in paths)
    assert any("_" in path for path in paths)
    assert any("." in path for path in paths)
    assert any("ấ" in path or "ề" in path for path in paths)
    assert any(row["missing_slots"] for row in rows)


def test_noise_preserves_slots_errors_context_and_target():
    nodes, edges = fixture_graph()
    rows = flatten(builder.generate(nodes, edges, {}, 2000, 6)[0])
    noisy = [r for r in rows if r["is_noisy"]]
    assert .08 <= len(noisy) / len(rows) <= .10
    for row in noisy:
        assert row["clean_query"] != row["query"]
        for raw in row["slots"].values():
            assert raw in row["query"]
        if row["scenario"] == "error_fix":
            assert row["clean_query"].split("\n")[-1] == row["query"].split("\n")[-1]
        assert row["context"] is None or row["context"].startswith("CWD: ")
        assert row["target"] == "none" or row["target"].startswith(("cmd", "[CHAIN] cmd"))


def test_no_template_leakage_and_no_alternative_hard_negative():
    nodes, edges = fixture_graph(30)
    records, _ = builder.generate(nodes, edges, {}, 2200, 23)
    splits = builder.split_nodes(nodes, __import__("random").Random(23))
    alternatives, _, _ = builder.edge_maps(edges)
    for split, rows in records.items():
        for row in rows:
            if row["node_id"] is not None:
                assert splits[row["node_id"]] == split
            for nid in row["chain_node_ids"] or []:
                assert splits[nid] == split
            template_parts = row["template"].split(" && ")
            for template in template_parts:
                if template != "none":
                    assert any(nodes[nid]["template"] == template for nid in nodes if splits[nid] == split)
            if row["pair_type"] == "hard_neg":
                wrong_ids = [nid for nid, node in nodes.items() if node["template"] == row["template"]]
                assert wrong_ids
                assert wrong_ids[0] not in alternatives[row["node_id"]]


def test_identical_templates_and_alias_nodes_stay_in_one_split():
    nodes, _ = fixture_graph(40)
    for i in range(10):
        source = nodes[f"n{i:03d}"]
        for prefix, domain in (("vague", "vague"), ("cwd", "cwd")):
            alias = copy.deepcopy(source)
            alias["id"] = f"{prefix}-alias-{i}"
            alias["domain"] = domain
            nodes[alias["id"]] = alias
    splits = builder.split_nodes(nodes, random.Random(42))
    assert set(splits) == set(nodes)
    for i in range(10):
        assert splits[f"n{i:03d}"] == splits[f"vague-alias-{i}"] == splits[f"cwd-alias-{i}"]
    for domain in {node["domain"] for node in nodes.values()}:
        actual = Counter(splits[nid] for nid, node in nodes.items() if node["domain"] == domain)
        target = builder.counts(sum(actual.values()), {"train": .85, "val": .05, "test": .10})
        assert all(abs(actual[split] - target[split]) <= 2 for split in target)


def test_shell_segments_preserve_quoted_and_operator():
    command = "awk '($10 >= 3 && $10 <= 9)' input.txt && wc -l input.txt"
    assert builder.shell_segments(command) == ["awk '($10 >= 3 && $10 <= 9)' input.txt", "wc -l input.txt"]


def test_vague_and_cwd_alternatives_share_query():
    nodes, edges = fixture_graph(30)
    for i, node in enumerate(nodes.values()):
        node["tool"] = "npm" if i % 2 else "pnpm"
    rows = flatten(builder.generate(nodes, edges, {}, 2000, 4)[0])
    groups = {}
    for scenario in ("vague", "cwd"):
        by_query = {}
        for row in rows:
            if row["scenario"] == scenario:
                by_query.setdefault(row["clean_query"] or row["query"], []).append(row)
        groups[scenario] = [group for group in by_query.values() if len(group) > 1]
    assert groups["vague"]
    assert groups["cwd"]
    for group in groups["vague"]:
        assert len({r["target"] for r in group}) > 1
    for group in groups["cwd"]:
        assert len({r["context"] for r in group}) > 1
        assert len({r["target"] for r in group}) > 1


def test_distribution_at_large_total():
    nodes, edges = fixture_graph(120)
    rows = flatten(builder.generate(nodes, edges, {}, 20000, 8)[0])
    scenarios = Counter(r["scenario"] for r in rows)
    pair = Counter(r["pair_type"] for r in rows)
    assert len(rows) == 20000
    assert abs(pair["positive"] - 14000) <= 2
    assert abs(pair["hard_neg"] - 4200) <= 200
    for name, share in builder.SCENARIOS.items():
        assert abs(scenarios[name] - round(14000 * share)) <= 200
    for lang, share in builder.LANGS.items():
        assert abs(sum(r["lang"] == lang for r in rows) - round(20000 * share)) <= 400


def test_missing_schema_lists_node_ids(tmp_path):
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [{"id": "bad-one"}, {"id": "bad-two"}], "edges": []}))
    with pytest.raises(ValueError, match="bad-one.*bad-two"):
        builder.load_graph(path)


def test_cli_dry_run_writes_nothing_then_writes_three_splits(tmp_path):
    nodes, edges = fixture_graph(20)
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({"nodes": list(nodes.values()), "edges": edges}), encoding="utf-8")
    out_dir = tmp_path / "output"
    args = ["--graph", str(graph), "--seeds", str(tmp_path / "absent.jsonl"),
            "--out-dir", str(out_dir), "--total", "1000", "--seed", "2"]
    assert builder.main(args + ["--dry-run"]) == 0
    assert not out_dir.exists()
    assert builder.main(args) == 0
    assert {p.name for p in out_dir.iterdir()} == {"train.jsonl", "val.jsonl", "test_auto.jsonl"}
    assert sum(sum(1 for _ in p.open(encoding="utf-8")) for p in out_dir.iterdir()) == 1000

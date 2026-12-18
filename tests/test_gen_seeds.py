"""Offline contract tests for natural-language query seed generation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

import pytest


SPEC = importlib.util.spec_from_file_location(
    "gen_seeds", Path(__file__).resolve().parents[1] / "scripts" / "gen_seeds.py")
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
seeds = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seeds)


def graph_file(tmp_path):
    node = {"id": "node-npm", "tool": "npm", "domain": "node", "tags": ["install"],
            "summary_vi": "Cài một gói trong dự án Node.", "summary_en": "Install a Node package.",
            "template": "npm install {package}",
            "slots": [{"name": "package", "type": "package", "required": True}]}
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [node], "edges": []}), encoding="utf-8")
    return path


def fake_query(lang, kind, index):
    ident = f"seed{index}"
    if kind in ("ood", "chat", "missing_tool"):
        task = {"ood": "bài thơ", "chat": "lời chào", "missing_tool": "foobar việc"}[kind]
        if lang == "en": return f"{ident} {kind} explain a curious topic"
        if lang == "mix": return f"{ident} cần {kind} API {task}"
        return f"{ident} cần {task}"
    if kind == "terse":
        if lang == "en": return f"{ident} package {{package}}"
        if lang == "mix": return f"{ident} gói package {{package}}"
        return f"{ident} gói {{package}}"
    if lang == "en": return f"{ident} install package {{package}} here"
    if lang == "mix": return f"{ident} cần package {{package}} ngay"
    return f"{ident} cần cài gói {{package}}"


class FakeClient:
    def __init__(self):
        self.calls = []

    def __call__(self, system, user):
        assert system == seeds.SYSTEM_PROMPT
        self.calls.append(user)
        if "Quotas by kind and language:" in user:
            raw = user.split("Quotas by kind and language:\n", 1)[1].split("\nRules:", 1)[0]
            quotas = json.loads(raw)
            items = []
            for kind, languages in quotas.items():
                for lang, count in languages.items():
                    for i in range(count):
                        items.append({"lang": lang, "kind": kind,
                                      "text": fake_query(lang, kind, len(items))})
            return {"queries": items}
        if "forbidden_graph_tools" in user:
            settings = json.loads(user.splitlines()[1])
            items = []
            for lang, count in settings["language_counts"].items():
                for i in range(count):
                    index = settings["batch_index"] * 1000 + len(items)
                    items.append({"lang": lang, "kind": settings["kind"],
                                  "text": fake_query(lang, settings["kind"], index)})
            return {"queries": items}
        raise AssertionError("unexpected mock prompt")


def test_placeholder_validation():
    base = {"lang": "vi", "kind": "direct", "text": "hãy cài gói {package} giúp tôi"}
    kwargs = dict(kinds={"direct"}, slots={"package"}, tool="npm", graph_tools={"npm"})
    assert seeds.validate_query(base, seen=set(), openings=set(), **kwargs) is None
    assert seeds.validate_query({**base, "text": "hãy cài gói {unknown} giúp tôi"},
                                seen=set(), openings=set(), **kwargs) == "placeholder"
    assert seeds.validate_query({**base, "text": "hãy cài gói {error} giúp tôi"},
                                seen=set(), openings=set(), **kwargs) == "placeholder"


def test_agnostic_tool_name_leakage():
    kwargs = dict(kinds={"agnostic"}, slots={"package"}, tool="npm",
                  graph_tools={"npm"}, seen=set(), openings=set())
    assert seeds.validate_query({"lang": "vi", "kind": "agnostic",
                                 "text": "hãy cài npm cho {package}"}, **kwargs) == "agnostic_tool_leakage"
    assert seeds.validate_query({"lang": "vi", "kind": "agnostic",
                                 "text": "hãy cài gói {package} giúp tôi"}, **kwargs) is None


def test_error_placeholder_and_rejection_reason():
    kwargs = dict(kinds={"error"}, slots=set(), tool="apt", graph_tools={"apt"},
                  seen=set(), openings=set(), error_text="E: Unmet dependencies.")
    assert seeds.validate_query({"lang": "vi", "kind": "error",
                                 "text": "hãy xử lý {error} giúp tôi"}, **kwargs) is None
    assert seeds.validate_query({"lang": "vi", "kind": "error",
                                 "text": "hãy xử lý {error} rồi {error}"},
                                **{**kwargs, "seen": set(), "openings": set()}) == "error_placeholder"
    _, rejected, _ = seeds.accept_items([{"wrong": []}], {"error": {"vi": 1}},
                                         node_id="apt-fix", node_ids=None, slots=set(),
                                         tool="apt", graph_tools={"apt"}, error_text="E: Unmet dependencies.")
    assert rejected[0]["reason"] == "invalid_json"


def test_direct_queries_require_slot_share():
    response = {"queries": [{"lang": "vi", "kind": "direct", "text": f"seed{i} cần cài gói ngay"}
                            for i in range(6)]}
    accepted, rejected, _ = seeds.accept_items([response], {"direct": {"vi": 6}},
                                                node_id="node-npm", node_ids=None, slots={"package"},
                                                required_slots={"package"}, tool="npm", graph_tools={"npm"})
    assert len(accepted) == 2
    assert sum(row["reason"] == "direct_required_slot_share" for row in rejected) == 4


@pytest.mark.parametrize("lang,text,expected", [
    ("vi", "hãy cài gói {package} giúp tôi", None),
    ("vi", "please install package {package}", "language"),
    ("en", "please install package {package}", None),
    ("en", "please cài package {package}", "language"),
    ("mix", "hãy cài package {package}", None),
    ("mix", "please install package {package}", "language"),
])
def test_language_heuristics(lang, text, expected):
    reason = seeds.validate_query({"lang": lang, "kind": "direct", "text": text},
                                  kinds={"direct"}, slots={"package"}, tool="npm",
                                  graph_tools={"npm"}, seen=set(), openings=set())
    assert reason == expected


def test_resume_skips_cached_nodes_and_writes_contract_files(tmp_path):
    graph = graph_file(tmp_path)
    out = tmp_path / "seeds"
    args = ["--graph", str(graph), "--out-dir", str(out), "--concurrency", "2"]
    client = FakeClient()
    assert seeds.main(args, client=client) == 0
    assert len(client.calls) == 17  # One node and 16 global batches.
    assert seeds.main(args, client=client) == 0
    assert len(client.calls) == 17
    assert (out / ".cache" / "node-npm.json").exists()
    queries = [json.loads(line) for line in (out / "queries.jsonl").read_text().splitlines()]
    ood = [json.loads(line) for line in (out / "ood.jsonl").read_text().splitlines()]
    assert len(queries) == 31
    assert len(ood) == 400
    assert all(tuple(row) == seeds.QUERY_FIELDS for row in queries)
    assert all(tuple(row) == seeds.GLOBAL_FIELDS for row in ood)
    assert all(row["node_id"] == "node-npm" and row["node_ids"] is None for row in queries)
    assert all(row["error_text"] is None for row in queries)
    assert (out / "review_sample.md").read_text().startswith("| node_id | lang | kind | text | template |")
    assert (out / "rejected.jsonl").exists()


def test_dry_run_prints_prompt_without_api_call_or_files(tmp_path, capsys):
    graph = graph_file(tmp_path)
    out = tmp_path / "seeds"
    def fail_client(*_):
        raise AssertionError("dry-run called the API")
    assert seeds.main(["--graph", str(graph), "--out-dir", str(out), "--dry-run"], client=fail_client) == 0
    assert not out.exists()
    captured = capsys.readouterr()
    assert seeds.SYSTEM_PROMPT in captured.out
    assert "Quotas by kind and language" in captured.out
    assert "node-npm" not in captured.err


def test_alternative_component_keeps_all_members():
    nodes = {key: {} for key in ("a", "b", "c")}
    edges = [{"source": "a", "target": "b", "edge_type": "alternative"},
             {"source": "b", "target": "c", "edge_type": "alternative"}]
    components, _ = seeds.alternative_components(nodes, edges)
    assert components == [["a", "b", "c"]]

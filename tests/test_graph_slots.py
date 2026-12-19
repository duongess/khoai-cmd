"""Curated graph slot migration and JSON validation checks."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "trainer" / "distill"))

from scripts.migrate_graph_slots import migrate_graph  # noqa: E402
from trainer.data.graph_editor.graph_tool import compile_graph, inspect_graph, validate_json_graph  # noqa: E402
from distill_graph import validate_graph as validate_distilled_graph  # noqa: E402


def older_graph():
    return {
        "nodes": [
            {"id": "file-ls", "tool": "ls", "label": "List files", "command": "ls -lah",
             "summary": "Liệt kê tệp.", "tags": ["file"]},
            {"id": "git-checkout", "tool": "git", "label": "Checkout commit",
             "command": "git checkout <commit>", "summary": "Chọn commit.", "tags": ["git"]},
        ],
        "edges": [{"source": "file-ls", "target": "git-checkout",
                   "edge_type": "next_step", "weight": 0.8}],
    }


class GraphSlotTests(unittest.TestCase):
    def test_migration_and_compilation(self):
        graph = migrate_graph(older_graph())
        self.assertEqual(graph["nodes"][0]["template"], "ls -lah")
        self.assertEqual(graph["nodes"][0]["slots"], [])
        self.assertEqual(graph["nodes"][1]["template"], "git checkout {commit}")
        self.assertEqual(graph["nodes"][1]["slots"], ["commit"])
        self.assertEqual(migrate_graph(copy.deepcopy(graph)), graph)
        self.assertEqual(len(validate_json_graph(graph)[0]), 2)
        self.assertEqual(len(validate_distilled_graph(graph)["nodes"]), 2)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "graph.json"
            output = Path(directory) / "graph.kgraph"
            source.write_text(json.dumps(graph), encoding="utf-8")
            compile_graph(source, output)
            compiled = inspect_graph(output)
            self.assertEqual(len(compiled["nodes"]), 2)
            self.assertEqual(len(compiled["edges"]), 1)

    def test_slot_mismatches_and_duplicate_slots_fail(self):
        graph = migrate_graph(older_graph())
        for slots in ([], ["commit", "unused"], ["commit", "commit"]):
            broken = copy.deepcopy(graph)
            broken["nodes"][1]["slots"] = slots
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                validate_json_graph(broken)
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                validate_distilled_graph(broken)
        uppercase = copy.deepcopy(graph)
        uppercase["nodes"][1]["template"] = "git checkout {Commit}"
        with self.assertRaises(ValueError):
            validate_json_graph(uppercase)

    def test_curated_metadata_and_aliases_compile_into_binary_index(self):
        graph = migrate_graph(older_graph())
        extended = copy.deepcopy(graph)
        for node in extended["nodes"]:
            node.update(domain="file", summary_vi=node["summary"], summary_en="List files")
            node["slots"] = [{"name": name, "type": "path", "required": True}
                             for name in node["slots"]]
        self.assertEqual(len(validate_json_graph(extended)[0]), 2)
        extended["nodes"][0]["aliases"] = ["show hidden files"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "graph.json"
            output = Path(directory) / "graph.kgraph"
            source.write_text(json.dumps(extended), encoding="utf-8")
            compile_graph(source, output)
            extended_bytes = output.read_bytes()
            inspected = inspect_graph(output)["nodes"][0]
            self.assertEqual(inspected["aliases"], ["show hidden files"])
            self.assertEqual(inspected["tags"], ["file"])
            source.write_text(json.dumps(graph), encoding="utf-8")
            compile_graph(source, output)
            self.assertNotEqual(output.read_bytes(), extended_bytes)
        for key in ("domain", "summary_vi", "summary_en"):
            broken = copy.deepcopy(extended)
            broken["nodes"][0][key] = ""
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_json_graph(broken)
        broken = copy.deepcopy(extended)
        broken["nodes"][1]["slots"][0]["type"] = []
        with self.assertRaises(ValueError):
            validate_json_graph(broken)

    def test_shell_braces_remain_literal(self):
        graph = older_graph()
        graph["nodes"][0]["command"] = "awk '{sum += $2} END {print sum}' data.txt"
        migrate_graph(graph)
        self.assertEqual(graph["nodes"][0]["slots"], [])
        self.assertEqual(graph["nodes"][0]["template"], graph["nodes"][0]["command"])

    def test_duplicate_ids_and_missing_endpoint_fail(self):
        graph = migrate_graph(older_graph())
        duplicate = copy.deepcopy(graph)
        duplicate["nodes"][1]["id"] = "file-ls"
        dangling = copy.deepcopy(graph)
        dangling["edges"][0]["target"] = "missing-node"
        for broken in (duplicate, dangling):
            with self.assertRaises(ValueError):
                validate_json_graph(broken)

    def test_legacy_graph_still_compiles(self):
        legacy = ROOT / "tests" / "graph.json"
        self.assertEqual(len(validate_json_graph(json.loads(legacy.read_text()))[0]), 3)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "legacy.kgraph"
            compile_graph(legacy, output)
            self.assertEqual(len(inspect_graph(output)["nodes"]), 3)


if __name__ == "__main__":
    unittest.main()

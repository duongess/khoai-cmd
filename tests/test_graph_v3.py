"""Exercise embedded KGRP v3 metadata, seed scoring, and tool-aware retrieval."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainer.data.graph_editor.graph_tool import compile_graph, inspect_graph  # noqa: E402


def node(node_id, tool, label, summary, command_template, slots=None):
    return {"id": node_id, "tool": tool, "label": label, "command": command_template,
            "summary": summary, "tags": [tool], "template": command_template,
            "slots": slots or []}


def legacy_graph(path: Path, version: int) -> None:
    strings = bytearray()
    def add(value):
        offset = len(strings)
        strings.extend(value.encode() + b"\0")
        return offset
    fields = [add("git-status"), add("git status"), add("Inspect status"), add("command")]
    if version == 2:
        fields += [add("[]"), add("[]")]
    record = struct.pack("<" + "I" * len(fields), *fields)
    node_at = 56
    csr_at = node_at + len(record)
    edge_at = csr_at + 16
    header = struct.pack("<IIIIQQQQQ", 0x5052474B, version, 1, 0,
                         node_at, csr_at, edge_at, edge_at, len(strings))
    path.write_bytes(header + record + struct.pack("<QQ", 0, 0) + strings)


class GraphV3Test(unittest.TestCase):
    def test_v3_fields_and_ranking(self):
        cli = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 and
               Path(sys.argv[1]).is_file() else ROOT / "build/khoai_query")
        graph = {"nodes": [
            node("git-status", "git", "git status", "Inspect changed files", "git status"),
            node("kube-pods", "kubectl", "kubectl pods", "List pods", "kubectl get pods"),
            node("docker-ps", "docker", "docker ps", "List pods", "docker ps")],
            "edges": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, seeds = (root / name for name in ("graph.json", "graph.kgraph", "seeds.jsonl"))
            source.write_text(json.dumps(graph), encoding="utf-8")
            seeds.write_text(json.dumps({"seed_id": "seed-1", "node_id": "kube-pods",
                                         "text": "watermelonword"}) + "\n", encoding="utf-8")
            compile_graph(source, output, seeds, ROOT / "data/lexicon/synonyms.json")
            inspected = inspect_graph(output)
            self.assertEqual(inspected["version"], 3)
            self.assertEqual(inspected["nodes"][1]["seeds"], ["watermelonword"])
            self.assertEqual(inspected["nodes"][1]["template"], "kubectl get pods")
            self.assertEqual(inspected["nodes"][1]["slots"], [])

            def retrieve(query, *options):
                command = [str(cli), "--retrieve-only", "--soft", "--json", "--top-k", "3",
                           "--abs-floor", "0", "--ratio", "0", *options, str(output), query]
                return json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))

            alias = retrieve("k8s pods")
            self.assertEqual(alias["mentioned_tools"], ["kubectl"])
            default_mode = json.loads(subprocess.check_output(
                [str(cli), "--retrieve-only", "--json", str(output), "k8s pods"],
                text=True, encoding="utf-8"))
            self.assertTrue(default_mode["soft"])
            self.assertEqual(retrieve("gitlab pods")["mentioned_tools"], [])
            self.assertEqual(retrieve("gít status")["mentioned_tools"], ["git"])
            match = next(item for item in alias["selected"] if item["id"] == "kube-pods")
            self.assertEqual(match["template"], "kubectl get pods")
            self.assertEqual(match["slots"], [])
            self.assertEqual(match["summary"], "List pods")
            seeded = retrieve("watermelonword")
            seedless = retrieve("watermelonword", "--no-seeds")
            seeded_score = next(item["score"] for item in seeded["candidates"] if item["id"] == "kube-pods")
            seedless_score = next(item["score"] for item in seedless["candidates"] if item["id"] == "kube-pods")
            self.assertGreater(seeded_score, 0)
            self.assertEqual(seedless_score, 0)
            no_lexicon = root / "no_lexicon.kgraph"
            compile_graph(source, no_lexicon, seeds)
            expanded = retrieve("liệt kê", "--w-intent", "0")
            plain = json.loads(subprocess.check_output(
                [str(cli), "--retrieve-only", "--soft", "--json", "--w-intent", "0",
                 str(no_lexicon), "liệt kê"], text=True, encoding="utf-8"))
            self.assertGreater(next(item["bm25"] for item in expanded["candidates"]
                                    if item["id"] == "docker-ps"), 0)
            self.assertEqual(next(item["bm25"] for item in plain["candidates"]
                                  if item["id"] == "docker-ps"), 0)
            full = retrieve("git pods", "--w-intent", "0", "--other-tool-factor", "1")
            penalized = retrieve("git pods", "--w-intent", "0", "--other-tool-factor", "0.3")
            full_docker = next(item for item in full["candidates"] if item["id"] == "docker-ps")
            penalized_docker = next(item for item in penalized["candidates"] if item["id"] == "docker-ps")
            self.assertGreater(full_docker["score"], 0)
            self.assertAlmostEqual(penalized_docker["score"] / full_docker["score"], 0.3)
            self.assertEqual(penalized_docker["reason"], "accepted")
            no_evidence = retrieve("status", "--w-tool", "0", "--w-text", "0",
                                   "--w-field-seed", "0")
            git = next(item for item in no_evidence["candidates"] if item["id"] == "git-status")
            self.assertTrue(git["intent_match"])
            self.assertEqual(git["score"], 0)
            intent_only = retrieve("list")
            no_bonus = retrieve("list", "--w-intent", "0")
            self.assertEqual(next(item["score"] for item in intent_only["candidates"]
                                  if item["id"] == "docker-ps"),
                             next(item["score"] for item in no_bonus["candidates"]
                                  if item["id"] == "docker-ps"))
            for version in (1, 2):
                old = root / f"v{version}.kgraph"
                legacy_graph(old, version)
                result = json.loads(subprocess.check_output(
                    [str(cli), "--retrieve-only", "--soft", "--json", str(old), "git status"],
                    text=True, encoding="utf-8"))
                self.assertEqual(result["graph_version"], version)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])

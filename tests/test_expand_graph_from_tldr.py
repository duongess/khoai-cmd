"""Checks for local tldr command import and repeatable graph expansion."""

import copy
from pathlib import Path
import tempfile
import unittest

from scripts.expand_graph_from_tldr import convert_example, domain_of, expand
from trainer.data.graph_editor.graph_tool import validate_json_graph


class TldrGraphTests(unittest.TestCase):
    def test_option_and_placeholder_conversion(self):
        result = convert_example("git restore {{[-S|--staged]}} {{path/to/file}}")
        self.assertEqual(result, ("git restore --staged ./example", "git restore --staged {path}", ["path"]))
        self.assertIsNone(convert_example("git diff 'HEAD@{{{3 months|weeks ago}}}'"))

    def test_expansion_preserves_existing_nodes_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            pages = Path(directory)
            (pages / "common").mkdir()
            (pages / "linux").mkdir()
            (pages / "common" / "git-diff.md").write_text(
                "# git diff\n\n- Show changes:\n\n`git diff`\n\n"
                "- Show staged changes:\n\n`git diff --staged`\n", encoding="utf-8")
            (pages / "common" / "git-restore.md").write_text(
                "# git restore\n\n- Unstage a file:\n\n"
                "`git restore {{[-S|--staged]}} {{path/to/file}}`\n", encoding="utf-8")
            existing = {"id": "git-diff", "tool": "git", "label": "Show changes",
                        "command": "git diff", "summary": "Xem thay đổi.", "tags": ["git"],
                        "template": "git diff", "slots": []}
            graph = {"nodes": [existing], "edges": []}
            result, report = expand(copy.deepcopy(graph), pages, 3)
            self.assertEqual(len(result["nodes"]), 3)
            self.assertEqual(result["nodes"][0], existing)
            self.assertEqual(report["added_nodes"], 2)
            self.assertEqual(domain_of(existing), "git")
            validate_json_graph(result)
            repeated, repeated_report = expand(copy.deepcopy(result), pages, 3)
            self.assertEqual(repeated, result)
            self.assertEqual(repeated_report["added_nodes"], 0)


if __name__ == "__main__":
    unittest.main()

import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


class CurriculumTests(unittest.TestCase):
    def test_generator_rebuilds_twelve_original_project_notebooks(self):
        subprocess.run(
            [sys.executable, "tools/build_curriculum.py"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        paths = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
        self.assertEqual(len(paths), 16)
        original_paths = [path for path in paths if path.name[:2].isdigit() and int(path.name[:2]) <= 12]
        self.assertEqual(len(original_paths), 12)
        for path in original_paths:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
                markdown = "\n".join(
                    "".join(cell.get("source", []))
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "markdown"
                )
                code_lines = sum(len("".join(cell["source"]).splitlines()) for cell in code)
                self.assertGreaterEqual(code_lines, 165)
                self.assertIn("Project brief", markdown)
                self.assertIn("Handoff", markdown)
                self.assertIn("acceptance", markdown.lower())
                for cell in code:
                    compile("".join(cell["source"]), f"{path.name}:cell", "exec")

    def test_all_notebook_cells_execute_in_order_without_network_calls(self):
        for path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                scope = {"__name__": "__main__"}
                with patch.dict(os.environ, {"RUN_HOSTED_CALLS": "false"}):
                    for index, cell in enumerate(notebook["cells"]):
                        if cell["cell_type"] != "code":
                            continue
                        with contextlib.redirect_stdout(io.StringIO()):
                            exec(
                                compile("".join(cell["source"]), f"{path.name}:{index}", "exec"),
                                scope,
                            )
                self.assertEqual(scope["project_deliverable"]["status"], "ready")
                self.assertTrue(scope["project_deliverable"]["artifact"])
                self.assertTrue(scope["project_summary"]["acceptance_passed"])

    def test_fixtures_are_synthetic_and_contain_no_contact_fields(self):
        for path in (ROOT / "data").glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                serialized = json.dumps(record).lower()
                self.assertNotRegex(serialized, r'"(email|phone|mobile|password|api_key)"\s*:')
                if "fictional" in record:
                    self.assertIs(record["fictional"], True)
        for path in (NOTEBOOK_DIR).glob("*.ipynb"):
            serialized = path.read_text(encoding="utf-8").lower()
            self.assertNotRegex(
                serialized,
                r"user[_-]?id|base_uri|cloudfunctions\.net|/users/|/home/|[a-z0-9_.+-]+@[a-z0-9.-]+\.[a-z]{2,}",
            )


if __name__ == "__main__":
    unittest.main()

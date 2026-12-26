"""Offline behavioral checks for the shared agent entry points."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

AGENTS = Path(__file__).resolve().parents[1]
FORMAT = "hooks/ruff_format.py"
GRAPH = "skills/graphify/scripts/graph.py"
VERIFY = "skills/verify-service/scripts/verify.py"


class AgentToolsTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "repo"
        self.root.mkdir()
        runner = patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0))
        self.run_tool = runner.start()
        self.addCleanup(runner.stop)

    def invoke(self, script: str, *args: str, stdin: str = "") -> int:
        """Run the actual entry point in a disposable checkout, without external tools."""
        path = self.root / ".agents" / script
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(AGENTS / script, path)
        with (
            patch.object(sys, "argv", [str(path), *args]),
            patch.object(sys, "stdin", StringIO(stdin)),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exc:
                return exc.code if isinstance(exc.code, int) else 1
        return 0

    def test_format_only_existing_python_in_checkout(self) -> None:
        target = self.root / "some name.py"
        outside = self.root.parent / "outside.py"
        for file in (target, outside, self.root / "notes.md"):
            file.touch()
        event = '{"files": ["some name.py", "../outside.py", "notes.md", "gone.py", null]}'
        self.assertEqual(self.invoke(FORMAT, stdin=event), 0)
        self.assertEqual(self.run_tool.call_count, 2)
        for call in self.run_tool.call_args_list:
            argv = call.args[0]
            self.assertEqual(argv[argv.index("--") + 1 :], [str(target)])

    def test_format_hook_is_best_effort_but_cli_propagates_errors(self) -> None:
        (self.root / "edited.py").touch()
        self.assertEqual(self.invoke(FORMAT, stdin="malformed"), 0)
        self.run_tool.assert_not_called()
        self.run_tool.return_value = subprocess.CompletedProcess([], 1)
        event = '{"tool_input": {"file_path": "edited.py"}}'
        self.assertEqual(self.invoke(FORMAT, stdin=event), 0)
        self.assertEqual(self.run_tool.call_count, 2)
        self.assertEqual(self.invoke(FORMAT, "edited.py"), 1)

    def test_graph_build_and_refresh_stay_local(self) -> None:
        for command in ("build", "update"):
            with self.subTest(command=command):
                self.run_tool.reset_mock()
                self.assertEqual(self.invoke(GRAPH, command), 0)
                extract, report = self.run_tool.call_args_list
                self.assertIn("--code-only", extract.args[0])
                self.assertEqual("--force" in extract.args[0], command == "build")
                self.assertIn("--no-label", report.args[0])
                self.assertEqual(report.kwargs["cwd"], self.root)
                self.assertEqual(report.kwargs["env"]["GRAPHIFY_NO_AUTO_REFRESH"], "1")

    def test_graph_missing_and_failed_lookups(self) -> None:
        self.assertEqual(self.invoke(GRAPH, "query", "missing name"), 2)
        self.run_tool.assert_not_called()
        (self.root / "graphify-out").mkdir()
        (self.root / "graphify-out/graph.json").touch()
        self.run_tool.side_effect = subprocess.CalledProcessError(4, "graphify")
        self.assertEqual(self.invoke(GRAPH, "query", "missing name"), 4)
        self.assertEqual(self.run_tool.call_args.args[0][-2:], ["query", "missing name"])

    def test_verify_validates_targets_then_collects_all_failures(self) -> None:
        for name in ("app", "backup"):
            directory = self.root / name
            directory.mkdir()
            (directory / "pyproject.toml").touch()
            (directory / "uv.lock").touch()
        self.assertEqual(self.invoke(VERIFY, "app", "../outside"), 2)
        self.run_tool.assert_not_called()
        self.run_tool.side_effect = [
            subprocess.CompletedProcess([], status) for status in [1] + [0] * 9
        ]
        self.assertEqual(self.invoke(VERIFY, "--all"), 1)
        directories = [call.kwargs["cwd"].name for call in self.run_tool.call_args_list]
        self.assertEqual(directories, ["app"] * 5 + ["backup"] * 5)

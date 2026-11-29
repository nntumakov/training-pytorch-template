import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from src.utils.io import ROOT_PATH


class StyleHookTest(unittest.TestCase):
    def test_precommit_checks_all_named_files_without_import_shadowing(self) -> None:
        config = yaml.safe_load((ROOT_PATH / ".pre-commit-config.yaml").read_text())
        hook = next(
            entry
            for repository in config["repos"]
            if repository["repo"] == "local"
            for entry in repository["hooks"]
            if entry["id"] == "python-comment-style"
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tools = root / "tools"
            tools.mkdir()
            shutil.copy2(ROOT_PATH / "tools/check_python_comments.py", tools)
            (root / ".pre-commit-config.yaml").write_text(
                yaml.safe_dump({"repos": [{"repo": "local", "hooks": [hook]}]})
            )
            subprocess.run(["git", "init", "--quiet"], cwd=root, check=True, timeout=15)

            samples = {
                "valid.py": (
                    b'#!/usr/bin/env python\r\n# coding: latin-1\r\n"""caf\xe9 #"""\r\n',
                    None,
                ),
                "token.py": (b"x = 1\r\n" * 5000 + b"x = '\xff'\r\n", 5001),
                "encoding.py": (b"# coding: base64\nx = 1\n", 1),
                "bom.py": (b"# coding: utf-16\nx = 1\n", 1),
                "unfinished.py": (b"x = 1\nx = '''begin\n", 2),
                "later.py": (b"# TODO: choose a coding: utf-8 policy\n", 1),
            }
            for filename, (content, _) in samples.items():
                (tools / filename).write_bytes(content)

            def run_hook(*files: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pre_commit",
                        "run",
                        "python-comment-style",
                        "--files",
                        *files,
                    ],
                    cwd=root,
                    env={
                        **os.environ,
                        "PATH": os.pathsep.join(
                            (str(Path(sys.executable).parent), os.environ["PATH"])
                        ),
                    },
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

            valid = run_hook("tools/valid.py")
            self.assertEqual(valid.returncode, 0, valid.stdout + valid.stderr)
            result = run_hook(*(f"tools/{name}" for name in samples))
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            for filename, (_, line) in samples.items():
                if line is not None:
                    self.assertIn(f"tools/{filename}:{line}:", result.stdout)
            self.assertNotIn("Traceback", result.stdout + result.stderr)

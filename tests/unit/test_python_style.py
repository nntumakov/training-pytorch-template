import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.check_python_comments import main, python_files, violations


class PythonStyleTest(unittest.TestCase):
    def test_project_sources_follow_comment_policy(self) -> None:
        problems = [
            f"{path}:{line}: {message}"
            for path in python_files()
            for line, message in violations(path)
        ]
        self.assertEqual(problems, [], "\n".join(problems))

    def test_strings_headers_and_directives_are_accepted(self) -> None:
        sample = (
            b"#!/usr/bin/env python\n"
            b"# coding: latin-1\n"
            b'"""The name caf\xe9 uses # as a marker."""\n'
            b"value = '# literal'\n"
            b"from sample import helper  # noqa: F401\n"
            b"answer = helper()  # ty: ignore[unresolved-reference]\n"
            b"other = helper()  # type: ignore[name-defined]\n"
            b"value = 'formatted'  # fmt: skip\n"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.py"
            for cookie in (
                b"# coding: latin-1",
                b"# -*- coding: latin-1 -*-",
                b"# vim: set fileencoding=latin-1 :",
            ):
                with self.subTest(cookie=cookie):
                    path.write_bytes(sample.replace(b"# coding: latin-1", cookie))
                    self.assertEqual(list(violations(path)), [])

    def test_ordinary_comments_and_lookalikes_have_line_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.py"
            path.write_text(
                "value = 1  # inline explanation\n"
                "# value = 2\n"
                "# noqa here\n"
                "# fmt: skip because reasons\n"
                "# coding: utf-8\n",
                encoding="utf-8",
            )
            self.assertEqual([line for line, _ in violations(path)], [1, 2, 3, 4, 5])
            output = StringIO()
            with redirect_stderr(output):
                self.assertEqual(main([str(path)]), 1)
            self.assertIn(f"{path}:1:", output.getvalue())

    def test_decoding_and_tokenization_errors_are_reported(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.py"
            for sample in (
                b"value = (\n",
                b"# coding: missing-encoding\n",
                b"value = '\xff'\n",
            ):
                with self.subTest(source=sample):
                    path.write_bytes(sample)
                    self.assertTrue(list(violations(path)))

    def test_diagnostics_use_physical_lines_and_continue_to_later_files(self) -> None:
        samples = {
            "long.py": (b"x = 1\r\n" * 5000 + b"x = '\xff'\r\n", 5001),
            "codec.py": (b"# coding: base64\nx = 1\n", 1),
            "bom.py": (b"# coding: utf-16\nx = 1\n", 1),
            "unknown.py": (b"\n# coding: missing-encoding\nx = 1\n", 2),
            "later.py": (b"\r# TODO: choose a coding: utf-8 policy\r", 2),
            "shebang.py": (b"#! Choose an interpreter later\n", 1),
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, (content, _) in samples.items():
                (root / name).write_bytes(content)
            output = StringIO()
            with redirect_stderr(output):
                self.assertEqual(main(str(root / name) for name in samples), 1)
            for name, (_, line) in samples.items():
                self.assertIn(f"{root / name}:{line}:", output.getvalue())
            self.assertNotIn("Traceback", output.getvalue())

    def test_discovery_finds_new_sources_without_git(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "src/example.py"
            source.parent.mkdir()
            source.touch()
            self.assertEqual(python_files(root), [source])

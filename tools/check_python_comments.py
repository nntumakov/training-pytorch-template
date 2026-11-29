"""Check the project's Python documentation style."""

import re
import sys
import tokenize
from collections.abc import Iterable
from io import BytesIO, StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORIES = ("src", "tests", "tools")
CODING = re.compile(
    r"#[ \t]*(?:coding[:=][ \t]*[-\w.]+"
    r"|-\*-[ \t]*coding[:=][ \t]*[-\w.]+[ \t]*-\*-"
    r"|vim:[ \t]*set[ \t]+fileencoding=[-\w.]+[ \t]*:)[ \t]*"
)
BLANK_OR_COMMENT = re.compile(r"^[ \t\f]*(?:#|[\r\n]|$)")
DIRECTIVE = re.compile(
    r"# (?:fmt: (?:off|on|skip)"
    r"|noqa: [A-Z]+\d+(?:, ?[A-Z]+\d+)*"
    r"|(?:type|ty): ignore\[[a-z][a-z0-9_-]*(?:, ?[a-z][a-z0-9_-]*)*\])"
)


def python_files(root: Path = ROOT) -> list[Path]:
    """Find first-party Python files, including new files in the working tree."""
    files = set(root.glob("*.py")) | set(root.glob("*.pyi"))
    for directory in SOURCE_DIRECTORIES:
        files.update((root / directory).rglob("*.py"))
        files.update((root / directory).rglob("*.pyi"))
    return sorted(files)


def _allowed(token: tokenize.TokenInfo, second_encoding_line: bool) -> bool:
    line, column = token.start
    if (line, column) == (1, 0) and re.match(r"#![ \t]*/\S+", token.string):
        return True
    if line == 1 or (line == 2 and second_encoding_line):
        if not token.line[:column].strip() and CODING.fullmatch(token.string):
            return True
    return DIRECTIVE.fullmatch(token.string) is not None


def violations(path: Path) -> Iterable[tuple[int, str]]:
    """Yield a diagnostic for each ordinary comment or source decoding error."""
    last_line = 0

    def read_encoding_line() -> bytes:
        nonlocal last_line
        last_line += 1
        return encoded.readline()

    try:
        raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        encoded = BytesIO(raw)
        encoding, _ = tokenize.detect_encoding(read_encoding_line)
        if b"#\n".decode(encoding) != "#\n":
            yield last_line, f"Source encoding {encoding!r} cannot decode ASCII headers"
            return
        with StringIO(raw.decode(encoding)) as source_text:
            second_encoding_line = (
                BLANK_OR_COMMENT.match(source_text.readline()) is not None
            )
            source_text.seek(0)
            for token in tokenize.generate_tokens(source_text.readline):
                last_line = token.start[0]
                if token.type == tokenize.COMMENT and not _allowed(
                    token, second_encoding_line
                ):
                    yield (
                        last_line,
                        "Use a docstring or developer documentation for explanations",
                    )
                elif token.type == tokenize.ERRORTOKEN and not token.string.isspace():
                    yield last_line, f"Unexpected token {token.string!r}"
    except tokenize.TokenError as error:
        message, (line, _) = error.args
        yield line, message
    except SyntaxError as error:
        yield error.lineno or max(last_line, 1), error.msg
    except UnicodeDecodeError as error:
        yield error.object[: error.start].count(b"\n") + 1, str(error)
    except (LookupError, UnicodeError, OSError) as error:
        yield max(last_line, 1), str(error)


def main(paths: Iterable[str]) -> int:
    """Check the named files or all first-party Python files."""
    selected = [Path(path) for path in paths] or python_files()
    failed = False
    for path in selected:
        for line, message in violations(path):
            print(f"{path}:{line}: {message}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

import json
from collections import OrderedDict
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from filelock import FileLock, Timeout

ROOT_PATH = Path(__file__).absolute().resolve().parent.parent.parent


@contextmanager
def directory_lock(
    directory: Path, *, blocking: bool = True
) -> Generator[None, None, None]:
    """Hold the directory's sibling lock for the lifetime of the context."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(directory.with_name(f".{directory.name}.lock"))
    try:
        lock.acquire(timeout=-1 if blocking else 0)
    except Timeout as error:
        raise ValueError(f"Directory is already in use: {directory}") from error
    try:
        yield
    finally:
        lock.release()


def read_json(fname: str | Path) -> Any:
    """
    Read the given json file.

    Args:
        fname (str): filename of the json file.
    Returns:
        json (list[OrderedDict] | OrderedDict): loaded json.
    """
    fname = Path(fname)
    with fname.open("rt") as handle:
        return json.load(handle, object_hook=OrderedDict)


def write_json(content: object, fname: str | Path, *, atomic: bool = False) -> None:
    """
    Write the content to the given json file.

    Args:
        content (Any JSON-friendly): content to write.
        fname (str): filename of the json file.
    """
    fname = Path(fname)
    if atomic:
        with NamedTemporaryFile(dir=fname.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            write_json(content, temporary)
            temporary.replace(fname)
        finally:
            temporary.unlink(missing_ok=True)
        return
    with fname.open("wt") as handle:
        json.dump(content, handle, indent=4, sort_keys=False)

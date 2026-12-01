from collections.abc import Generator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from logging import DEBUG, INFO, Formatter, Handler, Logger, LogRecord, StreamHandler
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import RLock
from uuid import uuid4

from src.logger.abstract import BaseWriter
from src.logger.composed import ComposedLogger
from src.logger.events import EventValue, RunEvent

_SUBSCRIPTIONS_LOCK = RLock()


class _RunLogger(Logger):
    def __init__(self, name: str) -> None:
        super().__init__(name, level=DEBUG)
        self.propagate = False
        self.unsupported: dict[int, BaseWriter] = {}


@contextmanager
def run_logger(
    name: str, *, context: Mapping[str, EventValue] | None = None
) -> Generator[Logger]:
    """Send one invocation's application diagnostics to stderr in isolation."""
    logger = _RunLogger(name)
    invocation_id = uuid4().hex

    def add_context(record: LogRecord) -> bool:
        record.run_context = {**(context or {}), "invocation_id": invocation_id}
        return True

    logger.addFilter(add_context)
    stream = StreamHandler()
    stream.setLevel(INFO)
    stream.setFormatter(
        Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%H:%M:%S"
        )
    )
    with _attached(logger, stream):
        yield logger


@contextmanager
def run_file(logger: Logger, directory: Path) -> Generator[None]:
    """Attach the rotating diagnostic file after its directory is ready."""
    handler = RotatingFileHandler(
        directory / "info.log", maxBytes=10 * 1024**2, backupCount=20, encoding="utf8"
    )
    handler.setFormatter(Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    with _attached(logger, handler):
        yield


@contextmanager
def _attached(logger: Logger, handler: Handler) -> Generator[None]:
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


class _WriterHandler(Handler):
    def __init__(self, logger: Logger) -> None:
        super().__init__(INFO)
        self.logger = logger
        self.subscriptions: dict[object, tuple[BaseWriter, ...]] = {}
        self.unsupported: dict[int, BaseWriter] = (
            logger.unsupported if isinstance(logger, _RunLogger) else {}
        )
        self._exception_formatter = Formatter()
        self._delivering = False

    def emit(self, record: LogRecord) -> None:
        if self._delivering or getattr(record, "writer_internal", False):
            return
        try:
            event: RunEvent = {
                "timestamp": datetime.fromtimestamp(
                    record.created, timezone.utc
                ).isoformat(),
                "name": getattr(record, "event_name", "diagnostic"),
                "level": record.levelname,
                "fields": getattr(record, "event_fields", {}),
                "logger": record.name,
                "message": record.getMessage(),
                "context": getattr(record, "run_context", {}),
            }
            if record.exc_info:
                event["exception"] = self._exception_formatter.formatException(
                    record.exc_info
                )
        except Exception:
            self.logger.warning(
                "Could not format diagnostic record",
                exc_info=True,
                extra={"writer_internal": True},
            )
            return
        self._delivering = True
        try:
            with _SUBSCRIPTIONS_LOCK:
                destinations = {
                    id(child): child
                    for children in self.subscriptions.values()
                    for child in children
                }
            for child in destinations.values():
                self._deliver(child, event)
        finally:
            self._delivering = False

    def _deliver(self, child: BaseWriter, event: RunEvent) -> None:
        if id(child) in self.unsupported:
            return
        warn = {"writer_internal": True}
        try:
            store = getattr(child, "add_event", None)
            if store is None:
                raise NotImplementedError
            store(deepcopy(event))
        except NotImplementedError:
            self.unsupported[id(child)] = child
            self.logger.warning(
                "%s does not support diagnostic logs",
                type(child).__name__,
                extra=warn,
            )
        except Exception:
            self.logger.warning(
                "Could not persist diagnostic %s through %s",
                event["name"],
                type(child).__name__,
                exc_info=True,
                extra=warn,
            )


@contextmanager
def writer_diagnostics(logger: Logger, writer: BaseWriter) -> Generator[None]:
    """Route records to a borrowed writer without closing or attaching it twice."""
    token = object()
    destinations = (
        tuple(writer.destinations())
        if isinstance(writer, ComposedLogger)
        else (writer,)
    )
    with _SUBSCRIPTIONS_LOCK:
        handler = next(
            (item for item in logger.handlers if isinstance(item, _WriterHandler)), None
        )
        if handler is None:
            handler = _WriterHandler(logger)
            logger.addHandler(handler)
        handler.subscriptions[token] = destinations
    try:
        yield
    finally:
        with _SUBSCRIPTIONS_LOCK:
            del handler.subscriptions[token]
            detach = not handler.subscriptions
            if detach:
                logger.removeHandler(handler)
        if detach:
            handler.close()


@contextmanager
def writer_session(
    writer: BaseWriter, logger: Logger, directory: Path | None = None
) -> Generator[None]:
    """Bind, dispatch, and close while preserving the original workflow error."""
    try:
        if directory is not None:
            bind_output = getattr(writer, "bind_output", None)
            if bind_output is not None:
                bind_output(directory)
        with writer_diagnostics(logger, writer):
            yield
    except BaseException as error:
        finish = getattr(writer, "mark_failed", None)
        if finish is not None:
            try:
                finish(interrupted=isinstance(error, KeyboardInterrupt))
            except BaseException:
                logger.exception("Writer status update failed")
        try:
            writer.close()
        except BaseException:
            logger.exception("Writer cleanup failed after workflow failed")
        raise
    else:
        try:
            writer.close()
        except BaseException:
            logger.exception("Writer cleanup failed after workflow completed")
            raise

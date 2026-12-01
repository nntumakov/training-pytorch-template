from collections.abc import Generator, Mapping
from contextlib import contextmanager
from logging import ERROR, INFO, WARNING, Logger
from time import monotonic
from typing import TypedDict

EventValue = str | int | float | bool | None


class _RecordDetails(TypedDict, total=False):
    logger: str
    message: str
    context: dict[str, EventValue]
    exception: str


class RunEvent(_RecordDetails):
    timestamp: str
    name: str
    level: str
    fields: dict[str, EventValue]


def emit_event(
    logger: Logger,
    name: str,
    *,
    level: int = INFO,
    **fields: EventValue,
) -> None:
    """Publish one named record with structured fields."""
    _publish(logger, name, fields, level=level)


def _publish(
    logger: Logger,
    name: str,
    fields: Mapping[str, EventValue],
    *,
    level: int = INFO,
    exc_info: bool = False,
) -> None:
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.log(
        level,
        "%s%s",
        name,
        f" {details}" if details else "",
        extra={"event_name": name, "event_fields": dict(fields)},
        exc_info=exc_info,
    )


@contextmanager
def run_stage(
    logger: Logger, name: str, **fields: EventValue
) -> Generator[dict[str, EventValue]]:
    """Report the outcome and elapsed time, with optional completion fields."""
    started = monotonic()
    outcome: dict[str, EventValue] = {}
    try:
        _publish(logger, f"{name}.started", fields)
        yield outcome
    except BaseException as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        fields.update(
            error=type(error).__name__,
            elapsed_ms=round((monotonic() - started) * 1000, 3),
        )
        _publish(
            logger,
            f"{name}.{'interrupted' if interrupted else 'failed'}",
            fields,
            level=WARNING if interrupted else ERROR,
            exc_info=True,
        )
        raise
    else:
        fields.update(outcome, elapsed_ms=round((monotonic() - started) * 1000, 3))
        _publish(logger, f"{name}.completed", fields)

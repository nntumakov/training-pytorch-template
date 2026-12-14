from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from logging import Logger
from pathlib import Path
from typing import TYPE_CHECKING, Any

from torch import Tensor

from src.logger.abstract import BaseWriter, ImageData
from src.logger.events import RunEvent

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from pandas import DataFrame

WriterFactory = Callable[[Logger, dict[str, Any]], BaseWriter]


class ComposedLogger(BaseWriter):
    """Send the same events to a sequence of independently configured writers."""

    def __init__(
        self,
        logger: Logger | BaseWriter | None = None,
        project_config: dict[str, Any] | BaseWriter | None = None,
        *additional_writers: BaseWriter,
        writers: Sequence[BaseWriter | WriterFactory] | None = None,
        **options: object,
    ) -> None:
        if isinstance(logger, BaseWriter):
            if writers is not None or isinstance(project_config, dict):
                raise TypeError(
                    "Pass writer instances or a configured writers sequence"
                )
            initial = (logger,) if project_config is None else (logger, project_config)
            writers = (*initial, *additional_writers)
            logger, project_config = None, None
        elif isinstance(project_config, BaseWriter) or additional_writers:
            raise TypeError(
                "Positional writing destinations must all be writer instances"
            )
        if writers is None:
            raise TypeError("ComposedLogger requires writers")
        self.writers: list[BaseWriter] = []
        self._closed = False
        try:
            for item in writers:
                writer = (
                    item
                    if isinstance(item, BaseWriter)
                    else item(
                        logger or Logger(__name__), deepcopy(project_config or {})
                    )
                )
                if all(writer is not existing for existing in self.writers):
                    self.writers.append(writer)
        except BaseException as error:
            try:
                self.mark_failed(interrupted=isinstance(error, KeyboardInterrupt))
            except BaseException:
                if logger is not None:
                    logger.exception(
                        "Writer status update failed during composed setup"
                    )
            try:
                self.close()
            except BaseException:
                if logger is not None:
                    logger.exception(
                        "Writer cleanup failed during composed logger setup"
                    )
            raise

    def _dispatch(
        self, operation: Callable[[BaseWriter], None], *, optional: bool = False
    ) -> None:
        if self._closed:
            raise RuntimeError("ComposedLogger is closed")
        failure: Exception | None = None
        supported = False
        unsupported: NotImplementedError | None = None
        for writer in self.destinations():
            try:
                operation(writer)
                supported = True
            except NotImplementedError as error:
                if not optional and failure is None:
                    failure = error
                elif unsupported is None:
                    unsupported = error
            except Exception as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure
        if not supported and unsupported is not None:
            raise unsupported

    def bind_output(self, directory: Path) -> None:
        self._dispatch(lambda writer: writer.bind_output(directory))

    def set_step(self, step: int, mode: str = "train") -> None:
        self.step, self.mode = step, mode
        for writer in self._components():
            if isinstance(writer, ComposedLogger):
                writer.step, writer.mode = step, mode
        self._dispatch(lambda writer: writer.set_step(step, mode))

    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        self._dispatch(lambda writer: writer.add_scalar(scalar_name, scalar))

    def add_scalars(self, scalars: Mapping[str, float]) -> None:
        self._dispatch(lambda writer: writer.add_scalars(scalars))

    def add_checkpoint(self, checkpoint_path: str, save_dir: str) -> None:
        self._dispatch(lambda writer: writer.add_checkpoint(checkpoint_path, save_dir))

    def add_image(self, image_name: str, image: ImageData) -> None:
        self._dispatch(
            lambda writer: writer.add_image(image_name, image), optional=True
        )

    def add_audio(
        self, audio_name: str, audio: Tensor, sample_rate: int | None = None
    ) -> None:
        self._dispatch(
            lambda writer: writer.add_audio(audio_name, audio, sample_rate),
            optional=True,
        )

    def add_histogram(
        self, hist_name: str, values_for_hist: Tensor, bins: int | str | None = None
    ) -> None:
        self._dispatch(
            lambda writer: writer.add_histogram(hist_name, values_for_hist, bins),
            optional=True,
        )

    def add_text(self, text_name: str, text: str) -> None:
        self._dispatch(lambda writer: writer.add_text(text_name, text), optional=True)

    def add_table(self, table_name: str, table: DataFrame) -> None:
        self._dispatch(
            lambda writer: writer.add_table(table_name, table), optional=True
        )

    def add_pr_curve(self, curve_name: str, curve: object) -> None:
        self._dispatch(
            lambda writer: writer.add_pr_curve(curve_name, curve), optional=True
        )

    def add_embedding(self, embedding_name: str, embedding: Tensor) -> None:
        self._dispatch(
            lambda writer: writer.add_embedding(embedding_name, embedding),
            optional=True,
        )

    def add_plot(self, name: str, figure: Figure) -> None:
        self._dispatch(lambda writer: writer.add_plot(name, figure), optional=True)

    def add_json(self, name: str, data: object) -> None:
        self._dispatch(lambda writer: writer.add_json(name, data))

    def destinations(self) -> Iterator[BaseWriter]:
        """Yield unique writer instances in configured order."""
        for writer in self._components():
            if not isinstance(writer, ComposedLogger):
                yield writer

    def _components(self) -> Iterator[BaseWriter]:
        visited = {id(self)}

        def walk(composition: ComposedLogger) -> Iterator[BaseWriter]:
            for writer in composition.writers:
                if id(writer) in visited:
                    continue
                visited.add(id(writer))
                yield writer
                if isinstance(writer, ComposedLogger):
                    yield from walk(writer)

        yield from walk(self)

    def add_event(self, event: RunEvent) -> None:
        self._dispatch(lambda writer: writer.add_event(event), optional=True)

    def mark_failed(self, *, interrupted: bool) -> None:
        self._dispatch(lambda writer: writer.mark_failed(interrupted=interrupted))

    def close(self) -> None:
        if self._closed:
            return
        writers = tuple(self._components())
        self._closed = True
        destinations = []
        for writer in writers:
            if isinstance(writer, ComposedLogger):
                writer._closed = True
            else:
                destinations.append(writer)
        failure: BaseException | None = None
        for writer in reversed(destinations):
            try:
                writer.close()
            except BaseException as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure

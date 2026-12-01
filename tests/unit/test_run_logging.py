import json
import unittest
from contextlib import ExitStack, redirect_stderr
from io import StringIO
from logging import INFO, StreamHandler, getLogger
from pathlib import Path
from tempfile import TemporaryDirectory

from src.logger import ComposedLogger, LocalLogger
from src.logger.events import RunEvent, emit_event, run_stage
from src.logger.runtime import run_file, run_logger, writer_diagnostics
from tests.support import RecordingWriter


class RecoveringWriter(RecordingWriter):
    """Fail one diagnostic delivery and retain subsequent events."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[RunEvent] = []
        self.attempts = 0

    def add_event(self, event: RunEvent) -> None:
        self.attempts += 1
        if self.attempts == 1:
            raise OSError("tracking unavailable")
        self.events.append(event)


class RunLoggingTest(unittest.TestCase):
    def test_bad_message_format_does_not_break_the_log_stream(self) -> None:
        writer = RecoveringWriter()
        writer.attempts = 1
        stderr = StringIO()
        with (
            redirect_stderr(stderr),
            run_logger("workflow") as logger,
            writer_diagnostics(logger, writer),
        ):
            logger.info("invalid %d", "word")
            logger.info("next record")
        self.assertIn("Could not format diagnostic record", stderr.getvalue())
        self.assertEqual([event["message"] for event in writer.events], ["next record"])

    def test_removing_one_subscription_keeps_the_other_attached(self) -> None:
        first, second = RecoveringWriter(), RecoveringWriter()
        first.attempts = second.attempts = 1
        with (
            redirect_stderr(StringIO()),
            run_logger("workflow") as logger,
            ExitStack() as earlier,
            ExitStack() as later,
        ):
            earlier.enter_context(writer_diagnostics(logger, first))
            later.enter_context(writer_diagnostics(logger, second))
            emit_event(logger, "both")
            earlier.close()
            emit_event(logger, "second")
        self.assertEqual([event["name"] for event in first.events], ["both"])
        self.assertEqual([event["name"] for event in second.events], ["both", "second"])

    def test_one_stream_reaches_each_destination_and_keeps_caller_handlers(
        self,
    ) -> None:
        stderr, caller_output = StringIO(), StringIO()
        root = getLogger()
        root_handler = StreamHandler(caller_output)
        root_handler.setLevel(INFO)
        root.addHandler(root_handler)
        self.addCleanup(root.removeHandler, root_handler)
        original = root.handlers[:]
        unsupported = RecordingWriter()
        recovering = RecoveringWriter()
        local = LocalLogger()
        writer = ComposedLogger(
            ComposedLogger(unsupported, local), recovering, unsupported, local
        )

        with TemporaryDirectory() as directory, redirect_stderr(stderr):
            path = Path(directory)
            local.bind_output(path)
            with (
                run_logger("workflow", context={"run_id": "example"}) as logger,
                run_file(logger, path),
            ):
                with (
                    writer_diagnostics(logger, writer),
                    writer_diagnostics(logger, local),
                ):
                    logger.debug("batch detail")
                    emit_event(logger, "fit.started", split="train")
                    logger.info("ordinary %s", "record")
                    failure = ValueError("invalid partition")
                    with self.assertRaises(ValueError) as caught:
                        with run_stage(logger, "validation", split="val"):
                            raise failure
                    self.assertIs(caught.exception, failure)
                with writer_diagnostics(logger, unsupported):
                    logger.info("detached and reattached")

            records = [
                json.loads(line)
                for line in (path / "events.jsonl").read_text().splitlines()
            ]
            file_output = (path / "info.log").read_text()

        self.assertEqual(root.handlers, original)
        self.assertEqual(caller_output.getvalue(), "")
        self.assertEqual(stderr.getvalue().count("does not support diagnostic logs"), 1)
        self.assertEqual(stderr.getvalue().count("Could not persist diagnostic"), 1)
        self.assertEqual(stderr.getvalue().count("ordinary record"), 1)
        self.assertIn("batch detail", file_output)
        self.assertNotIn("batch detail", stderr.getvalue())
        self.assertEqual(
            [record["name"] for record in records],
            ["fit.started", "diagnostic", "validation.started", "validation.failed"],
        )
        self.assertEqual(records[1]["message"], "ordinary record")
        self.assertEqual(records[1]["logger"], "workflow")
        self.assertEqual(records[1]["context"]["run_id"], "example")
        self.assertEqual(
            len({record["context"]["invocation_id"] for record in records}), 1
        )
        self.assertIn("ValueError: invalid partition", records[-1]["exception"])
        self.assertGreaterEqual(records[-1]["fields"]["elapsed_ms"], 0)
        self.assertEqual(recovering.events, records[1:])

    def test_keyboard_interrupt_records_one_terminal_event(self) -> None:
        writer = RecoveringWriter()
        writer.attempts = 1
        with (
            redirect_stderr(StringIO()),
            run_logger("workflow") as logger,
            writer_diagnostics(logger, writer),
        ):
            with self.assertRaises(KeyboardInterrupt):
                with run_stage(logger, "trial", trial=7):
                    raise KeyboardInterrupt
        self.assertEqual(
            [event["name"] for event in writer.events],
            ["trial.started", "trial.interrupted"],
        )
        self.assertEqual(writer.events[-1]["fields"]["trial"], 7)

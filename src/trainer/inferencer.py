from re import fullmatch

from src.datasets.utils.collate import Batch
from src.metrics.tracker import BaseMetricTracker
from src.trainer.abstract import BaseInferencer
from src.trainer.checkpoint import write_checkpoint


class Inferencer(BaseInferencer):
    """Evaluate a fitted classifier and optionally export class predictions."""

    def process_batch(
        self,
        batch_idx: int,
        batch: Batch,
        metrics: BaseMetricTracker | None,
        part: str,
        *,
        sample_offset: int | None = None,
    ) -> Batch:
        """Run classification and optionally export one prediction per sample."""
        batch = self.prepare_batch(batch)

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            metrics.update_batch(batch)

        if self.save_path is not None:
            predictions = batch["logits"].argmax(dim=-1).cpu()
            labels = batch["labels"].detach().cpu()
            if sample_offset is None:
                batch_size = self.evaluation_dataloaders[part].batch_size
                if batch_size is None:
                    raise ValueError("Provide sample_offset for a custom batch sampler")
                sample_offset = batch_idx * batch_size
            for output_id, (prediction, label) in enumerate(
                zip(predictions, labels, strict=True), start=sample_offset
            ):
                output = {"pred_label": prediction.clone(), "label": label.clone()}
                write_checkpoint(
                    output, self.save_path / part / f"output_{output_id}.pth"
                )

        return batch

    def _prediction_count(self, batch: Batch) -> int:
        return batch["logits"].shape[0]

    def _finish_export(self, part: str, sample_count: int) -> None:
        assert self.save_path is not None
        for path in (self.save_path / part).glob("output_*.pth"):
            match = fullmatch(r"output_(0|[1-9][0-9]*)\.pth", path.name)
            if (
                match
                and int(match[1]) >= sample_count
                and (path.is_file() or path.is_symlink())
            ):
                path.unlink()

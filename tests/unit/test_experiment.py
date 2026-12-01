import unittest
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from statistics import mean

from src.experiments import (
    BaseExperiment,
)


@dataclass
class Ensemble:
    predictors: tuple[Callable[[float], float], ...]

    def predict(self, value: float) -> float:
        return mean(predictor(value) for predictor in self.predictors)


class EnsembleExperiment(BaseExperiment[Ensemble]):
    def _fit(self) -> Ensemble:
        self.calls = ["fit"]

        def fit(values: tuple[float, ...]) -> Callable[[float], float]:
            offset = mean(values)
            return lambda value: value + offset

        return Ensemble((fit((1, 3)), fit((5, 7))))

    def _evaluate(self, model: Ensemble) -> Mapping[str, float]:
        self.calls.append("evaluate")
        self.evaluated_model = model
        return {"absolute_error": abs(model.predict(1) - 5)}


class BaseExperimentTest(unittest.TestCase):
    def test_custom_ensemble_is_evaluated_and_returned_in_memory(self) -> None:
        experiment = EnsembleExperiment()
        result = experiment.run()

        self.assertIs(result.model, experiment.evaluated_model)
        self.assertEqual(result.metrics, {"absolute_error": 0.0})
        self.assertEqual(experiment.calls, ["fit", "evaluate"])

    def test_fit_failure_escapes_without_evaluation(self) -> None:
        failure = RuntimeError("fit failed")

        class FailedExperiment(EnsembleExperiment):
            def _fit(self) -> Ensemble:
                raise failure

            def _evaluate(self, model: Ensemble) -> Mapping[str, float]:
                raise AssertionError("Failed fits cannot be evaluated")

        with self.assertRaises(RuntimeError) as caught:
            FailedExperiment().run()
        self.assertIs(caught.exception, failure)

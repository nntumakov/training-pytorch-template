import unittest
from importlib import import_module
from inspect import isabstract

from src.trainer import BaseInferencer, BaseTrainer, Inferencer, Trainer


class ComponentExportsTest(unittest.TestCase):
    def test_base_classes_are_exported_by_their_component_packages(self) -> None:
        components = (
            ("src.datasets", "BaseDataset"),
            ("src.experiments", "BaseExperiment"),
            ("src.logger", "BaseWriter"),
            ("src.loss", "BaseLoss"),
            ("src.metrics", "BaseMetric"),
            ("src.metrics", "PartitionMetric"),
            ("src.metrics.tracker", "BaseMetricTracker"),
            ("src.model", "BaseModel"),
            ("src.trainer", "BaseInferencer"),
            ("src.trainer", "BaseTrainer"),
        )
        for package_name, class_name in components:
            with self.subTest(package=package_name, name=class_name):
                package = import_module(package_name)
                self.assertIn(class_name, package.__all__)
                component = getattr(package, class_name)
                self.assertEqual(component.__module__, f"{package_name}.abstract")

    def test_trainer_and_inferencer_require_task_specific_steps(self) -> None:
        for base, implementation in (
            (BaseTrainer, Trainer),
            (BaseInferencer, Inferencer),
        ):
            with self.subTest(base=base.__name__):
                self.assertTrue(isabstract(base))
                self.assertTrue(issubclass(implementation, base))
                self.assertFalse(isabstract(implementation))

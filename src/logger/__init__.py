from importlib import import_module
from typing import TYPE_CHECKING, Any

from src.logger.abstract import BaseWriter
from src.logger.composed import ComposedLogger
from src.logger.local import LocalLogger

if TYPE_CHECKING:
    from src.logger.cometml import CometMLWriter
    from src.logger.mlflow import MLflowLogger
    from src.logger.utils import setup_logging
    from src.logger.wandb import WandBWriter

__all__ = [
    "BaseWriter",
    "CometMLWriter",
    "ComposedLogger",
    "LocalLogger",
    "MLflowLogger",
    "WandBWriter",
    "setup_logging",
]

_BACKENDS = {
    "CometMLWriter": "src.logger.cometml",
    "MLflowLogger": "src.logger.mlflow",
    "setup_logging": "src.logger.utils",
    "WandBWriter": "src.logger.wandb",
}


def __getattr__(name: str) -> Any:
    """Resolve optional integrations only when a caller requests them."""
    if name not in _BACKENDS:
        raise AttributeError(name)
    value = getattr(import_module(_BACKENDS[name]), name)
    globals()[name] = value
    return value

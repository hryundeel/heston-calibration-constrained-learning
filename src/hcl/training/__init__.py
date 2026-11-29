"""The single training procedure: one loop, two objectives selected by lam."""

from hcl.training.loop import TrainResult, train
from hcl.training.losses import market_loss, parameter_loss

__all__ = ["TrainResult", "market_loss", "parameter_loss", "train"]

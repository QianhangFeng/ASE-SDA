import logging
import math

from torch.optim.lr_scheduler import LambdaLR
from torch.optim.optimizer import Optimizer

pylog = logging.getLogger(__name__)


class CosDecayScheduler(LambdaLR):
    def __init__(
        self,
        optimizer: Optimizer,
        n_steps: int,
        last_epoch: int = -1,
    ) -> None:
        super().__init__(
            optimizer=optimizer,
            lr_lambda=CosDecayRule(n_steps),
            last_epoch=last_epoch,
        )


class CosDecayRule:
    # Note : use class instead of function for scheduler rules to become pickable for multiple-GPU with Lightning
    def __init__(self, n_steps: int) -> None:
        if n_steps < 0:
            raise ValueError(
                f"Invalid argument {n_steps=} < 0 in {self.__class__.__name__}."
            )
        elif n_steps == 0:
            pylog.warning(
                f"Replacing {n_steps=} by n_steps=1 in {self.__class__.__name__}."
            )
            n_steps = max(n_steps, 1)
        super().__init__()
        self.n_steps = n_steps

    def __call__(self, step: int) -> float:
        step = min(step, self.n_steps - 1)
        return 0.5 * (1.0 + math.cos(math.pi * step / self.n_steps))


def build_scheduler(optimizer, options, *, interval, total_iterations):
    """Build a configured schedule while retaining each parameter group's base LR.

    Warmup runs for the configured number of epochs or optimizer steps. Its
    first iteration uses base_lr / (warmup_length + 1), rising linearly to
    base_lr before the configured cosine or step schedule begins. Lightning
    persists the composite scheduler state in its checkpoints.
    """
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, StepLR

    if interval not in {"epoch", "step"}:
        raise ValueError(f"Unsupported scheduler_interval {interval!r}; use 'epoch' or 'step'.")
    name = str(options.get("scheduler", "cosine")).lower()
    if name not in {"cosine", "step"}:
        raise ValueError(f"Unsupported scheduler {name!r}; use 'cosine' or 'step'.")
    if total_iterations <= 0:
        raise ValueError("The scheduler requires a positive number of training iterations.")
    warmup_key = "warmup_epochs" if interval == "epoch" else "warmup_steps"
    warmup_length = int(options.get(warmup_key, 0))
    if warmup_length < 0 or warmup_length >= total_iterations:
        raise ValueError(
            f"{warmup_key} must be non-negative and less than the number of training iterations."
        )

    if name == "cosine":
        minimum_lr = float(options.get("min_lr", 0.0))
        if minimum_lr < 0 or any(minimum_lr > group["lr"] for group in optimizer.param_groups):
            raise ValueError("min_lr must be non-negative and no greater than every group base LR.")
        main_scheduler = CosineAnnealingLR(
            optimizer, T_max=total_iterations - warmup_length, eta_min=minimum_lr
        )
    else:
        step_size = int(options.get("step_size", 10))
        gamma = float(options.get("gamma", 0.1))
        if step_size <= 0 or not 0 < gamma <= 1:
            raise ValueError("StepLR requires step_size > 0 and 0 < gamma <= 1.")
        main_scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    if warmup_length == 0:
        return main_scheduler
    warmup = LinearLR(
        optimizer,
        start_factor=1.0 / (warmup_length + 1),
        end_factor=1.0,
        total_iters=warmup_length,
    )
    return SequentialLR(
        optimizer, schedulers=[warmup, main_scheduler], milestones=[warmup_length]
    )

import math
from collections.abc import Mapping

from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingLR,
    LambdaLR,
    LinearLR,
    SequentialLR,
    StepLR,
)


_SCHEDULER_OPTIONS = {
    "constant": set(),
    "cosine": {"min_lr", "min_lr_factor"},
    "step": {"step_size", "gamma"},
}


def _check_keys(options, allowed, name):
    if not isinstance(options, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    unknown = options.keys() - allowed
    if unknown:
        keys = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"Unsupported {name} setting(s): {keys}.")


def _number(options, key, default, *, minimum, maximum=None, include_minimum=True):
    value = options.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number.")
    if value < minimum or (value == minimum and not include_minimum) or (
        maximum is not None and value > maximum
    ):
        lower_bound = "at least" if include_minimum else "greater than"
        upper_bound = f" and at most {maximum}" if maximum is not None else ""
        raise ValueError(f"{key} must be {lower_bound} {minimum}{upper_bound}.")
    return float(value)


def _integer(options, key, default, *, minimum):
    value = options.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}.")
    return value


def normalize_scheduler(options):
    """Validate the scheduler mapping and make its defaults explicit."""
    if not isinstance(options, Mapping):
        raise ValueError("optim_args.scheduler must be a mapping.")

    kind = options.get("type", "cosine")
    if kind not in ("constant", "cosine", "step"):
        raise ValueError(f"Unsupported scheduler type {kind!r}; use constant, cosine, or step.")
    interval = options.get("interval", "epoch")
    if interval not in ("epoch", "step"):
        raise ValueError(f"Unsupported scheduler interval {interval!r}; use epoch or step.")
    _check_keys(options, {"type", "interval", "warmup"} | _SCHEDULER_OPTIONS[kind], "scheduler")

    warmup = options.get("warmup", {})
    _check_keys(warmup, {"enabled", "duration", "start_factor"}, "scheduler warmup")
    enabled = warmup.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("scheduler warmup enabled must be a boolean.")
    duration = _integer(warmup, "duration", 0, minimum=int(enabled))
    start_factor = _number(
        warmup, "start_factor", 1.0 / (duration + 1),
        minimum=0.0, maximum=1.0, include_minimum=False,
    )
    result = {
        "type": kind,
        "interval": interval,
        "warmup": {"enabled": enabled, "duration": duration, "start_factor": start_factor},
    }

    if kind == "cosine":
        if "min_lr_factor" in options:
            if "min_lr" in options:
                raise ValueError("Specify either min_lr or min_lr_factor, not both.")
            result["min_lr_factor"] = _number(
                options, "min_lr_factor", 0.0, minimum=0.0, maximum=1.0
            )
        else:
            result["min_lr"] = _number(options, "min_lr", 0.0, minimum=0.0)
    elif kind == "step":
        result["step_size"] = _integer(options, "step_size", 10, minimum=1)
        result["gamma"] = _number(
            options, "gamma", 0.1, minimum=0.0, maximum=1.0, include_minimum=False
        )
    return result


class _CosineFloorFactor:
    """A checkpointable LambdaLR rule for a proportional floor in every group."""

    def __init__(self, duration, floor):
        self.duration = duration
        self.floor = floor

    def __call__(self, iteration):
        fraction = min(iteration, self.duration) / self.duration
        decay = (1.0 + math.cos(math.pi * fraction)) / 2.0
        return self.floor + (1.0 - self.floor) * decay


class _ClampedCosineAnnealingLR(CosineAnnealingLR):
    """Keep the decay floor when a resumed run exceeds its original budget."""

    def get_lr(self):
        if self.last_epoch >= self.T_max:
            return self._get_closed_form_lr()
        return super().get_lr()

    def _get_closed_form_lr(self):
        # No new state fields: existing CosineAnnealingLR checkpoints can load here.
        if self.last_epoch >= self.T_max:
            return [base_lr * 0 + self.eta_min for base_lr in self.base_lrs]
        return super()._get_closed_form_lr()


def build_scheduler(optimizer, options, *, interval, total_iterations):
    """Build a schedule without changing any group's configured base LR."""
    options = normalize_scheduler(options)
    if interval != options["interval"]:
        raise ValueError("Scheduler interval does not match the configured interval.")
    if total_iterations <= 0:
        raise ValueError("The scheduler requires a positive number of training iterations.")

    warmup_config = options["warmup"]
    warmup_duration = warmup_config["duration"] if warmup_config["enabled"] else 0
    if warmup_duration >= total_iterations:
        raise ValueError("Warmup duration must be less than the number of training iterations.")

    kind = options["type"]
    if kind == "constant":
        main_scheduler = ConstantLR(optimizer, factor=1.0, total_iters=0)
    elif kind == "step":
        main_scheduler = StepLR(optimizer, step_size=options["step_size"], gamma=options["gamma"])
    else:
        duration = total_iterations - warmup_duration
        if "min_lr_factor" in options:
            main_scheduler = LambdaLR(
                optimizer, lr_lambda=_CosineFloorFactor(duration, options["min_lr_factor"])
            )
        else:
            minimum_lr = options["min_lr"]
            if any(minimum_lr > group["lr"] for group in optimizer.param_groups):
                raise ValueError("min_lr must be no greater than every group base LR.")
            main_scheduler = _ClampedCosineAnnealingLR(
                optimizer, T_max=duration, eta_min=minimum_lr
            )

    if warmup_duration == 0:
        return main_scheduler
    warmup = LinearLR(
        optimizer,
        start_factor=warmup_config["start_factor"],
        end_factor=1.0,
        total_iters=warmup_duration,
    )
    return SequentialLR(
        optimizer, schedulers=[warmup, main_scheduler], milestones=[warmup_duration]
    )

"""Resolve and validate optimizer and fit settings before starting a run."""

from collections.abc import Mapping
from math import isfinite

from tools.schedulers import normalize_scheduler


def _number(value, key, *, minimum=0, strict=False):
    if (type(value) not in (int, float) or not isfinite(value)
            or value < minimum or (strict and value == minimum)):
        bound = 'greater than' if strict else 'at least'
        raise ValueError(f"{key} must be a finite number {bound} {minimum}.")
    return float(value)


def _integer(value, key, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}.")


def _legacy_scheduler(options, scheduler):
    interval = options.get("scheduler_interval", "epoch")
    warmup_key = "warmup_steps" if interval == "step" else "warmup_epochs"
    duration = options.get(warmup_key, 0)
    _integer(duration, f"optim_args.{warmup_key}", minimum=0)
    result = {"type": scheduler, "interval": interval}
    if duration:
        result["warmup"] = {
            "enabled": True, "duration": duration, "start_factor": 1 / (duration + 1),
        }
    if scheduler == "cosine":
        result["min_lr"] = options.get("min_lr", 0.0)
    elif scheduler == "step":
        result.update(step_size=options.get("step_size", 10), gamma=options.get("gamma", 0.1))
    return result


def resolve_optimizer(options, *, fitting=True):
    if not isinstance(options, Mapping):
        raise ValueError("optim_args must be a mapping.")
    options = dict(options)
    if "optimizer_name" in options:
        name = options.pop("optimizer_name")
        if fitting and (not isinstance(name, str) or name.lower() != "adamw"):
            raise ValueError("Only AdamW is supported. To start from weights of a different optimizer, "
                             "use --init-weights with an AdamW configuration.")
    for key in ("momentum", "data_size"):
        options.pop(key, None)  # Obsolete keys in older experiment configurations.
    scheduler = options.pop("scheduler", "cosine")
    legacy = {key: options.pop(key) for key in (
        "scheduler_interval", "warmup_epochs", "warmup_steps", "min_lr", "step_size", "gamma",
    ) if key in options}
    if isinstance(scheduler, str):
        scheduler = _legacy_scheduler(legacy, scheduler.lower())
    elif legacy:
        raise ValueError("Put scheduler settings inside optim_args.scheduler; do not mix old and new keys.")
    unknown = options.keys() - {"lr", "qformer_lr", "betas", "eps", "weight_decay"}
    if unknown:
        raise ValueError(f"Unknown optim_args option(s): {', '.join(sorted(map(str, unknown)))}.")

    lr = _number(options.get("lr", 4e-6), "optim_args.lr")
    betas = options.get("betas", [0.9, 0.999])
    if (not isinstance(betas, (list, tuple)) or len(betas) != 2
            or any(type(beta) not in (int, float) or not 0 <= beta < 1 for beta in betas)):
        raise ValueError("optim_args.betas must contain Beta1 and Beta2, both in [0, 1).")
    return {
        "lr": lr,
        "qformer_lr": _number(options.get("qformer_lr", lr), "optim_args.qformer_lr"),
        "betas": [float(beta) for beta in betas],
        "eps": _number(options.get("eps", 1e-8), "optim_args.eps", strict=True),
        "weight_decay": _number(options.get("weight_decay", 1e-6), "optim_args.weight_decay"),
        "scheduler": normalize_scheduler(scheduler),
    }


def resolve_fit_options(training, *, recorded=False):
    """Migrate old keys without enabling clipping in previously recorded fits."""
    if not isinstance(training, Mapping):
        raise ValueError("training must be a mapping.")
    if "clip_grad" in training and "gradient_clip_norm" in training:
        raise ValueError("Use only training.gradient_clip_norm, not both it and the old training.clip_grad.")
    old_clip = training.pop("clip_grad", None)
    training.pop("dropout", None)  # Never used by the model.
    norm = training.setdefault("gradient_clip_norm", None if recorded else old_clip)
    if norm is not None:
        training["gradient_clip_norm"] = _number(norm, "training.gradient_clip_norm", strict=True)
    _integer(training.setdefault("accumulate_grad_batches", 1), "training.accumulate_grad_batches")


def validate_fit_config(config, *, fitting):
    training = config["training"]
    for key in ("epochs", "early_stopping_patience"):
        if key in training or fitting:
            _integer(training.get(key), f"training.{key}", minimum=int(key == "epochs"))
    for key in ("limit_train_batches", "limit_val_batches", "limit_test_batches"):
        value = training[key]
        if not ((type(value) is int and value >= 0) or (type(value) is float and 0 <= value <= 1)):
            raise ValueError(f"training.{key} must be a nonnegative batch count or a fraction in [0, 1].")
    if fitting and not training["limit_train_batches"]:
        raise ValueError("training.limit_train_batches must allow training batches when fitting.")
    data = config["data_args"]
    _integer(data.get("batch_size"), "data_args.batch_size")
    _integer(data.setdefault("val_batch_size", 64), "data_args.val_batch_size")
    _integer(data.get("num_workers"), "data_args.num_workers", minimum=0)

    optimizer = config["optim_args"]
    scheduler = optimizer["scheduler"]
    warmup = scheduler["warmup"]
    if (fitting and scheduler["interval"] == "epoch" and warmup["enabled"]
            and warmup["duration"] >= training["epochs"]):
        raise ValueError("optim_args.scheduler.warmup.duration must be less than training.epochs. "
                         "For a short run, reduce the warmup duration or pass --no-warmup.")
    min_lr = scheduler.get("min_lr", 0)
    if fitting and min_lr > min(optimizer_group_lrs(config).values()):
        raise ValueError("optim_args.scheduler.min_lr cannot exceed any optimizer group's base LR.")


def optimizer_group_lrs(config):
    options = config["optim_args"]
    if config.get("token_encoder_args", {}).get("type") == "qformer":
        return {"qformer": options.get("qformer_lr", options["lr"]), "downstream": options["lr"]}
    return {"downstream": options["lr"]}

"""Experiment identity and provenance shared by fit, validation and evaluation."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import torch
from pytorch_lightning import Callback
from ruamel.yaml import YAML

from tools.training_config import optimizer_group_lrs


CHECKPOINT_KEY = "ase_sda_experiment"


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return YAML(typ="safe", pure=True).load(stream)


def write_config(path, config):
    yaml = YAML(typ="safe", pure=True)
    yaml.default_flow_style = False
    with path.open("x", encoding="utf-8") as stream:
        yaml.dump(config, stream)


def write_json(path, content):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _git_commit(project_root):
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True,
            text=True, check=True, timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _now():
    return datetime.now(timezone.utc).isoformat()


def _checked_uuid(value):
    try:
        return str(UUID(value))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid experiment or run ID in checkpoint: {value!r}") from exc


def _fit_metadata(config):
    options = config["optim_args"]
    training = config["training"]
    adamw = {key: value for key, value in options.items() if key != "scheduler"}
    return {
        "optimizer": {"type": "AdamW", **adamw, "group_base_lrs": optimizer_group_lrs(config)},
        "scheduler": options["scheduler"],
        "gradient_clip_norm": training["gradient_clip_norm"],
        "accumulate_grad_batches": training["accumulate_grad_batches"],
    }


class ExperimentCheckpoint(Callback):
    def __init__(self, experiment_id, run_id):
        self.identity = {"experiment_id": experiment_id, "run_id": run_id}

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint[CHECKPOINT_KEY] = self.identity.copy()


class Experiment:
    def __init__(self, root, identity):
        self.id = identity
        self.directory = root / identity
        self.checkpoints = self.directory / "checkpoints"

    @classmethod
    def create(cls, root):
        while True:
            experiment = cls(root, str(uuid4()))
            try:
                experiment.directory.mkdir(parents=True)
            except FileExistsError:
                continue
            experiment.make_subdirectories()
            return experiment

    def make_subdirectories(self):
        for name in ("checkpoints", "logging", "validation", "evaluation"):
            (self.directory / name).mkdir(parents=True, exist_ok=True)

    def record_creation(self, config, project_root, init_weights):
        metadata = {
            "experiment_id": self.id,
            "created_at": _now(),
            "exp_name": config["exp_name"],
            "encoder": config["audio_encoder_args"]["model_arch"],
            "seed": config["seed"],
            "git_commit": _git_commit(project_root),
            "initialized_from_weights": init_weights,
            **_fit_metadata(config),
        }
        write_config(self.directory / "config.yaml", config)
        write_json(self.directory / "metadata.json", metadata)

    def new_run(self, stage):
        run_id = str(uuid4())
        directory = self.directory / stage / run_id
        directory.mkdir()
        return run_id, directory

    def record_run(self, run_dir, config, operation, checkpoint, cli, **extra):
        write_config(run_dir / "config.yaml", config)
        write_json(run_dir / "metadata.json", {
            "experiment_id": self.id,
            "run_id": run_dir.name,
            "created_at": _now(),
            "operation": operation,
            "source_checkpoint": str(checkpoint) if checkpoint else None,
            "cli_overrides": {key: str(value) if isinstance(value, Path) else value
                              for key, value in vars(cli).items() if value is not None},
            **(_fit_metadata(config) if operation in {"train", "resume"} else {}),
            **extra,
        })

    def record_selection(self, checkpoint, score):
        path = Path(checkpoint).resolve().relative_to(self.directory)
        write_json(self.checkpoints / "selection.json", {
            "experiment_id": self.id,
            "checkpoint": path.as_posix(),
            "selected_on": "validation",
            "monitor": "val_spider",
            "val_spider": float(score) if score is not None else None,
        })

    def require_best(self, checkpoint):
        selection_path = self.checkpoints / "selection.json"
        if not selection_path.is_file():
            raise ValueError(f"No completed validation checkpoint selection was recorded in {selection_path}.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selected = self.directory / selection["checkpoint"]
        if selected != checkpoint:
            raise ValueError(f"Held-out evaluation requires the validation-selected checkpoint: {selected}")


def checkpoint_source(root, path, *, mode, explicit_config):
    """Resolve a checkpoint to its fit invocation without reading tensor data for zip saves."""
    try:
        checkpoint = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    except RuntimeError as exc:
        if "mmap can only be used" not in str(exc):
            raise
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "pytorch-lightning_version" not in checkpoint:
        raise ValueError(f"Not a Lightning checkpoint: {path}. For model weights use --init-weights.")
    identity = checkpoint.get(CHECKPOINT_KEY)
    if identity is not None:
        experiment = Experiment(root, _checked_uuid(identity["experiment_id"]))
        saved_config = (experiment.directory / "logging" /
                        _checked_uuid(identity["run_id"]) / "config.yaml")
        if not saved_config.is_file() or not (experiment.directory / "metadata.json").is_file():
            raise FileNotFoundError(
                f"Missing source experiment files for {path}. Restore {experiment.directory}, "
                "or use --init-weights to start a new experiment."
            )
        if mode == "evaluate":
            experiment.require_best(path)
            if not checkpoint.get("selected_beam_size"):
                raise ValueError(f"Checkpoint has no validation-selected beam size: {path}")
        return experiment, saved_config, False

    if mode == "train":
        raise ValueError(
            "This legacy checkpoint has no experiment ID or resolved configuration. "
            "Use --init-weights to start a new managed experiment."
        )
    if explicit_config is None:
        raise ValueError("Supply the training --config for a legacy checkpoint with no experiment ID.")
    if mode == "evaluate":
        selected = any(
            state.get("monitor") == "val_spider"
            and Path(state.get("best_model_path", "")).resolve() == path
            for state in checkpoint.get("callbacks", {}).values() if isinstance(state, dict)
        )
        if not selected or not checkpoint.get("selected_beam_size"):
            raise ValueError("The legacy checkpoint does not identify itself as a validation SPIDEr best checkpoint.")
    source_directory = path.parent.parent if path.parent.name in {"models", "checkpoints"} else path.parent
    legacy_id = str(uuid5(NAMESPACE_URL, source_directory.as_uri()))
    return Experiment(root, legacy_id), Path(explicit_config), True

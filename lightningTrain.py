"""Train, validate, or evaluate the captioner with CLAP, Dasheng or BEATs."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import pytorch_lightning as pl
import torch
from filelock import FileLock
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from data_handling.captionmodule import Data_iter
from data_handling.data_paths import resolve_clotho_paths
from models.encoder_specs import ENCODER_SPECS, encoder_spec, resolve_audio_args
from models.new_bart_token_enc import BartCaptionModel
from tools.experiments import Experiment, ExperimentCheckpoint, checkpoint_source, read_config
from tools.training_config import resolve_fit_options, resolve_optimizer, validate_fit_config


PROJECT_ROOT = Path(__file__).resolve().parent


def load_initial_weights(model, path):
    """Warm-start the captioner without copying an old encoder's parameters."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    target = model.state_dict()
    compatible = {}
    for name, value in source.items():
        name = name.removeprefix("module.")
        if (not name.startswith("encoder.") and name in target
                and torch.is_tensor(value) and target[name].shape == value.shape):
            compatible[name] = value
    if not compatible:
        raise ValueError(f"No compatible non-encoder parameters found in {path}.")
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"Loaded {len(compatible)} compatible non-encoder tensors from {path}; "
        f"left {len(missing)} model tensors initialized normally."
    )
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        help="YAML settings (default: checkpoint's saved settings, or settings/settings.yaml)")
    parser.add_argument("--mode", choices=("train", "validate", "evaluate"), default="train")
    parser.add_argument("--encoder", choices=tuple(ENCODER_SPECS))
    parser.add_argument("--epochs", type=int, help="Number of training epochs (overrides config)")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Disable scheduler warmup, for example for a 1-epoch scored run")
    parser.add_argument("--batch-size", type=int, help="Training batch size (overrides config)")
    parser.add_argument("--num-workers", type=int, help="DataLoader workers (overrides config)")
    parser.add_argument("--limit-train-batches", type=int,
                        help="Limit batches per epoch for a quick training check")
    parser.add_argument("--limit-val-batches", type=int,
                        help="Limit validation batches for a bounded training/validation check")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Diagnostic training only: no best checkpoint or final evaluation")
    parser.add_argument("--exp-name", help="Descriptive experiment label (not an output path)")
    parser.add_argument("--encoder-model", help="Hugging Face model id or local model directory")
    parser.add_argument("--encoder-revision", help="Immutable revision for a Hugging Face encoder")
    parser.add_argument("--beats-checkpoint", help="Official BEATs pre-trained .pt checkpoint")
    parser.add_argument("--beats-checkpoint-sha256", help="Expected SHA-256 of the BEATs checkpoint")
    parser.add_argument("--feature-mode", choices=("online", "offline"),
                        help="Run the audio encoder or read offline raw feature cache")
    parser.add_argument("--offline-cache-root", help="Root containing encoder/split caches")
    parser.add_argument("--offline-loading", choices=("mmap", "preload"),
                        help="Map split feature tensors or preload them into CPU memory")
    parser.add_argument("--checkpoint", help="Resume, validate, or evaluate a same-encoder Lightning .ckpt")
    parser.add_argument("--init-weights", help="Warm-start non-encoder weights from an older .pt/.ckpt")
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch on 20 train batches and 2 val batches, to check the pipeline runs")
    args = parser.parse_args()
    if args.checkpoint and args.init_weights:
        parser.error("--checkpoint and --init-weights cannot be combined")
    if args.mode != "train" and not args.checkpoint:
        parser.error("standalone validation and evaluation require --checkpoint")
    if args.mode != "train" and (args.epochs is not None or args.no_warmup or args.skip_validation or args.smoke
                                 or args.limit_train_batches is not None):
        parser.error("--epochs, --no-warmup, --skip-validation, --smoke and --limit-train-batches require --mode train")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.limit_train_batches is not None and args.limit_train_batches <= 0:
        parser.error("--limit-train-batches must be positive")
    if args.limit_val_batches is not None and (args.limit_val_batches <= 0 or args.mode == "evaluate"):
        parser.error("--limit-val-batches must be positive and is not used by held-out evaluation")
    if args.smoke and any(value is not None for value in
                          (args.epochs, args.limit_train_batches, args.limit_val_batches)):
        parser.error("--smoke already sets epochs and train/validation batch limits")
    return args


def resolve_config(args, config_path, *, recorded=False):
    config = read_config(config_path)
    if not isinstance(config, dict):
        raise ValueError(f"Training configuration {config_path} must be a YAML mapping.")
    for section in ("data_args", "audio_args", "audio_encoder_args", "token_encoder_args", "text_decoder_args"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{section} must be a mapping in the training configuration.")
    config.pop("run", None)
    training = config.setdefault("training", {})
    resolve_fit_options(training, recorded=recorded)
    config["optim_args"] = resolve_optimizer(config.get("optim_args", {}), fitting=args.mode == "train")
    if args.exp_name:
        config["exp_name"] = args.exp_name
    if args.batch_size is not None:
        config["data_args"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["data_args"]["num_workers"] = args.num_workers
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.limit_train_batches is not None:
        training["limit_train_batches"] = args.limit_train_batches
    if args.limit_val_batches is not None:
        training["limit_val_batches"] = args.limit_val_batches

    encoder_args = config["audio_encoder_args"]
    if args.encoder and args.encoder != encoder_args["model_arch"]:
        encoder_args["model_arch"] = args.encoder
        encoder_args["model_name"] = encoder_spec(args.encoder)["model_name"]
        encoder_args["revision"] = None
    if args.encoder_model:
        if args.encoder_model != encoder_args.get("model_name"):
            encoder_args["revision"] = None
        encoder_args["model_name"] = args.encoder_model
    if args.encoder_revision:
        encoder_args["revision"] = args.encoder_revision
    if args.beats_checkpoint:
        if args.beats_checkpoint != encoder_args.get("checkpoint_path"):
            encoder_args["checkpoint_sha256"] = None
        encoder_args["checkpoint_path"] = args.beats_checkpoint
    if args.beats_checkpoint_sha256:
        encoder_args["checkpoint_sha256"] = args.beats_checkpoint_sha256
    if args.feature_mode:
        encoder_args["feature_mode"] = args.feature_mode
    if args.offline_cache_root:
        encoder_args["offline_cache_root"] = args.offline_cache_root
    if args.offline_loading:
        encoder_args["offline_loading"] = args.offline_loading
    if not encoder_args.get("model_name"):
        encoder_args["model_name"] = encoder_spec(encoder_args.get("model_arch"))["model_name"]
    encoder_args.setdefault("feature_mode", "online")
    encoder_args.setdefault("offline_loading", "mmap")
    if encoder_args["feature_mode"] not in ("online", "offline"):
        raise ValueError("audio_encoder_args.feature_mode must be 'online' or 'offline'.")
    if encoder_args["offline_loading"] not in ("mmap", "preload"):
        raise ValueError("audio_encoder_args.offline_loading must be 'mmap' or 'preload'.")
    config["audio_args"] = resolve_clotho_paths(resolve_audio_args(config), PROJECT_ROOT)
    if encoder_args.get("offline_cache_root"):
        root = Path(encoder_args["offline_cache_root"]).expanduser()
        if not args.offline_cache_root:
            root = PROJECT_ROOT / root
        encoder_args["offline_cache_root"] = str(root.resolve())
    if args.no_warmup or args.smoke:
        config["optim_args"]["scheduler"]["warmup"]["enabled"] = False
    if args.smoke:
        config["exp_name"] = f"{config['exp_name']}_smoke"
        training.update(
            epochs=1, limit_train_batches=20, limit_val_batches=2,
            smoke_test=True,
        )
        if encoder_args.get("feature_mode", "online") == "offline":
            training.update(
                offline_smoke_unique_per_split=2,
                limit_train_batches=1,
                limit_val_batches=1,
            )
    if args.mode == "train":
        training["skip_validation"] = args.skip_validation or training.get("skip_validation", False)
        if training["skip_validation"]:
            training["limit_val_batches"] = 0
    else:
        if (training.get("smoke_test") or training.get("skip_validation")) and args.limit_val_batches is None:
            training["limit_val_batches"] = 1.0
        training["smoke_test"] = False
        training["skip_validation"] = False
        training.pop("offline_smoke_unique_per_split", None)
    for key, default in {
        "accelerator": "auto", "devices": 1, "precision": "32-true",
        "limit_train_batches": 1.0, "limit_val_batches": 1.0, "limit_test_batches": 1.0,
        "early_stopping_patience": 10, "smoke_test": False,
    }.items():
        training.setdefault(key, default)
    validate_fit_config(config, fitting=args.mode == "train")
    return config


def verify_caption_metrics():
    from eval_metrics import verify_evaluation_environment

    verify_evaluation_environment()


def verify_resume_config(config, source):
    """Do not accept changes that conflict with a saved optimizer or training loop."""
    source_optimizer = resolve_optimizer(source["optim_args"])
    source_training = source["training"]
    resolve_fit_options(source_training, recorded=True)
    source["data_args"].setdefault("val_batch_size", 64)

    def require_match(section, value, original):
        if value != original:
            raise ValueError(f"Cannot change {section} when resuming full Lightning state. "
                             "Use --init-weights to start a new experiment.")

    def require_section_match(section, *, ignore=(), defaults=None):
        def effective_options(settings):
            values = {**(defaults or {}), **settings[section]}
            return {key: value for key, value in values.items() if key not in ignore}

        require_match(section, effective_options(config), effective_options(source))

    require_match("optim_args", config["optim_args"], source_optimizer)
    require_match("seed", config["seed"], source["seed"])
    # Explicit resume configs need not duplicate the cache geometry recorded by the loader.
    for key in ("offline_feature_dim", "offline_frequency_patches"):
        if key in source["audio_encoder_args"]:
            config["audio_encoder_args"].setdefault(key, source["audio_encoder_args"][key])
    require_section_match("audio_args", ignore=("n_fft", "hop_length"), defaults={"mono": True})
    # Cache location and loading strategy don't change the checked feature identity.
    require_section_match("audio_encoder_args", ignore=("cache_dir", "offline_loading", "offline_cache_root"),
                          defaults={"pretrained": True})
    require_section_match("token_encoder_args")
    require_section_match("text_decoder_args", ignore=("pad_token_id", "bos_token_id", "eos_token_id",
                                                       "decoder_start_token_id"))
    require_section_match("data_args", ignore=("num_workers", "dataset", "total_size"),
                          defaults={"fn_train": True})
    for key in ("precision", "limit_train_batches", "limit_val_batches", "limit_test_batches",
                "early_stopping_patience", "accumulate_grad_batches", "gradient_clip_norm"):
        require_match(f"training.{key}", config["training"][key], source_training.get(key))


def trainer_options(training, run_dir, *, fitting=False):
    options = {
        "accelerator": training["accelerator"],
        "devices": training["devices"],
        "precision": training["precision"],
        "default_root_dir": run_dir,
        "num_sanity_val_steps": 0,
        "limit_train_batches": training["limit_train_batches"],
        "limit_val_batches": training["limit_val_batches"],
        "limit_test_batches": training["limit_test_batches"],
        "log_every_n_steps": 1,
        "logger": CSVLogger(run_dir, name="", version="csv"),
    }
    if fitting:
        options.update(
            accumulate_grad_batches=training["accumulate_grad_batches"],
            gradient_clip_val=training["gradient_clip_norm"],
            gradient_clip_algorithm="norm",
        )
    return options


def fit_experiment(model, data, train_loader, val_loader, experiment, run_dir,
                   config, args, checkpoint, score_captions):
    training = config["training"]
    monitor = "val_spider" if score_captions else None
    model_checkpoint = ModelCheckpoint(
        dirpath=experiment.checkpoints,
        filename="{epoch:02d}-{val_spider:.4f}" if score_captions else "{epoch:02d}",
        monitor=monitor, save_top_k=2 if score_captions else 0, mode="max", save_last=True,
    )
    callbacks = [ExperimentCheckpoint(experiment.id, run_dir.name), model_checkpoint]
    if score_captions:
        callbacks.append(EarlyStopping(
            monitor=monitor, patience=training["early_stopping_patience"], mode="max",
        ))
    trainer = pl.Trainer(**trainer_options(training, run_dir, fitting=True),
                         max_epochs=training["epochs"], callbacks=callbacks)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader,
                ckpt_path=str(checkpoint) if checkpoint else None)
    print(f"Training metrics: {Path(trainer.logger.log_dir) / 'metrics.csv'}")
    if not score_captions:
        if model_checkpoint.last_model_path:
            print(f"Last checkpoint: {model_checkpoint.last_model_path}")
        return
    if not model_checkpoint.best_model_path:
        raise RuntimeError("Validation selected no best checkpoint; final evaluation cannot run.")
    best_path = Path(model_checkpoint.best_model_path).resolve()
    experiment.record_selection(best_path, model_checkpoint.best_model_score)
    print(f"Best checkpoint (validation SPIDEr {float(model_checkpoint.best_model_score):.4f}): {best_path}")
    evaluation_id, evaluation_dir = experiment.new_run("evaluation")
    evaluation_config = {**config, "run": {"id": evaluation_id, "mode": "evaluate"}}
    experiment.record_run(evaluation_dir, evaluation_config, "evaluate", best_path, args,
                          selected_on="validation", training_run_id=run_dir.name)
    # The held-out split is opened only after validation selection has finished.
    pl.Trainer(**trainer_options(training, evaluation_dir), enable_checkpointing=False).test(
        model, dataloaders=data.test_dataloader(), ckpt_path=str(best_path),
    )
    print(f"Evaluation metrics and captions: {evaluation_dir / 'csv'}")


def main():
    args = parse_args()
    root = PROJECT_ROOT / "outputs" / "experiments"
    checkpoint = Path(args.checkpoint).resolve(strict=True) if args.checkpoint else None
    init_weights = str(Path(args.init_weights).resolve(strict=True)) if args.init_weights else None
    experiment, saved_config, legacy = None, None, False
    if checkpoint:
        experiment, saved_config, legacy = checkpoint_source(
            root, checkpoint, mode=args.mode, explicit_config=args.config,
        )
    config_path = args.config or saved_config or PROJECT_ROOT / "settings" / "settings.yaml"
    recorded = saved_config is not None and Path(config_path).resolve() == saved_config.resolve() and not legacy
    config = resolve_config(args, config_path, recorded=recorded)
    training = config["training"]
    devices = training["devices"]
    single_device = (str(devices) == "1" or (isinstance(devices, list) and len(devices) == 1)
                     or (isinstance(devices, str) and devices.endswith(",") and devices[:-1].strip().isdigit()))
    if not single_device:
        raise ValueError("Managed experiments and corpus-level caption scoring require one Lightning device.")
    if saved_config and not legacy:
        source = read_config(saved_config)
        for key in ("model_arch", "feature_mode"):
            if config["audio_encoder_args"][key] != source["audio_encoder_args"][key]:
                raise ValueError(f"A checkpoint requires the original audio_encoder_args.{key}. Use --init-weights to change it.")
        if args.mode == "train" and any(training[key] != source["training"][key]
                                        for key in ("skip_validation", "smoke_test")):
            raise ValueError("Cannot change the validation policy when resuming full Lightning state.")
        if args.mode == "train":
            verify_resume_config(config, source)
        if args.mode == "evaluate" and any(config[name] != source[name] for name in
                                           ("audio_args", "token_encoder_args", "text_decoder_args")):
            raise ValueError("Held-out evaluation requires the checkpoint's recorded audio, split and model settings.")

    score_captions = args.mode != "train" or not (training["skip_validation"] or training["smoke_test"])
    if score_captions:
        if args.mode != "evaluate" and not training["limit_val_batches"]:
            raise ValueError("Full validation requires validation batches. Use --skip-validation for diagnostics.")
        if args.mode != "validate" and not training["limit_test_batches"]:
            raise ValueError("Held-out evaluation requires evaluation batches.")
        verify_caption_metrics()

    pl.seed_everything(config["seed"], workers=True)
    is_new = experiment is None
    if is_new:
        experiment = Experiment.create(root)
    if legacy:
        experiment.make_subdirectories()
    config["experiment_id"] = experiment.id
    print(f"Experiment ID: {experiment.id}\nOutputs: {experiment.directory}")

    stage = {"train": "logging", "validate": "validation", "evaluate": "evaluation"}[args.mode]
    lock = FileLock(experiment.directory / ".training.lock", timeout=0) if args.mode == "train" else nullcontext()
    with lock:
        run_id, run_dir = experiment.new_run(stage)
        config["run"] = {"id": run_id, "mode": args.mode}
        data = Data_iter(config)
        if args.mode == "train":
            train_loader = data.train_dataloader()
            val_loader = None if training["skip_validation"] else data.val_dataloader()
            if score_captions:
                config["run"]["training_validation_dir"] = str(experiment.directory / "validation" / run_id)
        elif args.mode == "validate":
            val_loader = data.val_dataloader()
        else:
            test_loader = data.test_dataloader()
        if is_new:
            experiment.record_creation(config, PROJECT_ROOT, init_weights)
        operation = "resume" if args.mode == "train" and checkpoint else args.mode
        experiment.record_run(run_dir, config, operation, checkpoint, args,
                              source_config=str(Path(config_path).resolve()), legacy_checkpoint=legacy)
        model = BartCaptionModel(config)
        if init_weights:
            load_initial_weights(model, init_weights)
        if args.mode == "train":
            fit_experiment(model, data, train_loader, val_loader, experiment, run_dir,
                           config, args, checkpoint, score_captions)
        else:
            trainer = pl.Trainer(**trainer_options(training, run_dir), enable_checkpointing=False)
            if args.mode == "validate":
                trainer.validate(model, dataloaders=val_loader, ckpt_path=str(checkpoint))
            else:
                trainer.test(model, dataloaders=test_loader, ckpt_path=str(checkpoint))


if __name__ == "__main__":
    main()

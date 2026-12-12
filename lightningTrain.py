"""Train, validate, or evaluate the captioner with CLAP, Dasheng or BEATs."""

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from ruamel.yaml import YAML

from data_handling.captionmodule import Data_iter
from models.encoder_specs import ENCODER_SPECS, encoder_spec, resolve_audio_args
from models.new_bart_token_enc import BartCaptionModel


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
    parser.add_argument("--config", default=PROJECT_ROOT / "settings" / "settings.yaml")
    parser.add_argument("--mode", choices=("train", "validate", "evaluate"), default="train")
    parser.add_argument("--encoder", choices=tuple(ENCODER_SPECS))
    parser.add_argument("--epochs", type=int, help="Number of training epochs (overrides config)")
    parser.add_argument("--batch-size", type=int, help="Training batch size (overrides config)")
    parser.add_argument("--num-workers", type=int, help="DataLoader workers (overrides config)")
    parser.add_argument("--limit-train-batches", type=int,
                        help="Limit batches per epoch for a quick training check")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Diagnostic training only: no best checkpoint or final evaluation")
    parser.add_argument("--exp-name", help="Output experiment name (overrides config)")
    parser.add_argument("--encoder-model", help="Hugging Face model id or local model directory")
    parser.add_argument("--beats-checkpoint", help="Official BEATs pre-trained .pt checkpoint")
    parser.add_argument("--feature-mode", choices=("online", "offline"),
                        help="Run the audio encoder or read offline raw feature cache")
    parser.add_argument("--offline-cache-root", help="Root containing encoder/split caches")
    parser.add_argument("--checkpoint", help="Resume, validate, or evaluate a same-encoder Lightning .ckpt")
    parser.add_argument("--init-weights", help="Warm-start non-encoder weights from an older .pt/.ckpt")
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch on 20 train batches and 2 val batches, to check the pipeline runs")
    args = parser.parse_args()
    if args.checkpoint and args.init_weights:
        parser.error("--checkpoint and --init-weights cannot be combined")
    if args.mode == "validate" and not (args.checkpoint or args.init_weights):
        parser.error("validation requires --checkpoint or --init-weights")
    if args.mode == "evaluate" and (not args.checkpoint or args.init_weights):
        parser.error("evaluation requires --checkpoint and cannot use --init-weights")
    if args.mode != "train" and (args.epochs is not None or args.skip_validation or args.smoke):
        parser.error("--epochs, --skip-validation, and --smoke require --mode train")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.limit_train_batches is not None and args.limit_train_batches <= 0:
        parser.error("--limit-train-batches must be positive")
    if args.smoke and (args.epochs is not None or args.limit_train_batches is not None):
        parser.error("--smoke already sets epochs and train-batch limit")
    return args


def main():
    args = parse_args()
    with open(args.config, "r") as stream:
        config = YAML(typ="safe", pure=True).load(stream)

    if args.exp_name:
        config["exp_name"] = args.exp_name
    if args.batch_size is not None:
        config["data_args"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["data_args"]["num_workers"] = args.num_workers
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.limit_train_batches is not None:
        config.setdefault("training", {})["limit_train_batches"] = args.limit_train_batches

    encoder_args = config["audio_encoder_args"]
    if args.encoder:
        encoder_args["model_arch"] = args.encoder
        encoder_args["model_name"] = encoder_spec(args.encoder)["model_name"]
    if args.encoder_model:
        encoder_args["model_name"] = args.encoder_model
    if args.beats_checkpoint:
        encoder_args["checkpoint_path"] = args.beats_checkpoint
    if args.feature_mode:
        encoder_args["feature_mode"] = args.feature_mode
    if args.offline_cache_root:
        encoder_args["offline_cache_root"] = args.offline_cache_root
    config["audio_args"] = resolve_audio_args(config)
    if args.smoke:
        config["exp_name"] = f"{config['exp_name']}_smoke"
        # A one-epoch smoke run cannot contain a multi-epoch warmup.
        config["optim_args"]["warmup_epochs"] = 0
        config["optim_args"]["warmup_steps"] = 0
        config.setdefault("training", {}).update(
            epochs=1, limit_train_batches=20, limit_val_batches=2,
            smoke_test=True,
        )
        if encoder_args.get("feature_mode", "online") == "offline":
            config["training"].update(
                offline_smoke_unique_per_split=2,
                limit_train_batches=1,
                limit_val_batches=1,
            )
    if args.skip_validation:
        config.setdefault("training", {})["limit_val_batches"] = 0

    pl.seed_everything(config["seed"], workers=True)
    folder_name = (
        f"{config['exp_name']}_{encoder_args['model_arch']}_"
        f"lr_{config['optim_args']['lr']}_"
        f"batch_{config['data_args']['batch_size']}_seed_{config['seed']}"
    )
    output_dir = PROJECT_ROOT / "outputs" / folder_name
    log_dir = output_dir / {"train": "logging", "validate": "validation", "evaluate": "evaluation"}[args.mode]
    log_dir.mkdir(parents=True, exist_ok=True)
    data_iter = Data_iter(config)
    if args.mode == "train":
        train_loader = data_iter.train_dataloader()
        val_loader = None if args.skip_validation else data_iter.val_dataloader()
        config["optim_args"]["data_size"] = len(train_loader)
    elif args.mode == "validate":
        val_loader = data_iter.val_dataloader()
    else:
        test_loader = data_iter.test_dataloader()
    model = BartCaptionModel(config)
    if args.init_weights:
        load_initial_weights(model, args.init_weights)

    training = config.get("training", {})
    trainer_options = {
        "accelerator": training.get("accelerator", "auto"),
        "devices": training.get("devices", 1),
        "precision": training.get("precision", "32-true"),
        "num_sanity_val_steps": 0,
        "limit_train_batches": training.get("limit_train_batches", 1.0),
        "limit_val_batches": training.get("limit_val_batches", 1.0),
        "log_every_n_steps": 1,
        "logger": CSVLogger(log_dir, name=config["exp_name"]),
    }
    if args.mode == "train":
        models_dir = output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        if args.skip_validation or args.smoke:
            callbacks = [ModelCheckpoint(
                dirpath=models_dir, filename="{epoch:02d}",
                monitor=None, save_top_k=0, save_last=True,
            )]
        else:
            best_checkpoint = ModelCheckpoint(
                dirpath=models_dir, filename="{epoch:02d}-{val_spider:.4f}",
                monitor="val_spider", save_top_k=2, mode="max",
            )
            callbacks = [
                best_checkpoint,
                EarlyStopping(monitor="val_spider", patience=10, mode="max"),
            ]
        trainer_options.update({
            "max_epochs": training["epochs"],
            "callbacks": callbacks,
        })
        trainer = pl.Trainer(**trainer_options)
        trainer.fit(
            model, train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=args.checkpoint,
        )
        if not (args.skip_validation or args.smoke):
            if not best_checkpoint.best_model_path:
                raise RuntimeError("Validation selected no best checkpoint; final evaluation cannot run.")
            # Test is held out until training and checkpoint selection have finished.
            test_loader = data_iter.test_dataloader()
            evaluation_options = {
                "accelerator": trainer_options["accelerator"],
                "devices": trainer_options["devices"],
                "precision": trainer_options["precision"],
                "logger": CSVLogger(output_dir / "evaluation", name=config["exp_name"]),
            }
            pl.Trainer(**evaluation_options).test(
                model, dataloaders=test_loader, ckpt_path=best_checkpoint.best_model_path,
            )
    elif args.mode == "validate":
        trainer = pl.Trainer(**trainer_options)
        trainer.validate(model, dataloaders=val_loader, ckpt_path=args.checkpoint)
    else:
        trainer = pl.Trainer(**trainer_options)
        trainer.test(model, dataloaders=test_loader, ckpt_path=args.checkpoint)


if __name__ == "__main__":
    main()

"""Train or validate the captioner with CLAP, Dasheng or BEATs audio features."""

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
    parser.add_argument("--config", default="settings/settings.yaml")
    parser.add_argument("--mode", choices=("train", "validate"), default="train")
    parser.add_argument("--encoder", choices=tuple(ENCODER_SPECS))
    parser.add_argument("--encoder-model", help="Hugging Face model id or local model directory")
    parser.add_argument("--beats-checkpoint", help="Official BEATs pre-trained .pt checkpoint")
    parser.add_argument("--checkpoint", help="Resume/validate a same-encoder Lightning .ckpt")
    parser.add_argument("--init-weights", help="Warm-start non-encoder weights from an older .pt/.ckpt")
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch on 20 train batches and 2 val batches, to check the pipeline runs")
    args = parser.parse_args()
    if args.checkpoint and args.init_weights:
        parser.error("--checkpoint and --init-weights cannot be combined")
    if args.mode == "validate" and not (args.checkpoint or args.init_weights):
        parser.error("validation requires --checkpoint or --init-weights")
    return args


def main():
    args = parse_args()
    with open(args.config, "r") as stream:
        config = YAML(typ="safe", pure=True).load(stream)

    encoder_args = config["audio_encoder_args"]
    if args.encoder:
        encoder_args["model_arch"] = args.encoder
        encoder_args["model_name"] = encoder_spec(args.encoder)["model_name"]
    if args.encoder_model:
        encoder_args["model_name"] = args.encoder_model
    if args.beats_checkpoint:
        encoder_args["checkpoint_path"] = args.beats_checkpoint
    config["audio_args"] = resolve_audio_args(config)
    if args.smoke:
        config["exp_name"] = f"{config['exp_name']}_smoke"
        config.setdefault("training", {}).update(
            epochs=1, limit_train_batches=20, limit_val_batches=2
        )

    pl.seed_everything(config["seed"], workers=True)
    folder_name = (
        f"{config['exp_name']}_{encoder_args['model_arch']}_"
        f"lr_{config['optim_args']['lr']}_"
        f"batch_{config['data_args']['batch_size']}_seed_{config['seed']}"
    )
    output_dir = Path("outputs") / folder_name
    log_dir = output_dir / ("logging" if args.mode == "train" else "validation")
    log_dir.mkdir(parents=True, exist_ok=True)
    data_iter = Data_iter(config)
    if args.mode == "train":
        train_loader = data_iter.train_dataloader()
        config["optim_args"]["data_size"] = len(train_loader)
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
        "logger": CSVLogger(log_dir, name=config["exp_name"]),
    }
    if args.mode == "train":
        models_dir = output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        trainer_options.update({
            "max_epochs": training["epochs"],
            "callbacks": [
                ModelCheckpoint(
                    dirpath=models_dir, filename="{epoch:02d}-{spider:.4f}",
                    monitor="spider", save_top_k=2, mode="max",
                ),
                EarlyStopping(monitor="spider", patience=10, mode="max"),
            ],
        })
        trainer = pl.Trainer(**trainer_options)
        trainer.fit(
            model, train_dataloaders=train_loader,
            val_dataloaders=data_iter.val_dataloader(),
            ckpt_path=args.checkpoint,
        )
    else:
        trainer = pl.Trainer(**trainer_options)
        trainer.validate(model, dataloaders=data_iter.val_dataloader(), ckpt_path=args.checkpoint)


if __name__ == "__main__":
    main()

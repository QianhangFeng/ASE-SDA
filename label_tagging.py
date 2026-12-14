#!/usr/bin/env python3
# coding: utf-8
# @Author  : Xinhao Mei @CVSSP, University of Surrey
# @E-mail  : x.mei@surrey.ac.uk


import argparse
import json
import os
import platform
from pathlib import Path

from data_handling.data_paths import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(
        description="Historical WavCaps label-tagging experiment (requires the original model and data modules)."
    )
    parser.add_argument("-c", "--config", default=PROJECT_ROOT / "settings/settings.yaml", type=Path,
                        help="Path to a compatible legacy YAML configuration.")
    parser.add_argument("--label-index", required=True, type=Path, help="AudioSet class-label index CSV.")
    parser.add_argument("--predictions", required=True, type=Path, help="Input caption predictions JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON with predicted labels.")
    args = parser.parse_args()

    try:
        from data_handling.datamodule import AudioCaptionDataModule
        from models.bart_captioning import BartCaptionModel
        from models.convnext.src.audioset_convnext_inf.utils.utilities import read_audioset_label_tags
    except ModuleNotFoundError as exc:
        parser.error(
            f"Legacy dependency {exc.name!r} is unavailable. Restore the original WavCaps "
            "model/data code and its dependencies to run this historical experiment. "
            "For the supported Clotho workflow, see SETUP.md."
        )

    import numpy as np
    import torch
    from loguru import logger
    from ruamel.yaml import YAML
    from tqdm import tqdm

    from tools.utils import setup_seed, set_logger

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    with args.config.open(encoding="utf-8") as f:
        yaml = YAML(typ="safe", pure=True)
        config = yaml.load(f)

    mode = int(config["exp_name"][-1])

    print(mode)
    # assert(config["mod"] in ["state_1", "state_2", "fintune"], "No such mod!!!")

    setup_seed(config["seed"])

    exp_name = config["exp_name"]
    # exp_name = args.name

    folder_name = "{}_lr_{}_batch_{}_seed_{}".format(exp_name,
                                                     config["optim_args"]["lr"],
                                                     config["data_args"]["batch_size"],
                                                     config["seed"])

    model_output_dir, log_output_dir = set_logger(folder_name)

    main_logger = logger.bind(indent=1)

    # set up model
    device, device_name = (config.get("device", "cuda:0"),
                           torch.cuda.get_device_name(torch.cuda.current_device())) \
        if torch.cuda.is_available() else ("cpu", platform.processor())
    main_logger.info(f"Process on {device_name}, at {device}")

    # data loading
    datamodule = AudioCaptionDataModule(config, config["data_args"].get("dataset", "Clotho"))
    train_loader = datamodule.train_dataloader(is_distributed=False)
    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()

    model = BartCaptionModel(config).to(device=device)
    encoder = model.encoder

    model.eval()

    audio_list = []
    _, ix_to_lb, _, _ = read_audioset_label_tags(str(args.label_index))
    for batch_data in tqdm(test_loader, total=len(test_loader)):
        
        audios, caption_dict, audio_names, audio_ids = batch_data
        tmp_dict = {"audio_name": audio_names[0]}
        audios = audios.to(device)
        output = encoder(audios)
        probs = output["clipwise_output"]
        threshold = 0.25
        sample_labels = np.where(probs[0].clone().detach().cpu() > threshold)[0]

        sample_dict = {}
        for i, l in enumerate(sample_labels):
            sample_dict[i] = {"label": ix_to_lb[l], "prob": probs[0, l].item()}
        tmp_dict["sample_dict"] = sample_dict
        audio_list.append(tmp_dict)

    
    with args.predictions.open(encoding="utf-8") as fcc_file:
        meta = json.load(fcc_file)

        names_meta = [data["audio_name"] for data in meta]
        names_label = [data["audio_name"] for data in audio_list]

        for i, name in enumerate(names_label):
            index = names_meta.index(name)
            index_m = meta[index]["index"]
            for k in audio_list[i].keys():
                tmp = {}
                if k != "audio_name":
                    tmp[k] = audio_list[i][k]
            meta[index]["pred_labels"] = tmp
        
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(meta, f)


if __name__ == "__main__":
    main()

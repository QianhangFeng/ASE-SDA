from data_handling.caption_dataset import AudioCaptionDataset, resample
from data_handling.audio_preprocessing import AudioCollator, OfflineAudioCollator
from torch.utils.data import DistributedSampler, DataLoader
import pytorch_lightning as pl

import os
from torch.utils.data import Dataset
from data_handling.text_transform import text_preprocess
import json
from pathlib import Path

from models.encoder_specs import resolve_audio_args
from models.feature_cache import OfflineFeatureStore
from data_handling.data_paths import resolve_clotho_paths

class Data_iter(pl.LightningDataModule):
    def __init__(self, config: dict):
        super(Data_iter, self).__init__()

        self.config = config
        self.audio_config = resolve_clotho_paths(resolve_audio_args(config))
        self.config["audio_args"] = self.audio_config
        self.offline = config["audio_encoder_args"].get("feature_mode", "online") == "offline"
        if self.offline:
            if not config["audio_encoder_args"].get("freeze", True):
                raise ValueError("Offline features require a frozen audio backbone.")
            root = config["audio_encoder_args"].get("offline_cache_root")
            if not root:
                raise ValueError("audio_encoder_args.offline_cache_root is required in offline mode.")
            self.store = OfflineFeatureStore(root)
            self.identity = self.store.identity_from_config(config)
            self.collator = OfflineAudioCollator(self.config)
        else:
            self.collator = AudioCollator(self.config)
        # Spectrogram augmentation is an online-only training operation. Offline
        # batches contain cached features and never access or process waveforms.
        collator_type = OfflineAudioCollator if self.offline else AudioCollator
        self.train_collator = collator_type(
            self.config, with_specs=(not self.offline and config["data_args"].get("use_spec", False))
        )

        self.fn_train=config['data_args']['fn_train']

        self.batch_size = config["data_args"]["batch_size"]
        self.num_workers = config["data_args"]["num_workers"]
        self.val_batch_size = config["data_args"].get("val_batch_size", 64)

    def train_dataloader(self):
        dataset = Total_dataset(self.config, self.fn_train)
        if self.offline:
            dataset = CachedCaptionDataset(dataset, self.config, self.store,
                                           self.identity, dataset.cache_splits)
        return self.get_train_dataloader(dataset)
  
    def val_dataloader(self):
        dataset = AudioCaptionDataset(self.audio_config, 'Clotho', split='val')
        if self.offline:
            dataset = CachedCaptionDataset(dataset, self.config, self.store,
                                           self.identity, ["validation"] * len(dataset))
        return self.get_test_dataloader(dataset)
    
    def test_dataloader(self):
        dataset = AudioCaptionDataset(self.audio_config, 'Clotho', split='test')
        if self.offline:
            dataset = CachedCaptionDataset(dataset, self.config, self.store,
                                           self.identity, ["evaluation"] * len(dataset))
        return self.get_test_dataloader(dataset)

    def get_train_dataloader(self, data_set, is_distributed=False, num_tasks=0, global_rank=0):
        sampler = _get_sampler(
            dataset=data_set,
            shuffle=True,
            is_distributed=is_distributed,
            num_tasks=num_tasks,
            global_rank=global_rank)
        shuffle = sampler is None

        return DataLoader(
            dataset=data_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=True,
            sampler=sampler,
            shuffle=shuffle,
            collate_fn=self.train_collator,
            drop_last=True
        )


    def get_test_dataloader(self, data_set):
        return DataLoader(data_set,
                          batch_size=self.val_batch_size,
                          num_workers=self.num_workers,
                          persistent_workers=self.num_workers > 0,
                          pin_memory=True,
                          sampler=None,
                          shuffle=False,
                          collate_fn=self.collator,
                          drop_last=False
        )

add_ac = False
add_wc = False

class Total_dataset(Dataset):
    def __init__(self, config: dict, fn_train: bool = False):
        super(Total_dataset, self).__init__()

        self.train_dataset_list = []
        audio_config = resolve_clotho_paths(resolve_audio_args(config))
        self.expect_sr = audio_config['sr']
        self.max_duration_seconds = audio_config.get('max_duration_seconds')
        self.random_crop = audio_config.get('random_crop', False)

        if fn_train and (add_ac or add_wc):
            raise ValueError("Clotho training uses development only; auxiliary data is disabled.")
        self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                'Clotho',
                                                split='train'))
        

        self.wav_paths = []
        self.captions = []
        self.cache_splits = []

        self.blacklist = set()
        blacklist_path = config["data_args"].get("blacklist_path")
        if blacklist_path is None:
            blacklist_path = Path(__file__).resolve().parents[1] / "settings" / "blacklist.json"
        with open(blacklist_path, 'r') as file:
            self.blacklist = set(json.load(file))
        
        count = 0
        for dataset in self.train_dataset_list:
            wavpaths = dataset.wav_paths
            captions = dataset.captions
            for wavpath, caption in zip(wavpaths, captions):
                if wavpath in self.blacklist:
                    count += 1
                    continue
                self.wav_paths.append(wavpath)
                self.captions.append(caption)
                if dataset.dataset != "Clotho" and config["audio_encoder_args"].get("feature_mode") == "offline":
                    raise ValueError("Offline extraction currently supports the Clotho splits only.")
                self.cache_splits.append(
                    {"train": "development", "val": "validation", "test": "evaluation"}[dataset.split]
                    if dataset.dataset == "Clotho" else dataset.split
                )

        print(f'Data in blacklist: {count}')
        
       
    def __len__(self):
        return len(self.wav_paths)

    def __getitem__(self, index):
        wav_path = self.wav_paths[index]

        if os.path.exists(wav_path) is False:
            return None, None, None, None
        
        try:
            audio = resample(
                wav_path, self.expect_sr, self.random_crop, self.max_duration_seconds
            )
        except (ValueError, RuntimeError, OSError):
            return None, None, None, None
        
        if isinstance(self.captions[index], list):
            caption = [text_preprocess(cap) for cap in self.captions[index]]
        else:
            caption = text_preprocess(self.captions[index])

        audio_name = Path(wav_path).name

        return audio, caption, audio_name, len(audio)


class CachedCaptionDataset(Dataset):
    """Read one cached clip per caption without opening source audio."""

    def __init__(self, source, config, store, identity, splits):
        self.source = source
        self.config = config
        self.store = store
        self.identity = identity
        self.splits = splits
        self.encoder = config["audio_encoder_args"]["model_arch"]
        if len(splits) != len(source.wav_paths):
            raise ValueError("Audio cache split mapping does not match the dataset.")
        smoke_limit = config.get("training", {}).get("offline_smoke_unique_per_split")
        if smoke_limit is None:
            self.indices = list(range(len(source.wav_paths)))
        else:
            seen = {}
            self.indices = []
            for index, (path, split) in enumerate(zip(source.wav_paths, splits)):
                distinct = seen.setdefault(split, set())
                if path in distinct:
                    self.indices.append(index)
                elif len(distinct) < smoke_limit and store.load(
                    self.encoder, split, path, identity
                ) is not None:
                    distinct.add(path)
                    self.indices.append(index)
        # Initialize the trainable projection without instantiating pretrained weights.
        for index in self.indices:
            path, split = source.wav_paths[index], splits[index]
            record = store.load(self.encoder, split, path, identity)
            if record is not None:
                width = record["features"].shape[1]
                frequency_patches = (
                    record["metadata"]["windows"][0]["frequency_patches"]
                    if self.encoder == "clap" else 1
                )
                configured = config["audio_encoder_args"].get("offline_feature_dim")
                if configured is not None and configured != width:
                    raise ValueError("Cache feature dimensions differ across dataset splits.")
                configured_frequency = config["audio_encoder_args"].get("offline_frequency_patches")
                if configured_frequency is not None and configured_frequency != frequency_patches:
                    raise ValueError("Cache frequency geometry differs across dataset splits.")
                config["audio_encoder_args"]["offline_feature_dim"] = width
                config["audio_encoder_args"]["offline_frequency_patches"] = frequency_patches
                break
        else:
            raise FileNotFoundError(f"No valid {self.encoder} cached features found for this dataset.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        path = self.source.wav_paths[index]
        split = self.splits[index]
        record = self.store.load(
            self.encoder, split, path, self.identity,
            expected_dim=self.config["audio_encoder_args"]["offline_feature_dim"],
        )
        if record is None:
            raise FileNotFoundError(
                f"Missing, stale, or invalid offline {self.encoder} cache for {path!r} "
                f"({split}). Run tools.cache_audio_features for this split."
            )
        caption = self.source.captions[index]
        if isinstance(caption, list):
            caption = [text_preprocess(value) for value in caption]
        else:
            caption = text_preprocess(caption)
        return record, caption, Path(path).name, record["features"].shape[0]

def _get_sampler(dataset,
                 shuffle,
                 is_distributed,
                 num_tasks,
                 global_rank):
    # do not return a sampler if is not in distributed mode
    # a default RandomSampler is used in this case
    if not is_distributed:
        return None

    return DistributedSampler(
        dataset, num_replicas=num_tasks, rank=global_rank, shuffle=shuffle
    )

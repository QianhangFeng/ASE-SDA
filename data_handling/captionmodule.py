from data_handling.caption_dataset import AudioCaptionDataset, resample
from data_handling.audio_preprocessing import AudioCollator
from torch.utils.data import DistributedSampler, DataLoader
import pytorch_lightning as pl

import os
from torch.utils.data import Dataset
from data_handling.text_transform import text_preprocess
import json
from pathlib import Path

from models.encoder_specs import resolve_audio_args

class Data_iter(pl.LightningDataModule):
    def __init__(self, config: dict):
        super(Data_iter, self).__init__()

        self.config = config
        self.audio_config = resolve_audio_args(config)
        self.config["audio_args"] = self.audio_config
        self.collator = AudioCollator(self.config)
        # The spectrogram noise is only used for training, so we make a second collator just
        # for the training loader that also returns the specs. Validation keeps the plain one.
        # (The encoder refactor had blocked use_spec here; we brought it back.)
        self.train_collator = AudioCollator(
            self.config, with_specs=config["data_args"].get("use_spec", False)
        )

        self.fn_train=config['data_args']['fn_train']

        self.batch_size = config["data_args"]["batch_size"]
        self.num_workers = config["data_args"]["num_workers"]
        self.val_batch_size = config["data_args"].get("val_batch_size", 64)

    def train_dataloader(self):
        dataset = Total_dataset(self.config, self.fn_train)
        return self.get_train_dataloader(dataset)
  
    def val_dataloader(self):
        dataset = AudioCaptionDataset(self.audio_config, 'Clotho', split='test')
        return self.get_test_dataloader(dataset)
    
    def test_dataloader(self):
        dataset = AudioCaptionDataset(self.audio_config, 'Clotho', split='test')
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
        audio_config = resolve_audio_args(config)
        self.expect_sr = audio_config['sr']
        self.max_duration_seconds = audio_config.get('max_duration_seconds')
        self.random_crop = audio_config.get('random_crop', False)

        if fn_train:
            if add_ac:
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'AudioCaps',
                                                        split='train'))
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'AudioCaps',
                                                        split='val'))
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'AudioCaps',
                                                        split='test'))
            if add_wc:
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'WavCaps',
                                                        sub_set='AudioSet',
                                                        split='train'))
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'WavCaps',
                                                        sub_set='BBC',
                                                        split='train'))
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'WavCaps',
                                                        sub_set='FreeSound',
                                                        split='train'))
                self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                        'WavCaps',
                                                        sub_set='SoundBible',
                                                        split='train'))
            
        self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                'Clotho',
                                                split='train'))
        self.train_dataset_list.append(AudioCaptionDataset(audio_config,
                                                'Clotho',
                                                split='val'))
        

        self.wav_paths = []
        self.captions = []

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

        audio_name = wav_path.split("/")[-1]

        return audio, caption, audio_name, len(audio)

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

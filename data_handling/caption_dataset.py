import random
import pandas as pd
import os
import torchaudio
import soundfile as sf
import torch
from torch.utils.data import Dataset
from data_handling.text_transform import text_preprocess
import json
from pathlib import Path

from data_handling.data_paths import resolve_clotho_paths


def resample(audio_path, expect_sr, random_crop=False, max_duration_seconds=None):
    """Load a mono waveform and resample it before measuring or cropping it."""
    try:
        audio, source_sr = torchaudio.load(audio_path)
    except (ImportError, OSError, RuntimeError):
        # Newer torchaudio delegates decoding to TorchCodec, which may be unable
        # to find FFmpeg even for a WAV file. libsndfile can read it directly.
        try:
            samples, source_sr = sf.read(audio_path, dtype="float32", always_2d=True)
        except Exception as exc:
            raise RuntimeError(f"Could not load audio file {audio_path!r}") from exc
        audio = torch.from_numpy(samples.T.copy())  # channels x samples, like torchaudio
    audio = audio.mean(dim=0)
    if source_sr != expect_sr:
        audio = torchaudio.functional.resample(audio, source_sr, expect_sr)
    if audio.numel() == 0:
        raise ValueError("Audio file has no samples.")
    if max_duration_seconds is not None:
        max_samples = round(max_duration_seconds * expect_sr)
        if max_samples <= 0:
            raise ValueError("max_duration_seconds must be positive.")
        if audio.numel() > max_samples:
            offset = (
                random.randint(0, audio.numel() - max_samples)
                if random_crop else (audio.numel() - max_samples) // 2
            )
            audio = audio[offset:offset + max_samples]
    return audio


def read_json(json_path):
    with open(json_path, 'r') as json_file:
        json_dict = json.load(json_file)
        return json_dict


class AudioCaptionDataset(Dataset):

    def __init__(self,
                 audio_config: dict,
                 dataset: str = 'AudioCaps',
                 sub_set="",
                 split: str = 'train', # val
                 ):
        super(AudioCaptionDataset, self).__init__()

        pd.set_option('mode.chained_assignment', None)

        self.dataset = dataset
        self.split = split
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown dataset split: {split!r}")
        if dataset == "Clotho":
            audio_config = resolve_clotho_paths(audio_config)
        self.expect_sr = audio_config['sr']
        self.max_duration_seconds = audio_config.get('max_duration_seconds')
        self.random_crop = audio_config.get('random_crop', False) and split == 'train'


        if self.split == 'train':
            if self.dataset == 'AudioCaps':
                self.wav_path = audio_config['train_audiocaps_wav_path']
                self.cache = pd.read_csv(audio_config['train_audiocaps_csv_path'])
            elif self.dataset == 'WavCaps':
                self.wav_path = audio_config['train_wavcaps_wav_path']
                if sub_set == 'AudioSet':
                    self.cache = read_json(audio_config['train_wavcaps_json_path_as'])
                elif sub_set == 'BBC':
                    self.cache = read_json(audio_config['train_wavcaps_json_path_bbc'])
                elif sub_set == 'FreeSound':
                    self.cache = read_json(audio_config['train_wavcaps_json_path_fsd'])
                else:  # SoundBible
                    self.cache = read_json(audio_config['train_wavcaps_json_path_sb'])
            else:
                self.wav_path = audio_config['train_clotho_wav_path']
                self.cache = pd.read_csv(audio_config['train_clotho_csv_path'])
        elif self.split == 'val':
            if self.dataset == 'AudioCaps':
                self.wav_path = audio_config['val_audiocaps_wav_path']
                self.cache = pd.read_csv(audio_config['val_audiocaps_csv_path'])
            else:
                self.wav_path = audio_config['val_clotho_wav_path']
                self.cache = pd.read_csv(audio_config['val_clotho_csv_path'])
        else:
            if self.dataset == 'AudioCaps':
                self.wav_path = audio_config['test_audiocaps_wav_path']
                self.cache = pd.read_csv(audio_config['test_audiocaps_csv_path'])
            else:
                self.wav_path = audio_config['test_clotho_wav_path']
                self.cache = pd.read_csv(audio_config['test_clotho_csv_path'])

        if self.dataset == 'AudioCaps':
            self.num_captions_per_audio = 1
            self.captions = self.cache['caption'][:]
            self.wav_paths = [os.path.join(self.wav_path, '{}.wav'.format(audio_id)) for audio_id in
                              self.cache['audiocap_id']]

        elif self.dataset == 'WavCaps':
            self.num_captions_per_audio = 1
            self.captions = [data_dict['caption'] for data_dict in self.cache['data']]
            self.wav_paths = [
                os.path.join(self.wav_path, sub_set, '{}.flac'.format(data['id'].split('.')[0]))
                for data in self.cache['data']]
        # Clotho
        else:
            self.num_captions_per_audio = 5
            self.wav_paths = [os.path.join(self.wav_path, audio_id) for audio_id in self.cache['file_name']]
            self.captions = []
            for j in range(len(self.wav_paths)):
                tmp = []
                for i in range(0, self.num_captions_per_audio):
                    tmp.append(self.cache['caption_{}'.format(i + 1)][j])
                if self.split == 'train':
                    self.captions += tmp
                else:
                    self.captions.append(tmp)
            
            if self.split == 'train':
                wav_tmp_paths = []
                for j in range(len(self.wav_paths)):
                    for i in range(0, self.num_captions_per_audio):
                        wav_tmp_paths.append(self.wav_paths[j])
                self.wav_paths = wav_tmp_paths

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

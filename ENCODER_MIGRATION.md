# Variable-length audio encoders

The caption model supports CLAP, Dasheng, and BEATs through a common masked token interface. The data path is:

1. The dataset loads mono audio and resamples it to the selected checkpoint's sample rate.
2. A DataLoader worker runs model-specific, non-trainable preprocessing. It produces ordered windows only where the model needs them.
3. The audio backbone encodes windows in configurable mini-batches. The adapter restores chronological token order and removes invalid tail tokens.
4. Optional persistent caching stores unprojected backbone token features for frozen models.
5. The trainable width projection pads each clip to the longest token sequence in the batch and returns a Boolean attention mask.
6. The token encoder and BART decoder use that mask in self-attention and cross-attention.

| Model | Sample rate | Preprocessing | Window policy | Raw output adapter |
| --- | ---: | --- | --- | --- |
| CLAP (`laion/clap-htsat-unfused`) | 48 kHz | Checkpoint `ClapFeatureExtractor` | Its native 10-second maximum; no waveform is discarded | Undo the model's frequency grouping, then put chronological time first |
| Dasheng (`mispeech/dasheng-base`) | 16 kHz | Checkpoint `AutoFeatureExtractor` | The model's configured Mel `target_length` (1008 frames for the default checkpoint) | Use the hidden-state tensor, not pooled logits |
| BEATs (official pretrained `.pt`) | 16 kHz | Official 128-bin Kaldi fbank and normalization | Full clip by default; `beats_window_seconds` can cap memory | Keep time-major frequency patches and pass a patch mask to its transformer |

The default `audio_args.max_duration_seconds` is null, so the dataset does not crop full clips. An explicit duration cap can be used for very long data. `audio_args.random_crop: true` makes the crop stochastic and disables the persistent feature cache. Resampling is performed once, using the sample rate returned by `torchaudio.load`; all lengths are measured afterward.

## Configuration and commands

Select the backbone in `settings/settings.yaml` or with `--encoder`:

```bash
python lightningTrain.py --mode train --encoder dasheng
python lightningTrain.py --mode train --encoder clap
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python lightningTrain.py --mode train --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt
```

`audio_encoder_args.backbone_batch_size` caps the number of windows in one backbone call. `token_encoder_args.max_position_embeddings` sets the BART audio-token position limit; the model raises an error when exceeded rather than silently truncating audio. BEATs requires the official source on `PYTHONPATH` and a pretrained, not classifier-finetuned, checkpoint.

To reuse frozen backbone features across captions and epochs, set `audio_encoder_args.cache_dir` or populate the cache before training:

```bash
python -m tools.cache_audio_features --encoder dasheng --cache-dir outputs/dasheng_cache
python lightningTrain.py --mode train --encoder dasheng --config settings/settings.yaml
```

The training config must specify the same `cache_dir`. Cache keys include the loaded backbone weights, preprocessing settings, and resampled waveform content. The cache stores features before the trainable width projection. Fine-tuning (`freeze: false`) and random cropping always encode online. The cache tool visits each unique training audio path once.

The old fixed 94-token encoder interface and spectrogram addition path were removed. Legacy checkpoints are not shape-compatible with the new token encoder. `--init-weights` can still warm-start compatible non-encoder tensors; a full `--checkpoint` resume requires a checkpoint created with this architecture.

## Verification and limits

Offline contract tests exercise batching, ordering, masks, gradients, and cache reuse with small fake backbones. Real checkpoints can be checked individually:

```bash
python -m unittest discover -s tests
python -m tools.check_audio_encoders --encoder clap
python -m tools.check_audio_encoders --encoder dasheng
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.check_audio_encoders --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt
```

The official [CLAP feature extractor](https://huggingface.co/laion/clap-htsat-unfused/blob/main/preprocessor_config.json) has a fixed 10-second input and no audio attention mask in [ClapAudioModel](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/clap/modeling_clap.py). The last short CLAP window is zero padded for the frontend. Its output token mask is estimated from the valid sample fraction; CLAP may still mix padded context into valid features internally. [Dasheng](https://huggingface.co/mispeech/dasheng-base/blob/main/modeling_dasheng.py) also has no attention-mask argument. Its final native context window can mix its padding into valid features, although invalid output tokens are removed before downstream attention. [BEATs](https://github.com/microsoft/unilm/blob/master/beats/BEATs.py) accepts a transformer token mask; this adapter builds it from the true fbank frame count and the checkpoint patch size rather than from zero waveform values.

No pretrained model weights or BEATs checkpoint are included in this repository. The real-backbone smoke checks require those external assets, and their results should be recorded before claiming checkpoint-specific behavior is fully verified.

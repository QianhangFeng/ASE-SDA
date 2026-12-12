# Variable-length audio encoders and offline features

CLAP, Dasheng, and BEATs expose variable-length, unprojected token sequences. Both feature modes feed the same trainable width projection, semantic network (Q-Former or BART token encoder), and BART decoder:

- **Online** (`audio_encoder_args.feature_mode: online`, the default): the dataset loads audio, the DataLoader preprocesses it, and the backbone runs during each batch. The older optional `audio_encoder_args.cache_dir` is a lazy cache for a *loaded, frozen* backbone; it does not eliminate backbone construction or preprocessing.
- **Offline** (`feature_mode: offline`): a separate extraction job writes one contiguous `[total_tokens, embedding_dim]` tensor per encoder and split, *before* the trainable projection. The dataset slices each clip by offset, pads it dynamically, and supplies a Boolean token mask. No WAV, pretrained audio backbone, model-specific feature extractor, or spectrogram is accessed during offline training, validation, or evaluation. The projection and all downstream modules remain trainable. Offline mode ignores `random_crop`, `mixup`, and `use_spec`; ordinary model dropout is unchanged.

| Encoder | Sample rate | Window and valid-token policy | Saved feature layout |
| --- | ---: | --- | --- |
| CLAP (`laion/clap-htsat-unfused`) | 48 kHz | Native 10-second maximum; padded tail contributes only its estimated valid time patches | `[time patches × frequency patches, channels]`, time-major and frequency-minor |
| Dasheng (`mispeech/dasheng-base`) | 16 kHz | Mel frames split at configured `target_length`; valid patch count follows checkpoint patch size and stride | `[time patches, embed_dim]` |
| BEATs (official pretrained `.pt`) | 16 kHz | Full clip by default, or `beats_window_seconds` windows; incomplete time patches are excluded | `[time patches × frequency patches, encoder_embed_dim]`, time-major and frequency-minor |

CLAP's frequency patches are **tokens in the cache**, not folded into its saved embedding dimension. For the existing caption architecture, they are grouped back into one time token immediately before the trainable width projection, preserving the original projection shape and downstream token count. No valid native tokens are pooled, compressed, or arbitrarily truncated in the cache. Ordered window features are concatenated per audio. Cache metadata includes per-window token offsets/counts, valid input units, time/frequency patch counts, patch size where applicable, and flatten order. `audio_args.max_duration_seconds: null` preserves the full clip; a duration cap intentionally caches only that crop. Offline mode ignores `random_crop`; extraction must use a deterministic crop policy.

## Audited encoder tensors and masks

Here `W` is the number of windows, `B` is the number of clips, `T` is a window's
time-patch count, `N` is the valid time-patch count across a clip, and `L` is the
longest downstream sequence in a batch. The dimensions below are from the local
pretrained checkpoints and default `hidden_size: 768`; another checkpoint may
have different geometry. The cache stores **all valid native patches**, before
the trainable downstream projection.

| Encoder | Input to backbone and preprocessing | Raw backbone output; cached shape | Padding and valid-token mask | Downstream pooling/projection |
| --- | --- | --- | --- | --- |
| CLAP | Mono 48 kHz; each at-most-10-second window goes through `ClapFeatureExtractor` to `input_features [W,1,1001,64]` and `is_longer [W,1]`. | `audio_model.last_hidden_state [W,C,grouped_F,grouped_T]`; ungroup frequency and flatten time-major/frequency-minor to `[W,T*8,768]`. Cache `[N*8,768]`. Time patches represent chronological audio; eight frequency patches are distinct tokens within each time patch. | The frontend zero-pads short windows and exposes no backbone attention mask. The adapter estimates valid time patches from valid samples, retains whole frequency rows, and removes the invalid tail. After batch padding the raw mask is `bool [B,max(N*8)]`, `True=valid`. | Group each eight frequency patches by concatenation, **not averaging**, to `[B,L,6144]`; trainable `Linear(6144,768)`. Downstream mask is `bool [B,L]` with `True=valid`. |
| Dasheng | Mono 16 kHz; 64-bin log-mel dB features (512-point FFT, 160-sample hop) in padded `[W,64,1008]` windows. | `AutoModel.hidden_states [W,T,768]`; cache `[N,768]`. Tokens cover time patches, with the mel frequency axis already represented inside each embedding. | Frontend zero-pads the final window; backbone has no attention-mask argument. Valid token count is `floor((valid_mel_frames-4)/4)+1` for patch size/stride 4. Batch mask is `bool [B,L]`, `True=valid`. | No pooling; `Identity` projection when raw and configured hidden widths are both 768 (otherwise a trainable linear width adapter). |
| BEATs | Mono 16 kHz; normalized Kaldi 128-bin fbank, 25 ms frame/10 ms shift, padded `[W,frames,128]`. | Conv2d 16-by-16/stride-16 patches `[W,768,time_patches,8]`; official transformer output `[W,T*8,768]`, flattened time-major/frequency-minor; cache `[N*8,768]`. Time and frequency patches remain separate tokens. | Transformer receives `bool [W,T*8]` with `True=padding`, derived from `floor(valid_fbank_frames/16)` time patches and repeated for eight frequency patches. Invalid tail is removed before caching. Batch mask is `bool [B,L]`, `True=valid`. | No pooling; `Identity` projection at the local 768-to-768 width (otherwise a trainable width adapter). |

The common downstream mask is passed as `True=valid` through collation and
projection. Q-Former converts it to integer `1=valid, 0=padding` and then to
its additive cross-attention mask; the BART semantic encoder and decoder also
receive `1=valid`. Query tokens have an all-valid mask. No mask reversal or
batch-broadcasting error was found in the audited path.

`python -m tools.check_audio_equivalence --encoder <clap|dasheng|beats>` uses actual pretrained encoders,
fixed preprocessing, and FP32 cache storage. It compares online and consolidated
projected features and Boolean masks in mmap and preload modes after deleting
the source WAV. The local
checks found maximum absolute feature difference `0` for Dasheng (valid token
counts 25/12), CLAP (3/2 downstream time tokens; 24/16 raw patch tokens), and
BEATs (48/24 patch tokens). CLAP and Dasheng can still mix zero-padded context
into retained valid tokens **inside** their pretrained backbones because those
frontends do not expose a native padding attention mask; this is an encoder
limitation shared by online extraction and the saved offline features.

## Preflight before full extraction

Install the dependencies in [SETUP.md](./SETUP.md) and provide real checkpoint assets. BEATs additionally requires the official `microsoft/unilm/beats` code on `PYTHONPATH` and an official **pretrained**, not classifier-finetuned, checkpoint. The repository does not include audio model weights, the BEATs checkpoint, or audio WAV files. Check each real adapter's token shape and padding before starting a large job:

```bash
python -m unittest discover -s tests
python -m tools.check_audio_encoders --encoder clap
python -m tools.check_audio_encoders --encoder dasheng
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.check_audio_encoders --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt
```

Next, extract a few **real** files from each split and inspect the reported token counts, dimensions, errors, and records. `--verify-samples` checks exact equality at the chosen storage dtype after extraction and before publishing the consolidated archive:

```bash
python -m tools.cache_audio_features --encoder clap --split development --split validation --split evaluation --limit 2 --verify-samples 2 --cache-dir outputs/feature-preflight
python -m tools.cache_audio_features --encoder dasheng --split development --split validation --split evaluation --limit 2 --verify-samples 2 --cache-dir outputs/feature-preflight
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.cache_audio_features --encoder beats --split development --split validation --split evaluation --limit 2 --verify-samples 2 --beats-checkpoint /path/to/BEATs_iter3.pt --cache-dir outputs/feature-preflight
```

These are checkpoint-specific preflights; fake-backbone unit tests alone cannot establish real pretrained output geometry. A loaded FP32 record should match `AudioEncoderModel.extract_raw` for the same audio, preprocessing, and weights. The built-in `--verify-samples` checks this extraction-to-cache-read round trip. FP16/BF16 storage introduces expected quantization differences.

## Populate the reusable cache

The command below visits all three encoders and all three Clotho splits by default. `--encoder` and `--split` may each be repeated to select smaller jobs. Provide the BEATs checkpoint either on the command line or in the configuration:

```bash
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.cache_audio_features --cache-dir outputs/audio_features --beats-checkpoint /path/to/BEATs_iter3.pt --device cuda --batch-size 8 --num-workers 4 --storage-dtype fp32
```

Training reads only `<cache-dir>/<encoder>/<development|validation|evaluation>.pt`.
Each archive includes a contiguous token tensor, Boolean validity mask,
`int64` offsets of length `num_audio + 1`, ordered audio IDs, and extraction
metadata (including original window geometry). A clip's five captions share
one record. `fp32` is the default storage precision; `fp16` and `bf16` are
available. Feature dtype must be consistent within a split.

Extraction stages a record for each source in the original hashed directory
layout (`<encoder>/<split>/<hash-prefix>/<path-hash>.pt`). A restart skips
matching, valid stages **before decoding**; `--overwrite` re-extracts.
Consolidation streams the records through a temporary on-disk tensor, checks
all records, verifies the archive, then atomically replaces the final `.pt`
file. Allow extra disk space for the staging tensor and temporary archive
(roughly twice the split's raw feature size while publishing). Keep the
per-audio stages if you intend to resume or rebuild later; they are not
training data.

Migrate existing per-audio files without a backbone or source WAV decode:

```bash
python -m tools.cache_audio_features --cache-dir outputs/audio_features --migrate-only --encoder dasheng
```

Use `--legacy-cache-dir` when the source cache and destination differ. Pass the
same extraction settings, including `--model-name` or `--beats-checkpoint`
if used. A partial `--limit` run is for smoke testing in a separate cache root;
normal offline loaders require a record for every requested clip.

Lookup uses the configured path without probing the source; the original
resolved path, size, and modification time are preserved as provenance.
Offline loading checks the same extraction configuration identity without
loading the backbone. It cannot detect WAV or BEATs checkpoint changes after
extraction; use `--overwrite` after changing inputs or weights, and prefer
immutable Hugging Face revisions. Migration additionally recognizes the older
identity that included checkpoint size and modification time, but only if the
original settings and (for BEATs) the original checkpoint statistics match.

## Train and validate from cached features

Set `audio_encoder_args.feature_mode: offline` and `audio_encoder_args.offline_cache_root` in [settings.yaml](./settings/settings.yaml), or use CLI overrides. Encoder, model ID/revision, BEATs checkpoint identity, sample rate, window policy, and duration cap must match extraction. Missing or incompatible files fail loudly instead of silently encoding online. Training reads **development** cache only; validation/selection reads **validation** cache only; final evaluation reads **evaluation** cache only after validation has selected the best checkpoint. Cache all three splits for a full experiment.

Select `audio_encoder_args.offline_loading: mmap` (default), or pass
`--offline-loading preload` for eager CPU storage. Spawned mmap workers open
their own mappings once, with disk pages cached by the OS. Preload shares the
feature/mask storage with workers without duplicating it per worker. Ensure
enough RAM, and shared-memory capacity on Linux; if allocation fails, choose
mmap or preload with `--num-workers 0`. If native mapping is unavailable, use
`--offline-loading preload --num-workers 0` to force direct CPU loading.

```bash
python lightningTrain.py --mode train --encoder clap --feature-mode offline --offline-cache-root outputs/audio_features --smoke
python lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features --smoke
python lightningTrain.py --mode train --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt --feature-mode offline --offline-cache-root outputs/audio_features --smoke
```

In offline mode, `--smoke` selects two cached audio files per train/validation split and runs one training batch plus one validation batch, including caption generation. It skips full SPIDEr scoring and final evaluation; a smoke checkpoint is not a validation-selected best model. Run all three on actual data and checkpoints before a full experiment; remove `--smoke` for full training. `--mode validate` requires `--checkpoint` or `--init-weights`; `--mode evaluate` requires a validation-selected `--checkpoint`. `audio_encoder_args.freeze: false` cannot use offline mode, because backbone fine-tuning needs live forwards. `token_encoder_args.max_position_embeddings` still limits the BART-style semantic encoder; an overlong sequence raises an error rather than discarding tokens.

The previous fixed 94-token interface is not used. CLAP's saved native patch-token layout is unfolded only for caching; the caption model retains its historical frequency-folded trainable projection. `--init-weights` warm-starts only compatible non-encoder tensors; use a same-architecture checkpoint to resume a full run.

## Frontend padding limits

The [CLAP frontend](https://huggingface.co/laion/clap-htsat-unfused/blob/main/preprocessor_config.json) has a fixed 10-second input and no audio attention mask in [ClapAudioModel](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/clap/modeling_clap.py). Its final short window is zero-padded. The adapter removes estimated invalid output time patches, but CLAP can still mix padded context into valid features internally. [Dasheng](https://huggingface.co/mispeech/dasheng-base/blob/main/modeling_dasheng.py) also has no attention-mask argument, so its final native window can mix padding into valid hidden states before invalid tail tokens are removed. [BEATs](https://github.com/microsoft/unilm/blob/master/beats/BEATs.py) receives a patch-level transformer mask derived from true fbank frame counts and checkpoint patch size. These are properties of the original frontends, not additional offline-cache compression.

# Training pipeline audit and refactor

This is a historical audit. For current experiment paths, consolidated offline
features, and caption evaluation setup, see [README.md](../README.md) and
[ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md).

This report records the source-level audit and the tests run in the local
Windows/Python 3.12 environment. It does not infer behavior from the README.

## Findings, causes, and changes

| Original problem | Root cause in source | Change |
| --- | --- | --- |
| Clotho validation captions were optimized on, and evaluation was used for checkpoint selection. | `Total_dataset` appended both `train` and `val`; `Data_iter.val_dataloader()` constructed `split='test'`. | [captionmodule.py](../data_handling/captionmodule.py) now maps train/val/test to development/validation/evaluation separately. [caption_dataset.py](../data_handling/caption_dataset.py) groups validation's five references per clip, just as evaluation does. The dormant auxiliary-data flags fail explicitly if enabled. |
| No automatic held-out evaluation from the best validation checkpoint. | [lightningTrain.py](../lightningTrain.py) only called `fit` or `validate`; the model had no `test_step`. | Full training now selects `val_spider`, then loads the best checkpoint in a separate test Trainer and logger. `--mode evaluate --checkpoint` supports explicit evaluation; smoke/skip-validation cannot perform final evaluation. |
| Evaluation could tune beam size on held-out scores. | Validation scoring maximized SPIDEr over beams 2/3/4; an equivalent final scoring loop would reselect on evaluation. | [new_bart_token_enc.py](../models/new_bart_token_enc.py) selects the beam on validation, stores it in the checkpoint, and scores only that beam on evaluation. Checkpoints without a validation-selected beam cannot be evaluated. |
| Offline training still decoded WAVs and computed spectrograms. | `Data_iter` enabled `with_specs` on the offline collator; `CachedCaptionDataset.__getitem__` called `resample` to attach a waveform. | [captionmodule.py](../data_handling/captionmodule.py) and [audio_preprocessing.py](../data_handling/audio_preprocessing.py) now keep offline batches feature-only. The cached dataset never calls `resample`. |
| Cache reads required the source WAV and BEATs checkpoint metadata. | `OfflineFeatureStore.load` called `_source` for size/mtime; the config fingerprint called `checkpoint.stat()`. | [feature_cache.py](../models/feature_cache.py) now verifies the saved source path and stable extraction settings without probing audio or checkpoint files. Source size/mtime remain provenance fields recorded at extraction. |
| Offline augmentation could alter cached features or force WAV reads. | Mixup was controlled solely by `data_args.mixup`; spectrogram noise solely by `use_spec`; `random_crop` was treated as a cache error. | Offline mode ignores these audio augmentation flags in [new_bart_token_enc.py](../models/new_bart_token_enc.py) and the offline data path. Online augmentation and model dropout remain unchanged. |
| `scheduler: cosine` did not control the actual schedule. | `configure_optimizers` hard-coded StepLR(10, 0.1) and a five-epoch `GradualWarmupScheduler`. | [schedulers.py](../tools/schedulers.py) builds configured cosine or step schedules with explicit epoch/step interval, warmup, step size, gamma, and cosine minimum LR. [settings.yaml](../settings/settings.yaml) names every active option. Unsupported values fail explicitly. |
| Training loss and LR were absent from CSV logs. | `training_step` returned the loss without `self.log`; no parameter-group LR logging existed. | [new_bart_token_enc.py](../models/new_bart_token_enc.py) logs step loss, batch-size-weighted epoch loss, validation/evaluation loss, stage-prefixed SPIDEr, each optimizer-group LR, global step, and epoch. The current model has one cross-entropy loss component, so no component decomposition exists. LR/counter logging uses Python scalars; no additional `.item()` call was added to the training hot path. |

## Data flow before and after

| Stage | Before | After |
| --- | --- | --- |
| Train | Development + validation caption rows; optional WAV/spec augmentation even offline | Development only. Online: WAV -> resample -> model-specific frontend -> backbone -> projection -> semantic encoder -> decoder. Offline: caption CSV + cached raw features/metadata -> padding and valid mask -> projection -> semantic encoder -> decoder. No audio decoding, frontend, backbone, or audio augmentation. |
| Validation/selection | Evaluation loader; best SPIDEr from that data | Validation loader with five references per clip; validation SPIDEr selects beam, early stopping, and best checkpoint. |
| Final evaluation | No distinct entry flow; test loader duplicated evaluation-as-validation | Evaluation loader only after training and selection; reload validation-selected best checkpoint; one saved beam; separate `eval_*` logs and caption CSV. |

No audio encoder backbone is constructed in offline mode. Cached features are
unprojected; the width adapter, Q-Former or BART semantic encoder, token
projection, and decoder remain trainable. Missing/incompatible cache entries
raise instead of falling back to online encoding.

## Encoder output and mask comparison

`W` means backbone windows, `B` means clips, `T` means time patches per window,
`N` means valid time patches across a clip, and `L` means the maximum downstream
sequence length in a batch. Dimensions below refer to the locally available
pretrained checkpoints and default hidden width 768. See
[ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md#audited-encoder-tensors-and-masks)
for preprocessing and geometry details.

| Encoder | Input and native output | Cached raw tokens | Mask and padding | Pooling and projection |
| --- | --- | --- | --- | --- |
| CLAP | Mono 48 kHz; frontend `[W,1,1001,64]`; `last_hidden_state [W,C,grouped_F,grouped_T]`, ungrouped to `[W,T*8,768]` | `[N*8,768]` in time-major/frequency-minor order | Short frontend windows zero-padded; valid time patches estimated from input samples; raw `bool [B,max(N*8)]`, `True=valid`; downstream `bool [B,L]` | Eight frequency patches concatenated per time step to 6144 channels, then trainable `Linear(6144,768)`; no averaging |
| Dasheng | Mono 16 kHz; 64-bin log-mel `[W,64,1008]`; `hidden_states [W,T,768]` | `[N,768]` | Final frontend window padded; valid count from mel-frame patch size/stride 4; `bool [B,L]`, `True=valid` | No pooling; identity width adapter at 768 |
| BEATs | Mono 16 kHz; normalized 128-bin fbank `[W,frames,128]`; conv patch map `[W,768,T,8]`; transformer `[W,T*8,768]` | `[N*8,768]` in time-major/frequency-minor order | Transformer internal `bool [W,T*8]`, `True=padding`; invalid tail removed; downstream `bool [B,L]`, `True=valid` | No pooling; identity width adapter at 768 |

Q-Former receives `1=valid, 0=padding` and converts it to the additive
cross-attention mask. Query tokens are all valid. BART semantic attention and
decoder cross-attention receive the same valid-token convention. CLAP and
Dasheng lack native backbone padding masks, so internally padded context may
affect retained valid tokens; this limitation is shared by online extraction
and offline cache reuse. No additional pooling, truncation, mask inversion, or
broadcasting error was found in the audited downstream path.

## Verification

| Check | Actual result |
| --- | --- |
| Full repository unit suite | `python -m unittest discover -s tests -v`: 47 tests passed, 0 failures. |
| Split isolation, offline without WAV, missing-cache failure, augmentation bypass | Passed in [test_data_split_and_offline.py](../tests/test_data_split_and_offline.py) and [test_offline_pipeline.py](../tests/test_offline_pipeline.py). |
| Three real-pretrained online/offline equivalence checks | Passed with [check_audio_equivalence.py](../tools/check_audio_equivalence.py): projected FP32 features had maximum absolute difference 0 and Boolean masks matched exactly, including unequal sequence lengths. The temporary source WAVs were removed before offline reads. |
| Real offline training smoke, each encoder | Passed for Dasheng, CLAP, and BEATs with actual local pretrained assets and two cached clips per development/validation split: one training batch, one validation batch, batch size 2, one epoch, zero DataLoader workers, GPU execution, exit code 0 for each. The first Dasheng attempt correctly failed on an incompatible legacy cache identity; after deliberate re-extraction of two records per split for each encoder, all three runs passed. |
| Scheduler selection, per-group LR, resume state, CSV metrics, fixed evaluation beam | Passed in [test_training_schedule_logging.py](../tests/test_training_schedule_logging.py). |
| Validation-selected checkpoint used for final evaluation | Passed in [test_training_entry.py](../tests/test_training_entry.py), including a real Lightning two-epoch run where the final test restored the epoch-0 best checkpoint rather than the last epoch. |

The real offline smokes used `lightningTrain.py --mode train --smoke
--feature-mode offline --offline-cache-root outputs/offline_feature_cache
--exp-name audit_<encoder> --batch-size 2 --num-workers 0` with the matching
`--encoder` and local `--encoder-model` (Dasheng/CLAP) or `--beats-checkpoint`
(BEATs). `HF_HUB_OFFLINE=1` prevented network downloads. They exercise actual
training and validation forwards, but smoke mode intentionally does not score
SPIDEr or run final evaluation.

The equivalence command was run once per encoder with its local model asset:
`python -m tools.check_audio_equivalence --encoder dasheng --model-name
pretrained_models/dasheng-base`, the same command with `--encoder clap`,
`--duration-seconds 3`, and the local cached CLAP snapshot, and `--encoder beats --beats-checkpoint
pretrained_models/BEATs_iter3_plus_AS2M.pt`. Observed raw token counts for
long/short clips were Dasheng 25/12, CLAP 24/16 (downstream 3/2 time tokens),
and BEATs 48/24; every projected feature comparison had max absolute diff 0.

Each real smoke CSV contained `train_loss_step`, `train_loss_epoch`, `val_loss`,
`lr/qformer`, `lr/downstream`, `global_step`, and `epoch` (plus the diagnostic
`val_smoke_batches`). Observed train/validation losses were 8.5917/8.8808 for
Dasheng, 8.6391/8.7866 for CLAP, and 8.6944/8.8843 for BEATs. These are
one-batch wiring checks, not performance estimates. Offline WAV isolation was
also tested by deleting source files and patching resampling and spectrogram
construction to fail; no such calls occurred. The offline model test patches
audio-backbone construction to fail, and all three real smoke model summaries
contained only `CachedAudioEncoderModel` rather than a pretrained backbone.

## Limits and residual risks

- Full-dataset SPIDEr scoring and final held-out evaluation were not run locally:
  `coco_caption` and its Java metric dependencies are absent. The small
  Lightning integration test verifies checkpoint selection/restoration, but
  is not a model-quality result.
- Existing BEATs cache records whose identity included checkpoint size/mtime
  must be re-extracted under the stable identity. The cache loader deliberately
  rejects incompatible records rather than silently accepting them.
- Offline training cannot detect post-extraction changes to the source WAV or
  backbone checkpoint without accessing those files. Rebuild cache records
  whenever source data, weights, or preprocessing settings change.
- CLAP/Dasheng native frontends have no padding attention mask. A short padded
  window can mix zero context into retained features inside the backbone.
- Exact online/offline equality assumes the same backbone weights, fixed
  preprocessing, model evaluation state, and FP32 cache storage. FP16/BF16
  caches introduce quantization differences.

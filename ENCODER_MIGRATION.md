# CLAP / Dasheng / BEATs 编码器迁移

## 实施方案

1. 数据模块继续输出单声道波形，按编码器自动重采样：CLAP 为 48 kHz，Dasheng 和 BEATs 为 16 kHz。若显式设置了不匹配的 `audio_args.sr`，启动时直接报错。
2. 各编码器取逐帧或逐 patch 特征。CLAP、Dasheng 和 BEATs 都按 10 秒切窗，保留长音频各窗口的顺序；最后一个窗口补零。数据模块传递每条音频的真实长度，短音频不会把批次补零部分当成有效窗口。特征经可训练的宽度投影和时间插值，统一为 `[batch, token_encoder_args.seq_len, token_encoder_args.hidden_size]`，默认 `[B, 94, 768]`。下游 token encoder、BART 解码器的训练和生成入口共用这一接口。
3. `audio_encoder_args.freeze` 只冻结预训练主干；如需宽度投影，投影层仍可训练。更换编码器后，使用 `--init-weights` 可迁移旧模型中形状匹配的非 encoder 参数；Lightning `--checkpoint` 仅用于同一编码器的完整恢复。

## 准备环境

建议 Python 3.10 或更新版本。安装与设备匹配的 PyTorch、torchaudio，再安装项目所需的 `transformers`（4.x，含 CLAP）、`pytorch-lightning`、`ruamel.yaml`、`librosa`、`pandas`、`tokenizers`、`warmup-scheduler`。验证的 SPIDEr 指标另外需要 `coco_caption` 包及其运行依赖，当前仓库没有包含它。训练数据和 CSV 路径仍需在 [settings/settings.yaml](settings/settings.yaml) 中改为本机路径。

| 编码器 | 默认权重 | 数据采样率 | 特征接口 |
| --- | --- | ---: | --- |
| CLAP | [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused) | 48 kHz | `ClapAudioModel(...).last_hidden_state` |
| Dasheng | [`mispeech/dasheng-base`](https://huggingface.co/mispeech/dasheng-base) | 16 kHz | `AutoModel(...).hidden_states`，需要 `trust_remote_code=True` |
| BEATs | [官方预训练模型](https://github.com/microsoft/unilm/tree/master/beats)的本地 `.pt` 文件 | 16 kHz | `BEATs.extract_features(...)[0]` |

CLAP 和 Dasheng 的权重会由 Hugging Face 下载，也可以在 `audio_encoder_args.model_name` 指向已有的本地模型目录。Dasheng 使用其模型仓库发布的 Python 代码，运行前应核对所选模型来源。BEATs 还需将官方 `microsoft/unilm/beats` 源码目录放入 `PYTHONPATH`，并将 `audio_encoder_args.checkpoint_path` 指向**预训练**检查点；AudioSet 分类微调检查点只返回类别分数，不适用于此处的序列特征。

## 运行

在项目根目录运行：

```bash
python lightningTrain.py --mode train --encoder dasheng
python lightningTrain.py --mode train --encoder clap
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python lightningTrain.py --mode train --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt

# 从旧 caption 模型迁移匹配的解码器和 token encoder 参数：
python lightningTrain.py --mode train --encoder dasheng --init-weights /path/to/legacy.pt

# 同一编码器训练得到的 Lightning checkpoint：
python lightningTrain.py --mode validate --encoder dasheng --checkpoint /path/to/model.ckpt
```

`--encoder` 覆盖 YAML 里的 `model_arch`；若直接编辑 YAML，将 `model_name` 保持为 `null` 就会采用该编码器的默认权重。输出目录带编码器名，避免实验互相覆盖。`training.devices`、`training.accelerator` 和 `training.precision` 可在 YAML 中指定，默认使用自动设备选择和单设备。

项目原有的 `label_tagging.py` 是另一个已失效的 AudioSet 分类脚本：它引用未包含在仓库里的旧模块和 ConvNeXt 类别头。CLAP/Dasheng/BEATs 的序列特征不能直接当作那一脚本的类别概率；它不属于当前 caption 训练/生成流程，需要单独的分类头和权重才能迁移。

## 检查

```bash
python -m unittest discover -s tests
```

离线测试用假的主干检查单条/多条音频、切窗顺序、输出尺寸和冻结行为；真实权重的加载与完整训练还需要上述外部包、数据和检查点。

准备好依赖和权重后，可先独立检查真实模型的加载、特征维度及混合长度批次，无需下载 caption 数据：

```bash
python -m tools.check_audio_encoders --encoder clap
python -m tools.check_audio_encoders --encoder dasheng
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.check_audio_encoders --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt
```

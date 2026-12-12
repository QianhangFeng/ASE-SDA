"""Configuration for the interchangeable audio encoders."""

from transformers import PretrainedConfig

from models.encoder_specs import encoder_spec, resolve_encoder_model
from models.pretrained_resources import checkpoint_checksum


class AudioEncoderConfig(PretrainedConfig):
    model_type = "audio_encoder"

    def __init__(
        self,
        model_arch="dasheng",
        model_name=None,
        pretrained=True,
        freeze=True,
        checkpoint_path=None,
        revision=None,
        cache_dir=None,
        backbone_batch_size=16,
        beats_window_seconds=None,
        audio_args=None,
        hidden_size=768,
        checkpoint_sha256=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        spec = encoder_spec(model_arch)
        if not pretrained:
            raise ValueError("Only pretrained CLAP, Dasheng and BEATs encoders are supported.")
        if audio_args is not None and audio_args.get("sr") not in (None, spec["sample_rate"]):
            raise ValueError(
                f"{model_arch} requires {spec['sample_rate']} Hz audio; "
                f"received {audio_args['sr']} Hz."
            )
        if hidden_size <= 0 or backbone_batch_size <= 0:
            raise ValueError("hidden_size and backbone_batch_size must be positive.")
        if beats_window_seconds is not None and beats_window_seconds <= 0:
            raise ValueError("beats_window_seconds must be positive.")

        self.model_arch = model_arch
        self.model_name, self.revision = resolve_encoder_model(model_arch, model_name, revision)
        self.pretrained = pretrained
        self.freeze = freeze
        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = checkpoint_checksum(checkpoint_sha256)
        self.cache_dir = cache_dir if freeze and not (audio_args or {}).get("random_crop", False) else None
        self.backbone_batch_size = backbone_batch_size
        self.beats_window_seconds = beats_window_seconds
        self.sample_rate = spec["sample_rate"]
        self.hidden_size = hidden_size

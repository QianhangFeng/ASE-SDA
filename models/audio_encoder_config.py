"""Configuration for the interchangeable audio encoders."""

from transformers import PretrainedConfig

from models.encoder_specs import encoder_spec


class AudioEncoderConfig(PretrainedConfig):
    model_type = "audio_encoder"

    def __init__(
        self,
        model_arch="dasheng",
        model_name=None,
        pretrained=True,
        freeze=True,
        checkpoint_path=None,
        audio_args=None,
        hidden_size=768,
        seq_len=94,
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
        if hidden_size <= 0 or seq_len <= 0:
            raise ValueError("hidden_size and seq_len must be positive.")

        self.model_arch = model_arch
        self.model_name = model_name or spec["model_name"]
        self.pretrained = pretrained
        self.freeze = freeze
        self.checkpoint_path = checkpoint_path
        self.sample_rate = spec["sample_rate"]
        self.hidden_size = hidden_size
        self.seq_len = seq_len

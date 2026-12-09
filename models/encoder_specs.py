"""Shared input requirements for the supported audio encoders."""

ENCODER_SPECS = {
    "clap": {"sample_rate": 48000, "model_name": "laion/clap-htsat-unfused"},
    "dasheng": {"sample_rate": 16000, "model_name": "mispeech/dasheng-base"},
    "beats": {"sample_rate": 16000, "model_name": "beats"},
}


def encoder_spec(model_arch):
    try:
        return ENCODER_SPECS[model_arch]
    except KeyError as exc:
        names = ", ".join(ENCODER_SPECS)
        raise ValueError(f"Unknown audio encoder {model_arch!r}; choose {names}.") from exc


def resolve_audio_args(config):
    """Return audio settings with the selected encoder's required sample rate."""
    model_arch = config["audio_encoder_args"]["model_arch"]
    required_sr = encoder_spec(model_arch)["sample_rate"]
    audio_args = dict(config["audio_args"])
    configured_sr = audio_args.get("sr")
    if configured_sr is not None and configured_sr != required_sr:
        raise ValueError(
            f"{model_arch} requires {required_sr} Hz audio, but audio_args.sr is "
            f"{configured_sr}. Set audio_args.sr to null (automatic) or {required_sr}."
        )
    audio_args["sr"] = required_sr
    return audio_args

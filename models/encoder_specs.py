"""Shared input requirements for the supported audio encoders."""

ENCODER_SPECS = {
    "clap": {
        "sample_rate": 48000,
        "model_name": "laion/clap-htsat-unfused",
        "revision": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
    },
    "dasheng": {
        "sample_rate": 16000,
        "model_name": "mispeech/dasheng-base",
        "revision": "e0b0a27818689e59010bdd7739475e33090dff11",
    },
    "beats": {"sample_rate": 16000, "model_name": "beats"},
}


def encoder_spec(model_arch):
    try:
        return ENCODER_SPECS[model_arch]
    except KeyError as exc:
        names = ", ".join(ENCODER_SPECS)
        raise ValueError(f"Unknown audio encoder {model_arch!r}; choose {names}.") from exc


def resolve_encoder_model(model_arch, model_name=None, revision=None):
    """Resolve the built-in Hub revision only for its matching default model ID."""
    spec = encoder_spec(model_arch)
    model_name = model_name or spec["model_name"]
    if revision is None and model_name == spec["model_name"]:
        revision = spec.get("revision")
    return model_name, revision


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

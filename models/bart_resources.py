"""Choose the pinned default BART configuration without consulting a Hub cache."""

from pathlib import Path


BART_BASE = "facebook/bart-base"
BART_BASE_REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"
BART_BASE_CONFIG = Path(__file__).resolve().parents[1] / "settings" / "bart-base-config.json"


def bart_source(decoder_args, *, config_only):
    name = decoder_args["name"]
    revision = decoder_args.get("revision")
    if name == BART_BASE:
        revision = revision or BART_BASE_REVISION
        if config_only and revision == BART_BASE_REVISION:
            return str(BART_BASE_CONFIG), {}
    return name, {"revision": revision} if revision else {}

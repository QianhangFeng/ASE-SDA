"""Official, byte-pinned inputs for the project's default audio backbones."""

from dataclasses import dataclass
from pathlib import Path

from models.encoder_specs import encoder_spec
from tools.resource_download import download_verified, file_digest


PRETRAINED_ROOT = Path(__file__).resolve().parents[1] / "pretrained_models"
BEATS_SOURCE_DIR = PRETRAINED_ROOT / "unilm" / "beats"


@dataclass(frozen=True)
class Artifact:
    url: str
    path: Path
    sha256: str
    size: int

    def status(self):
        if not self.path.is_file():
            return "missing"
        if self.path.stat().st_size != self.size or file_digest(self.path) != self.sha256:
            return "corrupted"
        return "available"

    def acquire(self):
        return download_verified(self.url, self.path, self.sha256, size=self.size)


def _hub_artifacts(encoder, directory, files):
    spec = encoder_spec(encoder)
    base = f"https://huggingface.co/{spec['model_name']}/resolve/{spec['revision']}"
    return tuple(
        Artifact(f"{base}/{name}", directory / name, sha256, size)
        for name, size, sha256 in files
    )


DASHENG_ARTIFACTS = _hub_artifacts("dasheng", PRETRAINED_ROOT / "dasheng-base", (
    ("config.json", 518, "b9ff40da4167dd776cb2fe084c9a80c0fdd6568c3b995e0255b46a9d435e7b80"),
    ("preprocessor_config.json", 445, "16b23e7bd7eb867d288aa4cea8a9a9531f5ebb60534b14154feaaad10dc34f6c"),
    ("configuration_dasheng.py", 2798, "7a524b9d37c0e0392b75bbfb0fe5e2d1f60f62a8f2c46917bb186b638580966b"),
    ("feature_extraction_dasheng.py", 6717, "78139c9219ff9bc48f9c5f86fb3fba9e727cb765679a92db69066d5caeb9875c"),
    ("modeling_dasheng.py", 19639, "a7908ca04b9e3ec3c6fb04b3719d5ae180d555383cbe8ab4bd2f35be272cbe99"),
    ("model.safetensors", 341807392, "adaa439ebec13933501242364a29b7912c2695d0354061b278c873438b2736c3"),
))

# Keep using the established repo-local snapshot path. It can be reconstructed
# directly and doesn't require a user-wide Hub cache or symlink privileges.
CLAP_ARTIFACTS = _hub_artifacts(
    "clap",
    PRETRAINED_ROOT / "hf_cache" / "models--laion--clap-htsat-unfused"
    / "snapshots" / encoder_spec("clap")["revision"],
    (
        ("config.json", 5390, "9efb9557bc804f2ca6e394486af2e45dfed0b18554909735a99c6220b84e4288"),
        ("preprocessor_config.json", 541, "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753"),
        ("pytorch_model.bin", 614525833, "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb"),
    ),
)

# These hashes pin the upstream source bytes, including on platforms where no
# Git executable is installed. Do not accept a changed upstream file silently.
BEATS_SOURCE_ARTIFACTS = tuple(
    Artifact(
        f"https://raw.githubusercontent.com/microsoft/unilm/master/beats/{name}",
        BEATS_SOURCE_DIR / name, sha256, size,
    )
    for name, size, sha256 in (
        ("modules.py", 7387, "edeb6b6cd6a784da749f932c3e0783c0bce556fc768d0d23a4d53d4b819eb424"),
        ("backbone.py", 30743, "31c0378379a7e0f1d1069f9da444fb86890fe1ea078959a2dcd39640cdcadbaa"),
        ("BEATs.py", 6798, "27f289db7c56ce26f2ceb50d3719854b91b2dec1c2830d8b1dd8de1bbee19eeb"),
    )
)
BEATS_CHECKPOINT = Artifact(
    "https://valle.blob.core.windows.net/share/BEATs/BEATs_iter3_plus_AS2M.pt",
    PRETRAINED_ROOT / "BEATs_iter3_plus_AS2M.pt",
    "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34",
    361499833,
)
ENCODER_ARTIFACTS = {
    "clap": CLAP_ARTIFACTS,
    "dasheng": DASHENG_ARTIFACTS,
    "beats": (*BEATS_SOURCE_ARTIFACTS, BEATS_CHECKPOINT),
}


def ensure_artifact(artifact, encoder):
    try:
        return artifact.acquire()
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(
            f"Could not prepare {encoder} resource {artifact.path}: {exc}. "
            f"Run uv run --locked -m tools.setup_audio_encoders --encoder {encoder}."
        ) from exc


def is_managed_hub_model(encoder, model_name, revision):
    spec = encoder_spec(encoder)
    return encoder != "beats" and (model_name, revision) == (spec["model_name"], spec["revision"])


def hub_model_input(encoder, model_name, revision, *, weights=False):
    """Prepare the exact managed Hub files, or honor a caller's override."""
    if not is_managed_hub_model(encoder, model_name, revision):
        local_path = Path(model_name).expanduser()
        return str(local_path) if local_path.is_dir() else model_name, {"revision": revision}

    artifacts = ENCODER_ARTIFACTS[encoder]
    for artifact in artifacts if weights else artifacts[:-1]:
        ensure_artifact(artifact, encoder)
    kwargs = {"local_files_only": True}
    if weights:
        # Never silently substitute the other weight format if an extra file is
        # present locally (CLAP's pinned main revision has no safetensors file).
        kwargs["use_safetensors"] = encoder == "dasheng"
    return str(artifacts[0].path.parent), kwargs


def checkpoint_checksum(sha256):
    if sha256 is None:
        return None
    if not isinstance(sha256, str) or len(sha256) != 64 or any(
        character not in "0123456789abcdefABCDEF" for character in sha256
    ):
        raise ValueError("checkpoint_sha256 must contain exactly 64 hexadecimal characters.")
    return sha256.lower()


def beats_checkpoint_path(path=None, sha256=None):
    """Resolve the managed default or an explicitly supplied checkpoint."""
    if path is None:
        if sha256 is not None and sha256 != BEATS_CHECKPOINT.sha256:
            raise ValueError("A non-default BEATs SHA-256 requires an explicit checkpoint_path.")
        return ensure_artifact(BEATS_CHECKPOINT, "beats")
    checkpoint = Path(path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"BEATs checkpoint not found: {checkpoint}")
    if sha256 is not None and file_digest(checkpoint) != sha256:
        raise ValueError(f"BEATs checkpoint SHA-256 does not match: {checkpoint}")
    return checkpoint

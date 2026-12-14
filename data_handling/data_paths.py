"""Resolve configured Clotho paths relative to this project, not the shell cwd."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLOTHO_PATH_KEYS = (
    "train_clotho_wav_path", "val_clotho_wav_path", "test_clotho_wav_path",
    "train_clotho_csv_path", "val_clotho_csv_path", "test_clotho_csv_path",
)


def resolve_clotho_paths(audio_args, project_root=PROJECT_ROOT):
    """Return audio args with Clotho paths anchored at the repository root.

    Absolute paths remain valid for cluster datasets; relative paths always mean
    paths under the repository root, independent of the launch directory.
    """
    resolved = dict(audio_args)
    root = Path(project_root).resolve()
    for key in CLOTHO_PATH_KEYS:
        if key not in resolved or resolved[key] is None:
            continue
        path = Path(resolved[key]).expanduser()
        resolved[key] = str((path if path.is_absolute() else root / path).resolve())
    return resolved

"""Prepare or verify the three Clotho v2.1 splits used by training."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from urllib.request import Request, urlopen
from uuid import uuid4

from filelock import FileLock, Timeout

from data_handling.data_paths import PROJECT_ROOT
from tools.resource_download import download_verified, file_digest


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "clotho"
ZENODO_FILES = "https://zenodo.org/api/records/4783391/files"
SEVEN_ZIP_RELEASE = "https://api.github.com/repos/ip7z/7zip/releases/tags/25.01"
SEVEN_ZIP_ASSET = "7z2501-linux-x64.tar.xz"


@dataclass(frozen=True)
class Split:
    archive_size: int
    archive_md5: str
    captions_sha256: str
    audio_sha256: str


# Zenodo publishes the archive MD5s. The other digests describe the caption CSV
# (with LF line endings) and the WAV payloads in the verified official archive
# (SHA-256 of sorted UTF-8 name, NUL, lowercase SHA-256 hex, LF records).
SPLITS = {
    "development": Split(
        4541582263,
        "c8b05bc7acdb13895bb3c6a29608667e",
        "62193bb02a19c48ada5b43585d0921feca431b9410bcfe5c041a4a61c6d3ebcc",
        "7efd51a6474fa46045f4afebc8dc518c227690da6c8c1ac937980ca20ba7fbff",
    ),
    "validation": Split(
        1260701425,
        "7dba730be08bada48bd15dc4e668df59",
        "ea63870291583e60035d88c73304a1446785409dca91761a1791ec4e66fda5f2",
        "c7c7bee72bc5d8a7168dd39d4ee37d19a682f3eef31ef17940a76c6c9423f26d",
    ),
    "evaluation": Split(
        1249726503,
        "4569624ccadf96223f19cb59fe4f849f",
        "0e116233909a57449572b2d67d4c7a2f7df5b7a88c918f3697e61f684e664e84",
        "c1cd74fa00dc335b4c17319818b7d3960a86c03b8d744813b1c5ab1f4f114ed6",
    ),
}


def checked_captions(path: Path, spec: Split) -> bytes:
    if not path.is_file():
        raise ValueError(f"missing captions: {path}; restore the CSV from Git")
    normalized = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != spec.captions_sha256:
        raise ValueError(f"caption checksum mismatch: {path}; restore the CSV from Git")
    return normalized


def audio_problem(directory: Path, names: list[str], expected: str) -> str | None:
    if not directory.exists():
        return f"missing: {directory}"
    missing = [name for name in names if not (directory / name).is_file()]
    if missing:
        return f"incomplete: {directory} is missing {len(missing)} WAV(s), e.g. {missing[0]!r}"
    fingerprint = hashlib.sha256()
    for name in sorted(names):
        file_hash = file_digest(directory / name)
        fingerprint.update(f"{name}\0{file_hash}\n".encode("utf-8"))
    if fingerprint.hexdigest() != expected:
        return f"corrupted: WAV checksum mismatch in {directory}"
    return None


def linux_seven_zip() -> Path:
    """Acquire only the 7zz executable from the pinned official Linux asset."""
    directory = PROJECT_ROOT / "outputs" / "clotho_tools" / "7zip-25.01"
    directory.mkdir(parents=True, exist_ok=True)
    archive_path = directory / SEVEN_ZIP_ASSET
    manifest_path = directory / "download.json"
    executable = directory / "7zz"
    with FileLock(str(executable) + ".lock", timeout=60):
        try:
            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        checksum = metadata.get("digest")
        size = metadata.get("size")
        if not (
            isinstance(checksum, str)
            and re.fullmatch(r"sha256:[a-f0-9]{64}", checksum)
            and isinstance(size, int)
            and size > 0
        ):
            request = Request(SEVEN_ZIP_RELEASE, headers={"User-Agent": "ASE-SDA-Clotho-Setup"})
            with urlopen(request, timeout=60) as response:
                release = json.load(response)
            asset = next((a for a in release["assets"] if a["name"] == SEVEN_ZIP_ASSET), None)
            if asset is None:
                raise RuntimeError(f"The official 7-Zip release does not list {SEVEN_ZIP_ASSET}")
            checksum, size = asset.get("digest"), asset.get("size")
        if not isinstance(checksum, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", checksum):
            raise RuntimeError(f"The official 7-Zip release lacks a SHA-256 for {SEVEN_ZIP_ASSET}")
        if not isinstance(size, int) or size <= 0:
            raise RuntimeError(f"The 7-Zip release metadata lacks a valid size for {SEVEN_ZIP_ASSET}")
        url = f"https://github.com/ip7z/7zip/releases/download/25.01/{SEVEN_ZIP_ASSET}"
        download_verified(url, archive_path, checksum.removeprefix("sha256:"), size=size)
        manifest_path.write_text(json.dumps({"digest": checksum, "size": size}), encoding="utf-8")
        with tarfile.open(archive_path) as archive:
            member = next((entry for entry in archive if entry.name in {"7zz", "./7zz"}), None)
            if member is None or not member.isfile():
                raise RuntimeError(f"Unexpected 7zz entry in {archive_path}")
            with archive.extractfile(member) as stream:
                payload = stream.read()
        if not executable.is_file() or file_digest(executable) != hashlib.sha256(payload).hexdigest():
            staged = executable.with_suffix(".new")
            staged.write_bytes(payload)
            staged.replace(executable)
        executable.chmod(0o755)
    return executable


def extract_audio(archive: Path, staging: Path) -> None:
    # Windows ships libarchive as tar.exe. Linux's GNU tar does not read .7z;
    # use a system libarchive if available or acquire the standalone extractor.
    tar = None
    if sys.platform == "win32":
        windows = os.environ.get("SystemRoot")
        inbox_tar = Path(windows) / "System32" / "tar.exe" if windows else None
        tar = str(inbox_tar) if inbox_tar and inbox_tar.is_file() else shutil.which("tar.exe")
    elif sys.platform == "linux":
        tar = shutil.which("bsdtar")
    if tar:
        command = [tar, "-xf", str(archive), "-C", str(staging)]
    elif sys.platform == "linux" and platform.machine().lower() in {"x86_64", "amd64"}:
        try:
            executable = linux_seven_zip()
        except (OSError, RuntimeError, ValueError, tarfile.TarError) as error:
            raise RuntimeError(
                f"Could not acquire the Linux 7-Zip extractor: {error}. "
                "Allow access to the ip7z/7zip GitHub release, or make bsdtar available on PATH."
            ) from error
        command = [str(executable), "x", "-y", f"-o{staging}", str(archive)]
    else:
        raise RuntimeError("Clotho extraction requires Windows inbox tar.exe or Linux x86-64.")
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"{command[0]} could not extract {archive}; check free disk space and .7z support."
        ) from error


def prepare_split(root: Path, split: str, spec: Split, *, check: bool) -> bool:
    captions = root / f"clotho_captions_{split}.csv"
    if not check and root != DEFAULT_DATA_DIR and not captions.exists():
        original = checked_captions(DEFAULT_DATA_DIR / captions.name, spec)
        captions.write_bytes(original)
    rows = csv.DictReader(io.StringIO(checked_captions(captions, spec).decode("utf-8"), newline=""))
    names = [row["file_name"] for row in rows]
    print(f"{split} captions: OK ({len(names)} clips, {captions})")

    destination = root / split
    problem = audio_problem(destination, names, spec.audio_sha256)
    if not problem:
        print(f"{split} audio: OK ({len(names)} verified WAVs, {destination})")
        return True

    print(f"{split} audio: {problem}")
    archive = root / f"clotho_audio_{split}.7z"
    if check:
        if archive.is_file():
            size = archive.stat().st_size
            if size < spec.archive_size:
                status = "incomplete"
            elif size == spec.archive_size and file_digest(archive, "md5") == spec.archive_md5:
                status = "OK (verified; needs extraction)"
            else:
                status = "corrupted (checksum or size mismatch)"
        elif archive.with_name(archive.name + ".part").is_file():
            status = "incomplete (.part download exists)"
        else:
            status = "missing"
        print(f"{split} archive: {status} ({archive})")
        return False

    download_verified(
        f"{ZENODO_FILES}/{archive.name}/content",
        archive,
        spec.archive_md5,
        algorithm="md5",
        size=spec.archive_size,
    )
    print(f"{split} archive: OK (verified, {archive}); extracting")
    staging = root / f".clotho-{split}-{uuid4().hex}"
    # Use the data root's permissions so files renamed out of the staging
    # directory keep the ordinary dataset ACL on Windows.
    staging.mkdir()
    try:
        extract_audio(archive, staging)
        extracted = staging / split
        problem = audio_problem(extracted, names, spec.audio_sha256)
        if problem:
            raise RuntimeError(f"Extraction did not reproduce Clotho v2.1: {problem}")
        if not destination.exists():
            extracted.rename(destination)
        else:
            # Publish only missing or damaged WAVs; keep unrelated files intact.
            for name in names:
                candidate = extracted / name
                installed = destination / name
                if not installed.is_file() or file_digest(installed) != file_digest(candidate):
                    candidate.replace(installed)
    finally:
        shutil.rmtree(staging)
    print(f"{split} audio: OK ({len(names)} verified WAVs, {destination})")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify only; never download or extract.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Clotho root directory.")
    parser.add_argument("--split", choices=SPLITS, action="append", help="Repeat to select specific splits.")
    args = parser.parse_args(argv)
    root = args.data_dir.expanduser()
    root = (root if root.is_absolute() else PROJECT_ROOT / root).resolve()
    splits = dict.fromkeys(args.split or SPLITS)
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
    ready = True
    for split in splits:
        try:
            if args.check:
                available = prepare_split(root, split, SPLITS[split], check=True)
            else:
                with FileLock(str(root / f".clotho-{split}.lock"), timeout=60):
                    available = prepare_split(root, split, SPLITS[split], check=False)
        except (OSError, RuntimeError, ValueError, Timeout) as error:
            print(f"{split}: {error}", file=sys.stderr)
            available = False
        if not available:
            ready = False
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())

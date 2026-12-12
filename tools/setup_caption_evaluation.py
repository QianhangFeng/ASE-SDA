"""Install the Java runtime and SPICE resources used by the pinned COCO scorer."""

import argparse
import base64
from importlib import metadata
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from urllib.request import urlopen
from uuid import uuid4
import zipfile

from filelock import FileLock

from tools.resource_download import download_verified, file_digest


TEMURIN_VERSION = "11.0.29"
TEMURIN_BUILD = "7"
JAVA_DIR = f"temurin-{TEMURIN_VERSION}+{TEMURIN_BUILD}"
CORENLP_VERSION = "3.6.0"
CORENLP_BASE = f"https://repo.maven.apache.org/maven2/edu/stanford/nlp/stanford-corenlp/{CORENLP_VERSION}"
CORENLP_JARS = {
    f"stanford-corenlp-{CORENLP_VERSION}.jar": "078d130323856e71e4223ab4962a3f86bc98bd8a",
    f"stanford-corenlp-{CORENLP_VERSION}-models.jar": "e23de94a12edac0dd04dc67db94d18d8982b516f",
}
JAVA_X64_SHA256 = {
    "windows": "b619e5e2434ac1a6cf7a33d6e93827d832a16484e4d0beb9fff60760472ae76a",
    "linux": "97a4c089411868e24bf74a9789a819ae4164818316f8a3146460a102e8db6149",
}
SETUP_COMMAND = "uv run --locked -m tools.setup_caption_evaluation"


def evaluation_home():
    default = Path(__file__).resolve().parents[1] / "outputs" / "evaluation_dependencies"
    return Path(os.environ.get("ASE_SDA_EVALUATION_HOME", default)).expanduser().resolve()


def coco_package():
    spec = importlib.util.find_spec("pycocoevalcap")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("COCO caption scorers are not installed. Run `uv sync --locked` first.")
    return Path(next(iter(spec.submodule_search_locations)))


def bundled_java(home):
    java = "java.exe" if sys.platform == "win32" else "java"
    return home / JAVA_DIR / "bin" / java


def java_probe(java, option):
    try:
        result = subprocess.run(
            [str(java), option], capture_output=True, text=True, errors="replace",
            check=True, timeout=15,
        )
    except PermissionError:
        # Inaccessible does not mean broken; rerunning setup won't fix an ACL.
        raise
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout).strip() or f"exit status {error.returncode}"
        raise RuntimeError(f"Java at {java} failed {option}: {detail}") from error
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Cannot run Java at {java} with {option}: {error}") from error
    return result.stderr + result.stdout


def regular_file(path):
    """Treat a missing path differently from one we cannot inspect."""
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def validate_java(java, *, bundled=False):
    if not regular_file(java):
        raise RuntimeError(f"Missing Java executable: {java}")
    version = java_probe(java, "-version")
    major = re.search(r'version\s+"(?:1\.)?(\d+)', version)
    if major is None or not 8 <= int(major[1]) <= 14:
        raise RuntimeError(
            f"SPICE needs Java 8-14 for Nashorn, but {java} reports {version.splitlines()[:1]}"
        )
    if bundled and not re.search(rf"\bbuild {re.escape(TEMURIN_VERSION)}\+{TEMURIN_BUILD}\b", version):
        raise RuntimeError(f"Unexpected bundled Java build at {java}; expected {TEMURIN_VERSION}+{TEMURIN_BUILD}")
    if int(major[1]) >= 9:
        modules = java_probe(java, "--list-modules")
        if not re.search(r"^jdk\.scripting\.nashorn(?:@|$)", modules, re.M):
            raise RuntimeError(f"Java at {java} does not include the Nashorn module required by SPICE")


def java_access_error(java, error):
    return RuntimeError(
        f"Cannot access or execute Java at {java}: {error}. Restore read and execute access "
        "to the runtime directory for the account running caption evaluation, or explicitly "
        "select a readable Java 11 executable with ASE_SDA_JAVA."
    )


def explicit_java():
    return os.environ.get("ASE_SDA_JAVA") or os.environ.get("SPICE_JAVA")


def find_java(home, *, override, system_java=False):
    use_bundled = not override and not system_java
    if use_bundled:
        java = bundled_java(home)
    else:
        choice = os.path.expanduser(override or "java")
        # An explicit path must be probed directly; which() hides access errors.
        java = choice if os.path.dirname(choice) else shutil.which(choice)
        if not java:
            raise RuntimeError(
                f"Java executable {choice!r} was not found on PATH. Set ASE_SDA_JAVA to the Java 11 executable."
            )
        java = Path(java)
    try:
        validate_java(java, bundled=use_bundled)
        return str(java.resolve())
    except PermissionError as error:
        raise java_access_error(java, error) from error
    except RuntimeError as error:
        action = f"Run {SETUP_COMMAND}" if use_bundled else "Select a compatible Java 11 with ASE_SDA_JAVA"
        raise RuntimeError(f"{error}. {action}.") from error


def java_download():
    systems = {"win32": "windows", "linux": "linux", "darwin": "mac"}
    machines = {"amd64": "x64", "x86_64": "x64", "arm64": "aarch64", "aarch64": "aarch64"}
    system = systems.get(sys.platform)
    machine = machines.get(platform.machine().lower())
    if not system or not machine or (system == "windows" and machine != "x64"):
        raise RuntimeError("No bundled Java for this platform. Install Java 11 and rerun with --system-java.")
    extension = "zip" if system == "windows" else "tar.gz"
    name = f"OpenJDK11U-jre_{machine}_{system}_hotspot_{TEMURIN_VERSION}_{TEMURIN_BUILD}.{extension}"
    base = "https://github.com/adoptium/temurin11-binaries/releases/download"
    url = f"{base}/jdk-{TEMURIN_VERSION}%2B{TEMURIN_BUILD}/{name}"
    return url, JAVA_X64_SHA256.get(system) if machine == "x64" else None


def install_java(home, work):
    target = bundled_java(home)
    try:
        validate_java(target, bundled=True)
    except PermissionError as error:
        raise java_access_error(target, error) from error
    except RuntimeError:
        pass
    else:
        return
    url, checksum = java_download()
    if checksum is None:
        with urlopen(url + ".sha256.txt", timeout=60) as response:
            published = response.read(1024).decode("ascii")
        match = re.match(r"([0-9a-fA-F]{64})\b", published)
        if match is None:
            raise RuntimeError(f"Missing or invalid SHA-256 checksum for {url}")
        checksum = match[1]
    archive = home / "downloads" / url.rsplit("/", 1)[-1]
    print(f"Preparing Temurin {TEMURIN_VERSION}+{TEMURIN_BUILD} JRE; reusing a verified installer if present ...",
          flush=True)
    download_verified(url, archive, checksum)
    unpacked = work / "jre"
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as stream:
            stream.extractall(unpacked)
    else:
        with tarfile.open(archive) as stream:
            stream.extractall(unpacked, filter="data")
    java_name = target.name
    java = next(iter(unpacked.glob(f"*/bin/{java_name}")), None)
    if java is None:
        java = next(iter(unpacked.glob(f"*/Contents/Home/bin/{java_name}")), None)
    if java is None:
        raise RuntimeError(f"No Java executable found in {archive.name}.")
    try:
        validate_java(java, bundled=True)
    except PermissionError as error:
        raise java_access_error(java, error) from error
    install_dir = home / JAVA_DIR
    previous = work / "previous-jre"
    if install_dir.exists():
        install_dir.rename(previous)
    try:
        java.parent.parent.rename(install_dir)
    except OSError:
        if previous.exists():
            previous.rename(install_dir)
        raise


def wheel_caption_assets():
    """Read pinned-wheel checksums from its install manifest, including missing files."""
    try:
        wheel_files = metadata.files("pycocoevalcap") or []
    except metadata.PackageNotFoundError as error:
        raise RuntimeError("COCO caption scorers are not installed. Run uv sync --locked.") from error
    required = {
        "meteor/data/paraphrase-en.gz", "meteor/meteor-1.5.jar",
        "tokenizer/stanford-corenlp-3.4.1.jar", "spice/spice-1.0.jar",
    }
    assets = {}
    for entry in wheel_files:
        if not entry.parts or entry.parts[0] != "pycocoevalcap":
            continue
        relative = entry.relative_to("pycocoevalcap").as_posix()
        if relative in required or (relative.startswith("spice/lib/") and entry.suffix == ".jar"):
            if entry.hash is None or entry.hash.mode != "sha256":
                raise RuntimeError(f"Missing pycocoevalcap wheel checksum for {relative}.")
            checksum = base64.urlsafe_b64decode(entry.hash.value + "=").hex()
            assets[relative] = checksum
    if not required <= assets.keys() or not any(path.startswith("spice/lib/") for path in assets):
        raise RuntimeError("Incomplete pycocoevalcap wheel. Run uv sync --locked --reinstall-package pycocoevalcap.")
    return assets


def asset_problem(path, expected, algorithm="sha256"):
    """Report repairable failures, but never classify denied access as damage."""
    try:
        if regular_file(path):
            if file_digest(path, algorithm) == expected:
                return None
            return f"checksum mismatch: {path}"
    except FileNotFoundError:
        pass
    except OSError as error:
        detail = f"[Errno {error.errno}] {error.strerror}" if error.errno is not None else str(error)
        raise RuntimeError(
            f"inaccessible: {path} ({detail}). Restore file access for the account running caption evaluation."
        ) from error
    return f"missing or not a regular file: {path}"


def spice_repairs(home):
    """Plan repairs before writing or fetching anything; reuse verified assets."""
    coco = coco_package()
    copies = []
    downloads = []
    for relative, checksum in wheel_caption_assets().items():
        source = coco / relative
        problem = asset_problem(source, checksum)
        if problem:
            raise RuntimeError(
                f"Invalid wheel resource ({problem}). "
                "Run uv sync --locked --reinstall-package pycocoevalcap."
            )
        if relative.startswith("spice/"):
            target = home / relative
            if asset_problem(target, checksum):
                copies.append((source, target))
    for jar, checksum in CORENLP_JARS.items():
        target = home / "spice" / "lib" / jar
        if asset_problem(target, checksum, "sha1"):
            downloads.append((target, checksum))
    return copies, downloads


def install_spice(work, copies, downloads):
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = work / source.name
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    for target, checksum in downloads:
        download_verified(f"{CORENLP_BASE}/{target.name}", target, checksum, algorithm="sha1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-java", action="store_true", help="Use installed Java 8-14 instead of downloading Temurin 11.")
    parser.add_argument("--check", action="store_true", help="Verify installed resources without downloading.")
    args = parser.parse_args(argv)
    try:
        home = evaluation_home()
        if not args.check:
            home.mkdir(parents=True, exist_ok=True)
            with FileLock(str(home / ".setup.lock"), timeout=60):
                override = explicit_java()
                use_external_java = args.system_java or override
                if use_external_java:
                    find_java(home, override=override, system_java=args.system_java)
                copies, downloads = spice_repairs(home)
                # Moving a file out of TemporaryDirectory on Windows can keep
                # the private staging ACL. Inherit the destination's ACL instead.
                work = home / f".setup-{uuid4().hex}"
                work.mkdir()
                try:
                    if not use_external_java:
                        install_java(home, work)
                    install_spice(work, copies, downloads)
                finally:
                    shutil.rmtree(work)

        from tools.coco_caption_scorers import verify_evaluation_environment

        verify_evaluation_environment.cache_clear()
        resources = verify_evaluation_environment(system_java=args.system_java)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
        parser.exit(1, f"Caption evaluation setup failed: {error}\n")
    print(f"Caption evaluation dependencies are ready in {home} (Java: {resources.java})")


if __name__ == "__main__":
    main()

"""Install the Java runtime and SPICE resources used by the pinned COCO scorer."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile


TEMURIN_VERSION = "11.0.29"
TEMURIN_BUILD = "7"
JAVA_DIR = f"temurin-{TEMURIN_VERSION}+{TEMURIN_BUILD}"
CORENLP_VERSION = "3.6.0"
CORENLP_BASE = f"https://repo.maven.apache.org/maven2/edu/stanford/nlp/stanford-corenlp/{CORENLP_VERSION}"
CORENLP_JARS = (
    f"stanford-corenlp-{CORENLP_VERSION}.jar",
    f"stanford-corenlp-{CORENLP_VERSION}-models.jar",
)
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
    return f"{base}/jdk-{TEMURIN_VERSION}%2B{TEMURIN_BUILD}/{name}"


def download_verified(url, checksum_suffix, algorithm, destination):
    with urlopen(url + checksum_suffix, timeout=60) as response:
        checksum = response.read().decode("ascii").split()
    hasher = hashlib.new(algorithm)
    if not checksum or len(checksum[0]) != hasher.digest_size * 2:
        raise RuntimeError(f"Missing or invalid {algorithm} checksum for {url}")
    expected = checksum[0].lower()
    with urlopen(url, timeout=60) as response, destination.open("wb") as stream:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(block)
            hasher.update(block)
    if hasher.hexdigest() != expected:
        raise RuntimeError(f"Checksum mismatch while downloading {url}")


def install_java(home, work):
    if bundled_java(home).is_file():
        return
    url = java_download()
    archive = work / url.rsplit("/", 1)[-1]
    print(f"Downloading Temurin {TEMURIN_VERSION}+{TEMURIN_BUILD} JRE ...", flush=True)
    download_verified(url, ".sha256.txt", "sha256", archive)
    unpacked = work / "jre"
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as stream:
            stream.extractall(unpacked)
    else:
        with tarfile.open(archive) as stream:
            stream.extractall(unpacked, filter="data")
    java_name = bundled_java(home).name
    java = next(iter(unpacked.glob(f"*/bin/{java_name}")), None)
    if java is None:
        java = next(iter(unpacked.glob(f"*/Contents/Home/bin/{java_name}")), None)
    if java is None:
        raise RuntimeError(f"Java binary was not found in {archive.name}")
    java.parent.parent.rename(home / JAVA_DIR)


def install_spice(home, work):
    source = coco_package() / "spice"
    target = home / "spice"
    target_lib = target / "lib"
    target_lib.mkdir(parents=True, exist_ok=True)
    # Keep the pinned wheel's companion JARs beside its executable JAR so that
    # the manifest classpath works without altering the installed wheel.
    for jar in (source / "lib").glob("*.jar"):
        temporary = work / jar.name
        shutil.copyfile(jar, temporary)
        temporary.replace(target_lib / jar.name)
    for jar in CORENLP_JARS:
        if not (target_lib / jar).is_file():
            print(f"Downloading {jar} ...", flush=True)
            temporary = work / jar
            download_verified(f"{CORENLP_BASE}/{jar}", ".sha1", "sha1", temporary)
            temporary.replace(target_lib / jar)
    temporary = work / "spice-1.0.jar"
    shutil.copyfile(source / temporary.name, temporary)
    temporary.replace(target / temporary.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-java", action="store_true", help="Use installed Java 8–14 instead of downloading Temurin 11.")
    args = parser.parse_args()
    try:
        coco_package()
        home = evaluation_home()
        home.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=home) as temporary:
            work = Path(temporary)
            if not args.system_java:
                install_java(home, work)
            install_spice(home, work)

        from eval_metrics import verify_evaluation_environment

        verify_evaluation_environment()
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"Caption evaluation setup failed: {error}\n")
    print(f"Caption evaluation dependencies are ready in {home}")


if __name__ == "__main__":
    main()

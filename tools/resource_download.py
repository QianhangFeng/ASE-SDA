"""Resume public resource downloads and publish only checksum-verified files."""

import hashlib
import http.client
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from filelock import FileLock


BLOCK_SIZE = 1024 * 1024


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        # Some archives publish legacy integrity checksums (MD5/SHA-1), not signatures.
        return hashlib.file_digest(
            stream, lambda: hashlib.new(algorithm, usedforsecurity=False)
        ).hexdigest()


def download_verified(
    url: str, destination: Path, expected: str, *, algorithm: str = "sha256",
    size: int | None = None,
) -> Path:
    """Reuse a good file, resume a sibling .part, and retry bad bytes from zero."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")

    def matches(path):
        return (
            path.is_file()
            and (size is None or path.stat().st_size == size)
            and file_digest(path, algorithm) == expected.lower()
        )

    with FileLock(str(destination) + ".lock", timeout=60):
        if matches(destination):
            return destination
        # The old Clotho instructions wrote incomplete transfers to the final path.
        if (
            not partial.exists() and size is not None and destination.is_file()
            and 0 < destination.stat().st_size < size
        ):
            destination.replace(partial)
        if matches(partial):
            partial.replace(destination)
            return destination
        if partial.is_file() and size is not None and partial.stat().st_size >= size:
            partial.unlink()

        for _ in range(2):
            offset = partial.stat().st_size if partial.is_file() else 0
            try:
                _transfer(url, partial, offset)
            except HTTPError as error:
                if error.code == 416 and offset:
                    partial.unlink()
                    continue
                raise RuntimeError(f"Download failed for {url}: {error}") from error
            except (URLError, http.client.HTTPException, OSError) as error:
                raise RuntimeError(
                    f"Download interrupted for {url}: {error}. Rerun to resume {partial}."
                ) from error
            if matches(partial):
                partial.replace(destination)
                return destination
            if size is not None and partial.stat().st_size < size:
                raise RuntimeError(f"Incomplete download at {partial}; rerun to resume it.")
            partial.unlink()
        raise RuntimeError(f"{algorithm} checksum mismatch for {url}; no new file was installed.")


def _transfer(url, partial, offset):
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        resumed = response.status == 206
        length = response.headers.get("Content-Length")
        expected_bytes = int(length) if length is not None else None
        if resumed:
            content_range = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if content_range is None:
                raise OSError("Server returned an invalid byte range")
            start, end, total = map(int, content_range.groups())
            if start != offset or not start <= end < total:
                raise OSError(f"Server returned unexpected byte range {start}-{end}/{total}")
            expected_bytes = end - start + 1

        written = 0
        with partial.open("ab" if resumed else "wb") as stream:
            while block := response.read(BLOCK_SIZE):
                stream.write(block)
                written += len(block)
        if expected_bytes is not None and written != expected_bytes:
            raise OSError(f"Received {written} of {expected_bytes} response bytes")
        if resumed and end + 1 != total:
            raise OSError(f"Received bytes through {end} of {total}; the partial transfer was saved")

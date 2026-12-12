import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.resource_download import download_verified


class DownloadResponse(io.BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


class ResourceDownloadTests(unittest.TestCase):
    url = "https://example.test/resource"
    body = b"official resource"
    checksum = hashlib.sha256(body).hexdigest()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name) / "resource"
        self.partial = self.target.with_suffix(".part")

    def download(self):
        return download_verified(self.url, self.target, self.checksum, size=len(self.body))

    def test_interrupted_download_resumes_and_verified_copy_is_reused(self):
        length = len(self.body)
        with patch("tools.resource_download.urlopen", side_effect=[
            DownloadResponse(self.body[:4], **{"Content-Length": str(length)}),
            DownloadResponse(self.body[4:], 206, **{"Content-Range": f"bytes 4-{length - 1}/{length}"}),
        ]) as open_url:
            with self.assertRaisesRegex(RuntimeError, "Rerun to resume"):
                self.download()
            self.assertFalse(self.target.exists())
            self.assertEqual(self.partial.read_bytes(), self.body[:4])
            self.assertEqual(self.download().read_bytes(), self.body)
            self.assertEqual(self.download(), self.target)
        self.assertEqual(open_url.call_count, 2)
        self.assertEqual(open_url.call_args.args[0].get_header("Range"), "bytes=4-")
        self.assertFalse(self.partial.exists())

    def test_corrupt_partial_is_retried_from_zero(self):
        self.partial.write_bytes(b"junk")
        length = len(self.body)
        with patch("tools.resource_download.urlopen", side_effect=[
            DownloadResponse(self.body[4:], 206, **{"Content-Range": f"bytes 4-{length - 1}/{length}"}),
            DownloadResponse(self.body),
        ]) as open_url:
            self.assertEqual(self.download().read_bytes(), self.body)
        self.assertIsNone(open_url.call_args.args[0].get_header("Range"))
        self.assertFalse(self.partial.exists())

    def test_ignored_range_restarts_instead_of_appending(self):
        self.partial.write_bytes(self.body[:4])
        with patch("tools.resource_download.urlopen", return_value=DownloadResponse(self.body)):
            self.assertEqual(self.download().read_bytes(), self.body)


if __name__ == "__main__":
    unittest.main()

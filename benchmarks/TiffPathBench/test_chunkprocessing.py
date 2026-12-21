# SPDX-License-Identifier: MPL-2.0
"""Requires the real ChunkProcessing TIFF library, not the old probe."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import tifffile

from compare import DLL, probe


class ChunkTiff(unittest.TestCase):
    def test_reads_and_pipeline(self):
        for dtype, compression, order in [("UInt16", None, "<"), ("UInt8", "deflate", ">"),
                                          ("Float32", None, ">")]:
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                src = root / "slices"
                src.mkdir()
                pixels = np.arange(7 * 19 * 37).reshape(7, 19, 37).astype(dtype.lower())
                if dtype == "Float32":
                    pixels.view("u4")[:, 0, :3] = [0x80000000, 0x7FC01234, 0xFF800000]
                opts = dict(photometric="minisblack", metadata=None, rowsperstrip=5,
                            byteorder=order, compression=compression)
                for i, page in enumerate(pixels):
                    tifffile.imwrite(src / f"{i}.tiff", page, **opts)
                volume = root / "volume.btf"
                tifffile.imwrite(volume, pixels, bigtiff=True, **opts)
                for mode in ["volume", "thick", "copy", "thick-copy", "threshold", "random"]:
                    path = volume if mode == "volume" else src
                    row = probe(path, dtype, mode, "chunkprocessing", 1, 3)
                    if mode == "random":
                        expected = probe(src, dtype, mode, "bitmiracle", 1, 3)["digest"]
                    else:
                        data = pixels >= 128 if mode == "threshold" else pixels
                        expected = hashlib.sha256(data.tobytes()).hexdigest()
                    self.assertEqual(row["digest"], expected)
                    if mode == "thick":
                        self.assertEqual(row["rentals"], 3)

    def test_exclusive_and_codec(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = root / "slices"
            src.mkdir()
            page = np.arange(37 * 19, dtype="u2").reshape(19, 37)
            tifffile.imwrite(src / "0.tiff", page, metadata=None)
            for codec, tag in [("none", 1), ("lzw", 5), ("deflate", 8)]:
                dst = root / codec
                cmd = ["dotnet", str(DLL), "copy", "--input", str(src), "--output", str(dst),
                       "--pixel-type", "UInt16", "--write-compression", codec,
                       "--write-byte-order", "opposite"]
                env = dict(os.environ, STACKPROCESSING_TIFF="chunkprocessing")
                subprocess.run(cmd, check=True, env=env)
                target = dst / "image_000.tiff"
                with tifffile.TiffFile(target) as f:
                    self.assertEqual(f.byteorder, ">" if np.little_endian else "<")
                    self.assertEqual(f.pages[0].compression, tag)
                    np.testing.assert_array_equal(f.asarray(), page)
                target.write_bytes(b"existing")
                result = subprocess.run(cmd, env=env, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(target.read_bytes(), b"existing")

    def test_multipage_output(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src, dst = root / "slices", root / "groups"
            src.mkdir()
            data = np.arange(7 * 19 * 37, dtype="u2").reshape(7, 19, 37)
            for i, page in enumerate(data):
                tifffile.imwrite(src / f"{i}.tiff", page, metadata=None)
            subprocess.run(["dotnet", str(DLL), "copy", "--input", str(src), "--output",
                            str(dst), "--pixel-type", "UInt16", "--file-depth", "3"],
                           check=True, env=dict(os.environ, STACKPROCESSING_TIFF="chunkprocessing"))
            paths = sorted(dst.glob("*.tiff"))
            self.assertEqual(len(paths), 3)
            for i, path in enumerate(paths):
                with tifffile.TiffFile(path) as f:
                    pages = np.stack([p.asarray() for p in f.pages])
                    np.testing.assert_array_equal(pages, data[i*3:i*3+3])
            result = probe(dst, "UInt16", "thick", "chunkprocessing", 1, 4)
            self.assertEqual(result["digest"], hashlib.sha256(data.tobytes()).hexdigest())

    def test_rejects_bad_page(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            a = np.zeros((32, 48), "u2")
            tifffile.imwrite(root / "0.tiff", a)
            for page, opts in [(a.T, {}), (a, {"tile": (16, 16)})]:
                tifffile.imwrite(root / "1.tiff", page, **opts)
                with self.assertRaises(subprocess.CalledProcessError):
                    probe(root, "UInt16", "thick", "chunkprocessing", 1, 3)


if __name__ == "__main__":
    unittest.main()

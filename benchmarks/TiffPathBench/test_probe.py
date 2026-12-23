# SPDX-License-Identifier: MPL-2.0
"""Integration checks against small independent tifffile fixtures."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from compare import compare, probe


class Probe(unittest.TestCase):
    def test_into_fallback_and_float_bits(self):
        # Production rejects tiles. Check both fork paths against the original bits.
        data = np.arange(5 * 35 * 67, dtype=np.float32).reshape(5, 35, 67)
        data.view(np.uint32)[:, 0, :3] = [0x80000000, 0x7FC01234, 0xFF800000]
        with tempfile.TemporaryDirectory() as path:
            for tiled in (False, True):
                directory = Path(path) / ("tiles" if tiled else "strips")
                directory.mkdir()
                layout = {"tile": (16, 16)} if tiled else {"rowsperstrip": 16}
                for i, pixels in enumerate(data):
                    tifffile.imwrite(directory / f"{i}.tiff", pixels, metadata=None, **layout)
                row = probe(directory, "Float32", "thick", "into", 1, 3)
                self.assertEqual(row["digest"], hashlib.sha256(data.tobytes()).hexdigest())
                self.assertEqual(row["rentals"], 2)
                self.assertEqual(row["into_pages"], 5)
                self.assertEqual(row["tile_fallback_bytes"], data.nbytes if tiled else 0)

    def test_strips_and_volume(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for dtype, compression, order in [
                ("UInt8", None, "<"), ("UInt16", "deflate", ">"), ("Float32", None, ">")
            ]:
                data = np.arange(11*71*103).reshape(11, 71, 103).astype(dtype.lower())
                if dtype == "Float32":
                    data = data / 17 - 21
                directory = root / dtype
                directory.mkdir()
                opts = dict(photometric="minisblack", rowsperstrip=16, byteorder=order,
                            compression=compression, metadata=None)
                for i, pixels in enumerate(data):
                    tifffile.imwrite(directory / f"{i:02}.tiff", pixels, **opts)
                volume = root / f"{dtype}.tiff"
                tifffile.imwrite(volume, data, **opts)
                for source, mode in [(directory, "read"), (directory, "thick"),
                                     (directory, "random"), (volume, "volume")]:
                    with self.subTest(dtype=dtype, mode=mode):
                        rows = compare(source, dtype, mode, 1, 4)
                        self.assertEqual({row["reader"] for row in rows},
                                         {"bitmiracle", "mapped", "file", "file-uncached", "into"})
                        for row in rows:
                            self.assertEqual(row["bytes"], data.nbytes)
                            self.assertEqual(row["rentals"], 3 if mode == "thick" else 11)
                            stock = row["reader"] in ("file", "file-uncached")
                            self.assertEqual(row["copied"], data.nbytes if stock else 0)
                            self.assertEqual(row["into_pages"], 11 if row["reader"] == "into" else 0)
                            self.assertEqual(row["tile_fallback_bytes"], 0)
                            if mode != "random":
                                self.assertEqual(row["digest"], hashlib.sha256(data.tobytes()).hexdigest())

                if dtype == "UInt16":
                    big = root / "multipage.btf"
                    tifffile.imwrite(big, data, bigtiff=True, photometric="minisblack",
                                     rowsperstrip=16, metadata=None)
                    for row in compare(big, dtype, "volume", 1):
                        self.assertEqual(row["digest"], hashlib.sha256(data.tobytes()).hexdigest())
                    for mode in ("copy", "thick-copy", "threshold", "gaussian"):
                        with self.subTest(dtype=dtype, mode=mode):
                            for row in compare(directory, dtype, mode, 1, 4):
                                self.assertEqual(row["bytes"], data.nbytes)
                                if mode != "gaussian":
                                    expected = data >= 128 if mode == "threshold" else data
                                    self.assertEqual(row["digest"], hashlib.sha256(expected.tobytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MPL-2.0
"""Integration checks against small independent tifffile fixtures."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from compare import compare


class Probe(unittest.TestCase):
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
                        self.assertEqual(len(rows), 3)
                        for row in rows:
                            self.assertEqual(row["bytes"], data.nbytes)
                            self.assertEqual(row["rentals"], 3 if mode == "thick" else 11)
                            self.assertEqual(row["copied"], data.nbytes if row["reader"] == "file" else 0)
                            if mode != "random":
                                self.assertEqual(row["digest"], hashlib.sha256(data.tobytes()).hexdigest())

                if dtype == "UInt16":
                    for mode in ("copy", "thick-copy", "threshold", "gaussian"):
                        with self.subTest(dtype=dtype, mode=mode):
                            for row in compare(directory, dtype, mode, 1, 4):
                                self.assertEqual(row["bytes"], data.nbytes)
                                if mode != "gaussian":
                                    expected = data >= 128 if mode == "threshold" else data
                                    self.assertEqual(row["digest"], hashlib.sha256(expected.tobytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()

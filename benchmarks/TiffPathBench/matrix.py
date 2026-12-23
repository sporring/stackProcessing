# SPDX-License-Identifier: MPL-2.0
"""Run the streaming TIFF benchmark serially, emitting verified JSON lines."""
import argparse
import json
from pathlib import Path
import tempfile

import tifffile

from compare import ROOT, READERS, compare


def layouts(stack, temp):
    # Re-encode the same samples one plane at a time, outside the measurements.
    slices = sorted(stack.glob("*.tiff"))
    if len(slices) != 64:
        raise ValueError(f"Expected 64 TIFF slices in {stack}")
    strips = temp / "UInt16_deflate_512x512x64"
    strips.mkdir()
    opts = dict(photometric="minisblack", metadata=None, rowsperstrip=64)
    for path in slices:
        tifffile.imwrite(strips / path.name, tifffile.imread(path), compression="deflate", **opts)
    yield strips, "UInt16", "read", 5
    for depth in (64, 256):
        volume = temp / f"UInt16_512x512x{depth}.tiff"
        with tifffile.TiffWriter(volume) as writer:
            for i in range(depth):
                writer.write(tifffile.imread(slices[i % len(slices)]), **opts)
        yield volume, "UInt16", "volume", 5


def cases(root, temp, suite):
    stack = root / "UInt16_512x512x64"
    if suite in ("all", "pipeline"):
        for mode in ("read", "thick", "random", "copy", "thick-copy", "threshold", "gaussian"):
            yield stack, "UInt16", mode, 5
    if suite in ("all", "scale"):
        for n in (256, 512, 1024):
            for dtype in ("UInt8", "UInt16", "Float32"):
                yield root / f"{dtype}_{n}x{n}x{n}", dtype, "read", 3 if n == 1024 else 5
    if suite in ("all", "layouts"):
        yield from layouts(stack, temp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "tmp/benchmarks/input")
    parser.add_argument("--suite", choices=["all", "scale", "pipeline", "layouts"], default="all")
    parser.add_argument("--binding", action="store_true")
    args = parser.parse_args()
    readers = ("bitmiracle", "chunkprocessing") if args.binding else READERS
    with tempfile.TemporaryDirectory() as work:
        for case in cases(args.input_root, Path(work), args.suite):
            source, dtype, mode, repeat = case
            modes = (mode, "deflate-copy") if args.binding and mode == "copy" else (mode,)
            for operation in modes:
                for record in compare(source, dtype, operation, repeat, readers=readers):
                    print(json.dumps(record), flush=True)

#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Check the actual benchmark writers, independent of component numbering."""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from run_manifest import ROOT, backend_command, input_dir, output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--itk-exe", default=str(ROOT / "benchmarks/cpp-itk/build/benchmark_itk"))
    parser.add_argument("--matlab-exe", default="matlab")
    parser.add_argument("--stackprocessing-dll", default=str(
        ROOT / "benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0/StackProcessing.Benchmarks.dll"))
    args = parser.parse_args()
    case = dict(operation="connectedComponents", pixelType="UInt8", shape="40x36x5",
                parameterName="window", parameterValue="2")
    # 360 columns spanning two slabs and a partial tail. Join two only at the end.
    stack = np.full((5, 36, 40), 127, dtype=np.uint8)
    stack[:, ::2, ::2] = 128
    stack[-1, 0, 1] = 255
    with tempfile.TemporaryDirectory() as work:
        args.input_root = args.output_root = work
        src = input_dir(args, case)
        src.mkdir()
        for z, plane in enumerate(stack):
            tifffile.imwrite(src / f"image_{z:03d}.tiff", plane)
        for backend in ("cpp-itk", "python-skimage-scipy", "stackprocessing", "matlab"):
            args.backend = backend
            command = backend_command(args, case, 1)
            if backend == "python-skimage-scipy":
                command[0] = sys.executable
            env = dict(os.environ, STACKPROCESSING_TIFF="chunkprocessing")
            subprocess.run(command, env=env, check=True, timeout=120)
            paths = sorted(output_dir(args, case, 1).glob("*.tif*"))
            assert len(paths) == len(stack), backend
            planes = [tifffile.imread(path) for path in paths]
            assert all(p.dtype == np.uint32 for p in planes), backend
            labels = np.stack(planes)
            np.testing.assert_array_equal(labels != 0, stack >= 128)
            columns = labels[:, ::2, ::2]
            assert np.all(columns == columns[0]), backend
            assert columns[0, 0, 0] == columns[0, 0, 1] == labels[-1, 0, 1], backend
            assert len(np.unique(columns)) == 359, backend
            print(f"{backend}: 359 distinct UInt32 components", flush=True)


if __name__ == "__main__":
    main()

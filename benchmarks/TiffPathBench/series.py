#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Paired TIFF benchmark. Run from the repository root with the benchmark venv."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile


def verify(src, out, operation, depth):
    inputs = sorted(src.glob("*.tiff"))
    if len(inputs) != depth or len(list(out.glob("*.tiff"))) != depth:
        raise ValueError(f"Incorrect series depth for {src}")
    for z, path in enumerate(inputs):
        data = tifffile.imread(path)
        expected = data if operation == "copy" else (data >= 128).astype(np.uint8)
        actual = tifffile.imread(out / f"image_{z:03d}.tiff")
        if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
            raise ValueError(f"Output mismatch for {path}")


def check_publication(dll, env):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        src, dst = root / "input", root / "output"
        src.mkdir()
        dst.mkdir()
        tifffile.imwrite(src / "0.tiff", np.zeros((17, 19), dtype=np.uint8))
        cmd = ["dotnet", dll, "run-tiff-series", "--operation", "copy", "--pixel-type",
               "UInt8", "--input", str(src), "--output", str(dst)]
        if subprocess.run(cmd, env=env, capture_output=True).returncode == 0:
            raise RuntimeError("Published over an existing directory")
        dst.rmdir()  # Must still exist and be empty.
        (src / "1.tiff").write_bytes(b"corrupt")
        if subprocess.run(cmd, env=env, capture_output=True).returncode == 0:
            raise RuntimeError("Published a truncated series")
        if list(root.iterdir()) != [src]:
            raise RuntimeError("Failed publication left partial output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll")
    parser.add_argument("results", type=Path)
    parser.add_argument("--input-root", type=Path, default=Path("tmp/benchmarks/input"))
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    with open("benchmarks/config/cases.csv", newline="") as stream:
        cases = [r for r in csv.DictReader(stream) if r["operation"] in ("copy", "threshold")]
    env = dict(os.environ, STACKPROCESSING_TIFF="chunkprocessing")
    check_publication(args.dll, env)
    # Balance which writer gets the first read of each input.
    for repeat in range(1, 5):
        for i, case in enumerate(cases):
            op, pixel, shape = (case[k] for k in ("operation", "pixelType", "shape"))
            src = args.input_root / f"{pixel}_{shape}"
            policies = ["file", "series"]
            if (i + repeat) % 2 == 0:
                policies.reverse()
            for policy in policies:
                result = args.results / f"{policy}-{op}-{pixel}-{shape}-{repeat}.csv"
                if result.exists():
                    continue
                with tempfile.TemporaryDirectory(dir=args.results) as work:
                    out = Path(work) / "out"
                    raw = Path(work) / "raw.csv"
                    cmd = ["dotnet", args.dll]
                    if policy == "series":
                        cmd += ["run-tiff-series", "--operation", op]
                    elif op == "copy":
                        cmd += ["run-stack-read-write"]
                    else:
                        cmd += ["run", "--operation", op]
                    cmd += ["--pixel-type", pixel, "--input", str(src), "--output", str(out)]
                    if op == "threshold":
                        cmd += ["--threshold", "128"]
                    subprocess.run([sys.executable, "benchmarks/tools/measure.py", "--output", str(raw),
                                    "--backend", "stackprocessing", "--operation", op,
                                    "--pixel-type", pixel, "--shape", shape,
                                    "--parameter", "none" if op == "copy" else "threshold=128",
                                    "--repeat-index", str(repeat), "--", *cmd], check=True, env=env)
                    verify(src, out, op, int(shape.split("x")[-1]))
                    raw.rename(result)
                    print(result.name, "verified", flush=True)


if __name__ == "__main__":
    main()

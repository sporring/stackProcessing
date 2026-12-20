# SPDX-License-Identifier: MPL-2.0
"""Paired DSL benchmark. Uses the repository benchmark environment (NumPy)."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np


def migration_cases():
    shape = (33, 64, 131)
    for scope in ("memory", "tiff", "zarr"):
        for workers in (1, 3):
            for op, k in (("convolve", 5), ("gaussian16", 7), ("median16", 3)):
                yield scope, op, shape, k, workers


def cases(uint16=False):
    if uint16:
        shape = (33, 64, 131)
        for k in (3, 5, 7, 11):
            yield "memory", "convolve16", shape, k, 1
        for k in (3, 7, 13):
            yield "memory", "gaussian16", shape, k, 1
        for scope in ("memory", "tiff", "zarr"):
            yield scope, "convolve16", shape, 5, 3
            yield scope, "gaussian16", shape, 3, 3
            yield scope, "gaussian16", shape, 7, 3
        return
    for shape in [(17, 32, 48), (64, 96, 128), (48, 256, 320)]:
        yield "memory", "threshold", shape, 0, 1
        yield "memory", "convolve", shape, 3, 1
    shape = (64, 96, 128)
    for k in (5, 7, 11):
        yield "memory", "convolve", shape, k, 1
    for workers in (2, 3, 4, 6, 8):
        yield "memory", "convolve", shape, 5, workers
    for workers in (1, 3):
        yield "memory", "gaussian", shape, 7, workers
    for scope in ("tiff", "zarr"):
        yield scope, "convolve", shape, 5, 3
        yield scope, "threshold", shape, 0, 1


def fixture(op, shape, k):
    rng = np.random.default_rng(20261219)
    if op == "threshold":
        src = rng.integers(65536, size=shape, dtype=np.uint16)
        return src, np.empty(0, np.float32), (src >= 32768).astype(np.uint8)
    if op.endswith("16"):
        src = rng.integers(65536, size=shape, dtype=np.uint16)
    else:
        src = rng.uniform(-1, 1, shape).astype(np.float32)
    if op.startswith("median"):
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(np.pad(src, k//2), (k,)*3)
        return src, np.empty(0, np.float32), np.median(windows, axis=(-3, -2, -1))
    if op.startswith("convolve"):
        weights = np.random.default_rng(20261219+k).uniform(-1, 1, (k, k, k))
        weights = (weights / np.abs(weights).sum()).astype(np.float32)
    else:
        taps = np.exp(-0.5 * (np.arange(k) - k//2)**2)
        taps /= taps.sum()
        weights = np.einsum("i,j,k->ijk", taps, taps, taps)
    return src, weights, None



def run(dll, mode, scope, op, src, weights, workers, k):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        src.tofile(path / "src")
        weights.tofile(path / "weights")
        d, h, w = src.shape
        command = ["dotnet", dll, path, scope, op, *map(str, (w, h, d, k, workers))]
        env = dict(os.environ, STACKPROCESSING_BACKEND=mode, DOTNET_TieredCompilation="0")
        # PeakWorkingSet64 returns zero on macOS. Obtain per-child peak RSS
        # from wait4, not the high-water mark across previous children.
        with (path / "log").open("w+") as log, subprocess.Popen(command, env=env, stdout=log) as proc:
            if hasattr(os, "wait4"):
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
            else:
                proc.wait(timeout=180)
            log.seek(0)
            if proc.returncode:
                raise RuntimeError(f"{mode} {scope} {op} exited {proc.returncode}: {log.read()}")
            report = json.loads(log.read().splitlines()[-1])
            if hasattr(os, "wait4"):
                report["rss"] = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        dtype = np.uint8 if op == "threshold" else src.dtype
        output = np.fromfile(path / "result", dtype=dtype).reshape(src.shape)
        return output, report


def check(output, expected):
    err = np.abs(output.astype(float) - expected)
    tol = 0 if output.dtype.kind == "u" else 1e-6 * (1 + np.abs(expected))
    if not np.all(err <= tol):
        raise ValueError(f"Failed full-volume validation, max error {err.max()}")
    return err.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--scope", choices=["memory", "tiff", "zarr"])
    parser.add_argument("--uint16", action="store_true", help="UInt16 convolution and Gaussian vs C++")
    parser.add_argument("--migration", action="store_true", help="Matched resident, TIFF and Zarr filter cases")
    parser.add_argument("--reverse", action="store_true", help="Reverse each backend pair")
    args = parser.parse_args()
    with args.csv.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scope", "op", "zyx", "k", "workers", "mode", "median_ms",
                         "Mvox_s", "rss_bytes", "peak_live_bytes", "managed_bytes",
                         "rents", "returns", "rust_calls", "max_error", "pair_error",
                         "output_sha256", "first_ms", "warm1_ms", "warm2_ms",
                         *[f"run{i}_ms" for i in range(1, 8)], "peak_chunks", "plane_capacity",
                         "legacy_outside_tolerance"])
        selected = migration_cases() if args.migration else cases(args.uint16)
        for i, (scope, op, shape, k, workers) in enumerate(selected):
            if args.scope and scope != args.scope:
                continue
            src, weights, ref = fixture(op, shape, k)
            candidate = "require"
            modes = ("stack", candidate) if i % 2 == 0 else (candidate, "stack")
            if args.reverse:
                modes = modes[::-1]
            pair = {m: run(args.dll, m, scope, op, src, weights, workers, k) for m in modes}
            if ref is None:
                ref, _ = run(args.dll, "stack", "oracle", op, src, weights, workers, k)
            if pair[candidate][0].tobytes() != ref.astype(src.dtype if op != "threshold" else np.uint8).tobytes():
                raise ValueError(f"{op}: strict output differs from full-volume oracle")
            if op in ("threshold", "median16"):
                check(pair["stack"][0], ref)
            errors = {m: np.abs(pair[m][0].astype(float) - ref).max() for m in modes}
            delta = errors["stack"]
            tol = 0 if src.dtype.kind == "u" else 1e-6 * (1 + np.abs(ref))
            legacy = np.count_nonzero(np.abs(pair["stack"][0].astype(float) - ref) > tol)

            for m, (out, r) in pair.items():
                ms = statistics.median(r["samples"][3:])
                writer.writerow([scope, op, "x".join(map(str, shape)), k, workers, m,
                                 ms, src.size/ms/1000, r["rss"], r["peak"],
                                 statistics.median(r["allocations"][3:]), r["rentals"],
                                 r["returns"], r["calls"], errors[m], delta,
                                 hashlib.sha256(out).hexdigest(), *r["samples"], r["peakChunks"],
                                 r["planeCapacity"], legacy])
                print(scope, op, shape, k, workers, m, round(ms, 3), flush=True)
            stream.flush()


if __name__ == "__main__":
    main()

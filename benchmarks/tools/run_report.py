#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Run one report participant. Checkpoint each verified launch; never edit the baseline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

import run_manifest as tiff
import run_zarr_chunk_comparison as zarr_grid

BASE = Path("benchmarks/results")
FILES = {"tiff": "raw.csv", "zarr": "raw.zarr-chunk-fast.csv",
         "histogram": "raw.chunk-histogram-parallel.csv",
         "dilate": "raw.chunk-dilate-parallel.csv", "convolve": "raw.chunk-convolve-parallel.csv",
         "full": "raw.median-uint16-full.csv"}
TOOLS = {"rust": "stackprocessing", "itk": "cpp-itk", "matlab": "matlab",
         "python": "python-skimage-scipy", "dask": "python-dask-skimage-zarr"}
FIELDS = ("backend", "operation", "pixelType", "shape", "parameter")
SIDES = (256, 512, 1024)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[k] for k in FIELDS)


def cube(n):
    return f"{n}x{n}x{n}"


def grid(args):
    """Yield suite, result identity, command arguments and repeat count."""
    if args.tool not in ("rust", "dask"):
        for row in read(Path("benchmarks/config/cases.csv")):
            yield "tiff", (args.backend, row["operation"], row["pixelType"], row["shape"],
                           tiff.case_parameter(row)), row, 3
        return
    if args.tool == "rust":
        for row in read(Path("benchmarks/config/cases.csv")):
            op, pixel, shape = (row[k] for k in FIELDS[1:4])
            extra = tiff.parameter_args(row, args.backend)
            reps = 4 if op in ("copy", "threshold") else 3
            if op == "dilate":
                extra += ["--mask-layout", args.mask_layout]
                reps = 6
            yield "tiff", (args.backend, op, pixel, shape, tiff.case_parameter(row)), extra, reps
        for n in SIDES:
            for w in range(1, 5):
                for v in ("dense", "sparse"):
                    yield "histogram", (f"stackprocessing-chunk-reducer-window{w}", f"histogram-{v}",
                                        "UInt8", cube(n), f"{v}-window{w}"), ["--variant", v, "--window-size", str(w)], 6
                yield "dilate", (f"stackprocessing-chunk-dilate-w{w}", "dilate-zonohedral", "UInt8",
                                 cube(n), f"radius3-workers{w}"), ["--radius", "3", "--workers", str(w),
                                                                 "--mask-layout", args.mask_layout], 6
                yield "convolve", (f"stackprocessing-chunk-convolve-w{w}", "convolve", "Float32", cube(n),
                                   f"kernelSize7-workers{w}"), ["--kernel-size", "7", "--workers", str(w)], 3
        for r in range(1, 4):
            yield "full", (args.backend, "median", "UInt16", "1024x1024x256", f"radius={r}"), ["--radius", str(r)], 3
    for c in (64, 128, 256):
        for op in ("copy", "threshold", "tiffToZarr", "zarrToTiff", "convolve"):
            for k in ((3, 5, 7) if op == "convolve" else (None,)):
                backend = "stackprocessing-zarr" if args.tool == "rust" else args.backend
                param = f"chunkSize={c}" + (f";kernelSize={k}" if k else "")
                yield "zarr", (backend, op, "UInt8", cube(1024), param), (c, k), 3


def command(args, suite, case, extra, rep, work):
    backend, op, pixel, shape, param = case
    out = work / "out"
    if suite == "zarr":
        c, k = extra
        src = (zarr_grid.tiff_input_dir(args.zarr_tiff_root, pixel, shape) if op == "tiffToZarr"
               else zarr_grid.zarr_input_dir(args.zarr_root, pixel, shape, c))
        cmd = zarr_grid.measured(args, backend, op, c, rep, src, out, k)
        cmd = cmd[cmd.index("--")+1:]
        if args.tool == "rust" and op == "zarrToTiff":
            cmd[2] = "run-tiff-series"
    elif args.tool != "rust":
        args.output_root = work
        cmd = tiff.backend_command(args, extra, rep)
        out = tiff.output_dir(args, extra, rep)
        if args.tool == "python":
            cmd[0] = sys.executable
    else:
        src = args.full_input if suite == "full" else args.input_root / f"{pixel}_{shape}"
        cmd = ["dotnet", args.stackprocessing_dll]
        if suite == "histogram":
            cmd += ["run-chunk-histogram"]
            out = None
        else:
            cmd += ["run-tiff-series", "--operation", op, "--output", str(out)]
        cmd += ["--pixel-type", pixel, "--input", str(src), *extra]
    return [sys.executable, "benchmarks/tools/measure.py", "--output", str(work/"row.csv"),
            "--backend", backend, "--operation", op, "--pixel-type", pixel, "--shape", shape,
            "--parameter", param, "--repeat-index", str(rep), "--", *cmd], out


def digest(out, case):
    import numpy as np
    import tifffile
    _, op, pixel, shape, _ = case
    w, h, d = map(int, shape.split("x"))
    result = hashlib.sha256()
    if (out/"zarr.json").exists() or (out/".zgroup").exists():
        import zarr
        a = zarr.open_group(str(out), mode="r")["0"]
        if a.shape[-3:] != (d,h,w) or a.dtype != np.uint8:
            raise ValueError(f"Bad Zarr shape/type {a.shape} {a.dtype}")
        for z in range(0, d, a.chunks[-3]):
            result.update(np.ascontiguousarray(a[..., z:z+a.chunks[-3], :, :]))
    else:
        paths = sorted(out.glob("*.tif*"), key=lambda p: int(p.stem.split("_")[-1]))
        if len(paths) != d:
            raise ValueError(f"Expected {d} output slices in {out}, got {len(paths)}")
        dtype = "uint32" if op == "connectedComponents" else (
            "uint8" if op in ("threshold","dilate","dilate-zonohedral") else pixel.lower())
        for path in paths:
            a = tifffile.imread(path)
            if a.shape != (h,w) or a.dtype != dtype:
                raise ValueError(f"Bad output {path}: {a.shape} {a.dtype}, expected {(h,w)} {dtype}")
            result.update(a)
    return result.hexdigest()


def launches(args):
    for suite, case, extra, count in grid(args):
        if args.suite and suite not in args.suite:
            continue
        if args.operation and case[1] not in args.operation:
            continue
        if args.side and int(case[3].split("x")[0]) not in args.side:
            continue
        for i in range(1, (args.repeat or count)+1):
            # Balance the cold position within each pair. The control is not a report row.
            if suite == "tiff" and case[1] == "dilate" and args.tool == "rust" and args.mask_layout == "packed":
                pair = [(suite, extra), ("byte-control", extra[:-1]+["byte"])]
                for group, params in pair[::1 if i % 2 else -1]:
                    yield group, case, params, i
            else:
                yield suite, case, extra, i


def prepare(args, jobs):
    """Generate absent datasets only, outside measurement. Never replace user inputs."""
    suites = {j[0] for j in jobs}
    if "zarr" in suites:
        args.input_zarr_root, args.input_tiff_root = args.zarr_root, args.zarr_tiff_root
        args.force_inputs = False
        zarr_grid.ensure_zarr_inputs(args, [64, 128, 256], False)
        zarr_grid.ensure_tiff_input(args, False)
    if "full" in suites and not args.full_input.exists():
        import numpy as np
        import tifffile
        args.full_input.mkdir(parents=True)
        rng = np.random.default_rng(20261222)
        for z in range(256):
            tifffile.imwrite(args.full_input / f"slice_{z:05d}.tiff",
                             rng.integers(0, 65536, (1024, 1024), dtype=np.uint16), compression=None)
    inputs = {(case[2], case[3]) for suite, case, _, _ in jobs if suite not in ("zarr", "full")}
    for pixel, shape in sorted(inputs):
        path = args.input_root / f"{pixel}_{shape}"
        if not path.exists():
            subprocess.run(["dotnet", args.stackprocessing_dll, "generate", "--output", str(path),
                            "--pixel-type", pixel, "--shape", shape, "--pattern", "ramp"], check=True)


def run(args):
    jobs = list(launches(args))
    if not jobs:
        raise SystemExit("No matching cases")
    if args.dry_run:
        for suite, case, extra, rep in jobs:
            print(shlex.join(command(args, suite, case, extra, rep, args.out/"preview")[0]))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(args, jobs)
    if args.tool == "rust":
        os.environ["STACKPROCESSING_TIFF"] = "chunkprocessing"
        host = Path(args.stackprocessing_dll)
        binaries = [host, *[host.parent / n for n in ("StackProcessing.Core.dll","Chunk.Core.dll",
                    "StackProcessing.dll","ChunkProcessing.dll")], *sorted(host.parent.rglob("*chunkprocessing_*"))]
        hashes = {p.relative_to(host.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in binaries if p.is_file()}
        stamp = args.out / "binaries.json"
        if stamp.exists() and hashes != json.loads(stamp.read_text()):
            raise SystemExit("Different binaries. Use a fresh --out directory.")
        stamp.write_text(json.dumps(hashes, indent=2)+"\n")
        layout = args.out / "mask-layout.txt"
        previous = layout.read_text().strip() if layout.exists() else "packed"
        if args.mask_layout != previous and any(args.out.glob("*.csv")):
            raise SystemExit("Different mask layout. Use a fresh --out directory.")
        layout.write_text(args.mask_layout + "\n")
    seen = {}
    for idx, (suite, case, extra, rep) in enumerate(jobs, 1):
        path = args.out/f"{suite}.csv"
        tag = (*case, str(rep))
        existing = [r for r in read(path) if (*key(r), r["repeat"]) == tag] if path.exists() else []
        check = (suite, *case)
        if suite in ("byte-control","dilate") or case[1] == "dilate":
            check = ("dilate", case[3], 3 if suite == "dilate" else int(case[4][-1]))
        if existing:
            row, = existing
            sha = row["sha256"]
        else:
            with tempfile.TemporaryDirectory(dir=args.out) as folder:
                work = Path(folder)
                cmd, out = command(args, suite, case, extra, rep, work)
                print(time.strftime("%T"), f"{idx}/{len(jobs)}", suite, *tag[1:], flush=True)
                subprocess.run(cmd, check=True)
                row, = read(work/"row.csv")
                if (key(row) != case or row["exitCode"] != "0" or int(row["peakRssKiB"]) <= 0
                        or not float(row["wallSeconds"]) >= float(row["internalSeconds"]) > 0):
                    raise ValueError(row)
                sha = digest(out, case) if out else ""
                row["sha256"] = sha
        if sha != seen.setdefault(check, sha):
            raise ValueError(f"Output mismatch: {tag} {sha} vs {seen[check]}")
        if not existing:
            with path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                if not stream.tell():
                    writer.writeheader()
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", choices=TOOLS, required=True)
    parser.add_argument("--mask-layout", choices=("packed", "byte"), default="packed",
                        help="Rust dilation: use byte for ChunkProcessing 0.1.0")
    parser.add_argument("--out", type=Path, required=True, help="Campaign directory; one subdirectory per tool")
    parser.add_argument("--suite", action="append", choices=FILES)
    parser.add_argument("--side", type=int, action="append", choices=SIDES)
    parser.add_argument("--operation", action="append")
    parser.add_argument("--repeat", type=int, help="Override repeat count for trials only")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Generate missing inputs before running")
    parser.add_argument("--input-root", type=Path, default="tmp/benchmarks/input")
    parser.add_argument("--zarr-root", type=Path, default="tmp/benchmarks/input-zarr-chunk-fast-20260624")
    parser.add_argument("--zarr-tiff-root", type=Path, default="tmp/benchmarks/input-tiff-zarr-chunk-fast-20260624")
    parser.add_argument("--full-input", type=Path, default="tmp/lmip-median/uint16-full")
    parser.add_argument("--stackprocessing-dll", default="benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0/StackProcessing.Benchmarks.dll")
    parser.add_argument("--itk-exe", default="benchmarks/cpp-itk/build/benchmark_itk")
    parser.add_argument("--matlab-exe", default=os.environ.get("MATLAB_EXE", "matlab"))
    args = parser.parse_args()
    if args.repeat is not None and args.repeat < 1:
        parser.error("--repeat must be positive")
    args.out = args.out / args.tool
    args.backend = TOOLS[args.tool]
    args.python, args.pixel_type, args.shape, args.workers, args.results = sys.executable, "UInt8", cube(1024), 3, ""
    run(args)


if __name__ == "__main__":
    main()

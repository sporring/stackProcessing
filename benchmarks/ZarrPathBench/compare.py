# SPDX-License-Identifier: MPL-2.0
"""Generate fixtures and verify complete outputs outside the timed .NET processes."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "fill7": ((7, 39, 67), (3, 17, 29), "raw"),
    "edges": ((7, 39, 67), (3, 17, 29), "raw"),
    "small": ((16, 128, 256), (4, 64, 64), "raw"),
    "medium": ((16, 512, 512), (8, 128, 128), "raw"),
    "large": ((16, 512, 512), (8, 256, 256), "raw"),
    "thick": ((64, 1024, 1024), (8, 512, 512), "raw"),
    "noisy": ((16, 512, 512), (8, 128, 128), "zstd"),
    "deep": ((64, 512, 512), (8, 256, 256), "raw"),
    "zstd": ((16, 512, 512), (8, 128, 128), "zstd"),
    "blosc": ((16, 512, 512), (8, 128, 128), "blosc"),
}


def create(path, shape, chunks, codec, dtype, fill=0):
    codecs = {"raw": None, "zstd": [zarr.codecs.ZstdCodec(level=3, checksum=False)],
              "blosc": [zarr.codecs.BloscCodec(cname="lz4", clevel=3, shuffle="shuffle")]}
    group = zarr.create_group(store=str(path), zarr_format=3)
    return group.create_array("0", shape=(1, 1, *shape), chunks=(1, 1, *chunks),
                              dtype=dtype, dimension_names=tuple("tczyx"),
                              fill_value=fill, compressors=codecs[codec])


def blocks(shape, chunks, case):
    starts = [range(0, n, b) for n, b in zip(shape, chunks)]
    for pos in itertools.product(*starts):
        region = tuple(slice(i, min(i + b, n)) for i, b, n in zip(pos, chunks, shape))
        z, y, x = np.ogrid[region]
        data = ((x * 3 + y * 5 + z * 11) % 509).astype("<u2")
        if case == "noisy":
            rng = np.random.default_rng([42, *pos])
            data = rng.integers(0, 65536, size=data.shape, dtype="<u2")
        if case in ("edges", "fill7") and not any(pos):
            data.fill(7 if case == "fill7" else 0)
        yield (0, 0, *region), data


def verify(path, case, op):
    shape, chunks, _ = CASES[case]
    arr = zarr.open_array(str(path / "0"), mode="r")
    dtype = "uint8" if op == "threshold" else "uint16"
    if (arr.shape, arr.chunks, arr.dtype) != ((1, 1, *shape), (1, 1, *chunks), np.dtype(dtype)):
        raise ValueError(f"Bad metadata: {arr}")
    for region, expected in blocks(shape, chunks, case):
        if op == "threshold":
            expected = (expected >= 128).astype("u1")
        elif op == "write":
            template = next(blocks(chunks, chunks, "noisy" if case == "noisy" else "template"))[1]
            expected = template[tuple(slice(n) for n in expected.shape)]
        np.testing.assert_array_equal(arr[region], expected, err_msg=f"{path}: {region}")


def run(case, repeats, ops, backends):
    shape, chunks, codec = CASES[case]
    env = os.environ.copy()
    var = {"Darwin": "DYLD_LIBRARY_PATH", "Windows": "PATH"}.get(platform.system(), "LD_LIBRARY_PATH")
    native = Path(env.get("CARGO_TARGET_DIR", ROOT / "tmp/zarr-probe/cargo")) / "release"
    env[var] = os.pathsep.join(filter(None, (str(native.resolve()), env.get(var))))
    dll = env.get("ZARR_BENCH_DLL", ROOT / "tmp/fft/bin/ZarrPathBench/release/ZarrPathBench.dll")
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "src"
        arr = create(source, shape, chunks, codec, "uint16", 7 if case == "fill7" else 0)
        next(blocks(chunks, chunks, "noisy" if case == "noisy" else "template"))[1].tofile(Path(work) / "template.bin")
        digest = hashlib.sha256()
        for region, data in blocks(shape, chunks, case):
            if case not in ("edges", "fill7") or any(s.start for s in region[2:]):
                arr[region] = data
            digest.update(data.tobytes())
        for op, backend in itertools.product(ops, backends):
            if backend == "close" and op == "read":
                continue
            with tempfile.TemporaryDirectory(dir=work) as trial:
                paths = [] if op == "read" else [Path(trial) / str(i) for i in range(repeats+1)]
                for path in paths:
                    create(path, shape, chunks, codec, "uint8" if op == "threshold" else "uint16")
                cmd = ["dotnet", str(dll), backend, op, str(source), trial,
                       *map(str, (repeats, *shape, *chunks))]
                result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE,
                                        text=True, env=env, timeout=180)
                row = json.loads(result.stdout.strip().splitlines()[-1])
                if op == "read" and row["digest"].lower() != digest.hexdigest():
                    raise ValueError(f"Incorrect read: {case}/{backend}")
                for path in paths:
                    verify(path, case, op)
                median = statistics.median(p["ms"] for p in row["passes"][1:])
                def payload(path):
                    return sum(p.stat().st_size for p in (path / "0" / "c").rglob("*") if p.is_file())
                yield dict(input_stored=payload(source) if op != "write" else 0,
                           output_stored=payload(paths[-1]) if paths else 0, case=case, backend=backend, operation=op, shape=shape, chunks=chunks,
                           codec=codec, median_ms=median, mib_s=int(np.prod(shape))*2/2**20/(median/1000),
                           **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["edges"])
    parser.add_argument("--ops", nargs="+", choices=["read", "write", "copy", "threshold"],
                        default=["read", "write", "copy", "threshold"])
    parser.add_argument("--backends", nargs="+", choices=["net", "direct", "zarrs", "close"],
                        default=["net", "direct", "zarrs", "close"])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for case in args.cases:
        for record in run(case, args.repeat, args.ops, args.backends):
            print(json.dumps(record), flush=True)

# SPDX-License-Identifier: MPL-2.0
"""Time the public scalar Zarr pipelines, rotating worker counts in one process."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np
import zarr


def fixture(path, data):
    group = zarr.create_group(store=str(path), zarr_format=3)
    group.attrs["ome"] = {"version": "0.5", "multiscales": [{
        "name": "scan", "axes": [{"name": n, "type": t} for n, t in zip(
            "tczyx", ["time", "channel", "space", "space", "space"])],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1, 1, 1, 1, 1]}]}]}]}
    array = group.create_array("0", shape=(1, 1, *data.shape), chunks=(1, 1, 8, 128, 128),
                               dtype="uint16", dimension_names=tuple("tczyx"),
                               compressors=[zarr.codecs.ZstdCodec(level=3, checksum=False)])
    array[0, 0] = data


def measure(dll, mode, data, workers):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        fixture(root / "input", data)
        order = []
        for i in range(8):
            start = i % len(workers)
            order.extend(workers[start:] + workers[:start])
        cmd = ["dotnet", dll, "pipeline", mode, str(root / "input"), work,
               str(len(data)), *map(str, order)]
        result = json.loads(subprocess.check_output(cmd, timeout=180, text=True).splitlines()[-1])
        assert [p["workers"] for p in result["passes"]] == order
        for i in range(len(order)):
            arr = zarr.open_array(str(root / str(i) / "0"), mode="r")
            assert arr.shape == (1, 1, *data.shape) and arr.dtype == data.dtype
            assert arr.chunks == (1, 1, 8, 128, 128)
            np.testing.assert_array_equal(arr[0, 0], data)
        warm = result["passes"][2*len(workers):]
        for n in workers:
            samples = [p for p in warm if p["workers"] == n]
            print(mode, n, {key: round(statistics.median(p[key] for p in samples), 2)
                            for key in ("ms", "allocated", "peak_bytes", "rentals")}, flush=True)


if __name__ == "__main__":
    limits = list(map(int, sys.argv[2:])) or [1, 2, 4]
    z, y, x = np.ogrid[:16, :512, :512]
    ramp = ((x*3 + y*5 + z*11) % 509).astype("u2")
    for data in (ramp, np.random.default_rng(42).integers(0, 4096, ramp.shape, dtype="u2")):
        print("ramp" if data is ramp else "noise", flush=True)
        for mode in ("slices", "thick"):
            measure(sys.argv[1], mode, data, limits)

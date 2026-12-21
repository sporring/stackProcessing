# SPDX-License-Identifier: MPL-2.0
"""Independent, optional storage integration checks. See docs/CHUNKPROCESSING_STORAGE.md."""
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import zarr


def run(*args, fail=False, policy=None):
    env = os.environ.copy()
    if policy is None:
        env.pop("STACKPROCESSING_ZARR", None)
    else:
        env["STACKPROCESSING_ZARR"] = policy
    result = subprocess.run(["dotnet", sys.argv[1], *map(str, args)], timeout=45,
                            env=env)
    if result.returncode != (2 if fail else 0):
        raise AssertionError((result.returncode, args))


data = np.arange(7*9*13, dtype="u2").reshape(7, 9, 13)
dataset = "/entry/data/data"
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    for axes in itertools.permutations(range(3)):
        src = root / "input.h5"
        with h5py.File(src, "w") as f:
            f.create_dataset(dataset, data=data.transpose(np.argsort(axes)), dtype=">u2",
                             chunks=True, compression="gzip", shuffle=True)
        for mode, depth in [("all", 7), ("range", 4), ("random", 4)]:
            dst = root / "out.h5"
            run(mode, src, dst, *axes, depth)
            with h5py.File(dst) as f:
                actual = f[dataset][...].transpose(axes)
                assert tuple(f[dataset].chunks[i] for i in axes) == (2, 3, 5)
                if mode == "random":
                    assert len(actual) == depth
                    for frame in actual:
                        assert any(np.array_equal(frame, page) for page in data)
                else:
                    np.testing.assert_array_equal(actual, data[::-2] if mode == "range" else data)
            dst.unlink()
    for depth in (6, 8):
        run("all", src, dst, *axes, depth, fail=True)
        assert not dst.exists()
    dst.write_bytes(b"existing")
    run("all", src, dst, *axes, 7, fail=True)
    assert dst.read_bytes() == b"existing"
    run("all", src, dst, 1, 1, 0, 7, fail=True)
    dst.unlink()
    for mode, values in [("float32", data), ("uint64", data.astype("u8") + 2**53)]:
        with h5py.File(src, "w") as f:
            f.create_dataset(dataset, data=values)
        run(mode, src, dst)
        with h5py.File(dst) as f:
            assert f[dataset].dtype == np.dtype(mode)
            np.testing.assert_array_equal(f[dataset][...], values)
        dst.unlink()
    src = root / "in.zarr"
    group = zarr.create_group(store=str(src), zarr_format=3)
    group.attrs["ome"] = {"version": "0.5", "multiscales": [{
        "name": "scan", "axes": [{"name": n, "type": t} for n, t in zip(
            "tczyx", ["time", "channel", "space", "space", "space"])],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1, 1, 1, 1, 1]}]}]}]}
    a = group.create_array("0", shape=(2, 2, *data.shape), chunks=(1, 1, 3, 4, 5),
                           dtype="uint16", fill_value=7, dimension_names=tuple("tczyx"),
                           compressors=[zarr.codecs.ZstdCodec(level=3, checksum=False)])
    expected = data.copy()
    expected[:3, :4, :5] = 7
    a[1, 1] = expected
    assert not (src / "0/c/1/1/0/0/0").exists()
    run("limited", src, root / "unused")
    run("budget", src, root / "unused")
    run("cancel", src, root / "cancel.zarr")
    assert not (root / "cancel.zarr").exists()
    assert not list(root.glob("*.partial-*"))
    for mode, desired in [("rangeZ", expected[::-2]), ("aligned", expected[1:6]),
                          ("thick", expected), ("randomZ", None)]:
        dst = root / f"{mode}.zarr"
        if mode == "thick":
            for workers in (1, 2, 3, 8):
                dst = root / f"thick-{workers}.zarr"
                run(mode, src, dst, workers)
                np.testing.assert_array_equal(zarr.open_array(str(dst / "0"), mode="r")[0, 0], expected)
        else:
            run(mode, src, dst)
        b = zarr.open_array(str(dst / "0"), mode="r")
        assert b.chunks == (1, 1, 3, 5, 6)
        if desired is None:
            assert b.shape == (1, 1, 4, 9, 13)
            for frame in b[0, 0]:
                assert any(np.array_equal(frame, page) for page in expected)
        else:
            np.testing.assert_array_equal(b[0, 0], desired)
        if mode == "thick":
            for name in ("packed1", "packed2"):
                packed = root / f"{name}.zarr"
                run("packed", dst, packed)
                np.testing.assert_array_equal(zarr.open_array(str(packed / "0"), mode="r")[0, 0], expected)
                dst = packed
    run("shortZ", src, root / "shortZ.zarr", fail=True)
    assert not (root / "shortZ.zarr").exists()
    assert not list(root.glob("*.partial-*"))
    for policy in (None, "chunkprocessing", "sync"):
        dst = root / f"{policy}.zarr"
        run("zarr", src, dst, policy=policy)
        b = zarr.open_array(str(dst / "0"), mode="r")
        assert b.shape == (1, 1, *data.shape) and b.chunks == a.chunks
        np.testing.assert_array_equal(b[0, 0], expected)
        run("zarr", src, dst, policy=policy, fail=True)
        np.testing.assert_array_equal(b[0, 0], expected)
    for mode in ("stop", "short"):
        dst = root / f"{mode}.zarr"
        run(mode, src, dst, fail=mode == "short")
        assert not dst.exists()
        assert not list(root.glob("*.partial-*"))
    (src / "0/c/1/1/2/2/2").write_bytes(b"broken")
    run("thick", src, root / "broken.zarr", 3, fail=True)
    assert not (root / "broken.zarr").exists()
    run("zarr", src, root / "bad.zarr", fail=True)
    assert not (root / "bad.zarr").exists()
    assert not list(root.glob("*.partial-*"))
    del group["0"]
    a = group.create_array("0", shape=(2, 2, *data.shape), chunks=(1, 1, 4, 10, 16),
                           dtype="uint16", dimension_names=tuple("tczyx"), compressors=None)
    a[1, 1] = data
    dst = root / "oversized.zarr"
    run("zarr", src, dst)
    b = zarr.open_array(str(dst / "0"), mode="r")
    assert b.chunks == (1, 1, 4, 9, 13)
    np.testing.assert_array_equal(b[0, 0], data)
print("Storage interoperability checks passed.")

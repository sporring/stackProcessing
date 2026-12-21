# SPDX-License-Identifier: MPL-2.0
"""Isolated reader comparisons. Only emit rows after output equivalence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DLL = Path(os.getenv("TIFF_BENCH_DLL", HERE / "bin/Release/net10.0/TiffPathBench.dll")).resolve()
NATIVE = Path(os.getenv("TIFF_BENCH_NATIVE", ROOT / "tmp/tiff-probe/cargo/release")).resolve()
READERS = ("bitmiracle", "mapped", "file", "file-uncached", "into")


def probe(source, dtype, mode, reader, repeat, group):
    env = dict(os.environ, DOTNET_TieredCompilation="0")
    loader = {"darwin": "DYLD_LIBRARY_PATH", "win32": "PATH"}.get(sys.platform, "LD_LIBRARY_PATH")
    env[loader] = os.pathsep.join(filter(None, [str(NATIVE), env.get(loader)]))
    args = ["dotnet", str(DLL), "probe", "--reader", reader, "--input", str(source),
            "--mode", mode, "--pixel-type", dtype, "--repeat", str(repeat), "--group", str(group)]
    record = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True, env=env)
    row = json.loads(record.stdout.strip().splitlines()[-1])
    if row["reader"] != reader or (reader == "into") != (row["into_pages"] > 0):
        raise ValueError(f"Incorrect dispatch for {reader}: {source}, {mode}")
    if row["copied"] != (row["bytes"] if reader in ("file", "file-uncached") else 0):
        raise ValueError(f"Unexpected adapter copy count for {reader}: {source}, {mode}")
    return row


def compare(source, dtype, mode, repeat=3, group=8, readers=READERS):
    rows = []
    for reader in readers:
        row = probe(source, dtype, mode, reader, repeat, group)
        row.update(dataset=source.name, dtype=dtype, group=group if mode.startswith("thick") else 1,
                   order="reverse" if readers[-1] == "bitmiracle" else "normal")
        if rows and (row["bytes"], row["digest"]) != (rows[0]["bytes"], rows[0]["digest"]):
            raise ValueError(f"{reader} output differs from {rows[0]['reader']}: {source}, {mode}")
        rows.append(row)
    baseline = next(row["ms"] for row in rows if row["reader"] == "bitmiracle")
    for row in rows:
        row.update(MiB_s=row["bytes"] * 1000 / (2**20 * row["ms"]),
                   speedup=baseline / row["ms"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("dtype", choices=["UInt8", "UInt16", "Float32"])
    parser.add_argument("modes", nargs="+", choices=["read", "random", "thick", "volume",
                                                      "copy", "deflate-copy", "thick-copy", "threshold", "gaussian"])
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--reverse", action="store_true", help="Run BitMiracle last, still as baseline")
    parser.add_argument("--binding", action="store_true", help="Compare the two StackIO implementations only")
    args = parser.parse_args()
    readers = ("bitmiracle", "chunkprocessing") if args.binding else READERS
    if args.reverse:
        readers = readers[::-1]
    for mode in args.modes:
        for record in compare(args.input, args.dtype, mode, args.repeat, args.group, readers):
            print(json.dumps(record), flush=True)

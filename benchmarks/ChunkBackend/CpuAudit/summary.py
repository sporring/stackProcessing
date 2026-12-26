# SPDX-License-Identifier: MPL-2.0
"""Validate paired campaigns, summarize without pooling trials across processes."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

folder = Path(sys.argv[1])


def summarize(rows, filename, metrics):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = tuple(row["case"])
        runs = grouped[key][row["version"]]
        repeat = int(row["repeat"])
        assert repeat not in runs
        runs[repeat] = row
    records = []
    hashes = {}
    for key, pair in grouped.items():
        assert sorted(pair) == ["base", "current"]
        assert sorted(pair["base"]) == sorted(pair["current"]) == [0, 1, 2]
        record = dict(zip(("op", "side", "depth", "workers", "radius"), key))
        for version, runs in pair.items():
            for row in runs.values():
                assert hashes.setdefault(key, row["sha256"]) == row["sha256"]
            for name, value in metrics.items():
                sample = [value(r) for r in runs.values()]
                record[version+"_"+name] = round(median(sample), 7)
        unit, time = next(iter(metrics.items()))
        record["speedup"] = round(record["base_"+unit]/record["current_"+unit], 3)
        record["faster_pairs"] = sum(time(pair["base"][n]) > time(pair["current"][n]) for n in range(3))
        records.append(record)
    with (folder/filename).open("w") as out:
        writer = csv.DictWriter(out, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return hashes


def resident():
    for line in (folder/"resident.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert r["calls"] > 0 and r["returns"] == r["rentals"]
        assert r["rss"] > 0 and len(r["ms"]) == len(r["managed"]) == 10
        yield r


def tiff(filename):
    with (folder/filename).open() as f:
        for r in csv.DictReader(f):
            r["case"] = (r["operation"],int(r["side"]),int(r["side"]),int(r["workers"]),int(r["radius"]))
            yield r


disk_metrics = {
    "seconds": lambda r: float(r["seconds"]),
    "wall": lambda r: float(r["wall"]),
    "rss_MiB": lambda r: int(r["rss_bytes"])/2**20,
}
hashes = summarize(tiff("tiff.csv"), "tiff-summary.csv", disk_metrics)
assert len(hashes) == 21
for side in (256,512,1024):
    for w in range(1,5):
        assert hashes["dilate",side,side,1,3] == hashes["dilate-zonohedral",side,side,w,3]

if (folder/"main.csv").exists():
    current = summarize(tiff("main.csv"), "main-summary.csv", disk_metrics)
    assert len(current) == 9 and all(hashes[k] == v for k,v in current.items())

if (folder/"resident.jsonl").exists():
    hashes = summarize(resident(), "resident-summary.csv", {
        "ms": lambda r: median(r["ms"][3:]),
        "cold_ms": lambda r: r["ms"][0],
        "warmup_ms": lambda r: median(r["ms"][1:3]),
        "managed_B": lambda r: median(r["managed"][3:]),
        "rss_MiB": lambda r: r["rss"]/2**20,
        "peak_MiB": lambda r: r["peak"]/2**20,
        "chunks": lambda r: r["chunks"],
        "rentals": lambda r: r["rentals"],
        "calls": lambda r: r["calls"],
    })
    assert len(hashes) == 82
    assert hashes["mask",1024,8,1,0] == hashes["range",1024,8,1,0]
    for (name,side,d,w,r), digest in hashes.items():
        if w == 3:
            assert digest == hashes[name,side,d,1,r]

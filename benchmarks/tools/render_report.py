#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Validate a completed participant, merge into a staged copy and redraw its report figures."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from run_report import BASE, FILES, FIELDS, TOOLS, launches, key, read

METRICS = ("internalSeconds", "wallSeconds", "peakRssKiB")


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(args):
    expected = defaultdict(dict)
    for suite, case, extra, rep in launches(args):
        expected[suite][(*case, str(rep))] = extra
    verified = {}
    seen = {}
    for suite, jobs in expected.items():
        rows = read(args.out / args.tool / f"{suite}.csv")
        if Counter((*key(r), r["repeat"]) for r in rows) != Counter(jobs.keys()):
            raise ValueError(f"{suite}: missing, extra or duplicate launches")
        for r in rows:
            case = key(r)
            if (r["exitCode"] != "0" or not all(0 < float(r[k]) < math.inf for k in METRICS)
                    or float(r["wallSeconds"]) < float(r["internalSeconds"])):
                raise ValueError(r)
            if suite == "histogram":
                continue  # Validated by the benchmark; no file is emitted.
            identity = (suite, *case)
            if args.tool == "rust" and (suite == "dilate" or case[1] == "dilate"):
                layout = "byte" if suite == "byte-control" else args.mask_layout
                if f"--mask-layout {layout}" not in r["command"]:
                    raise ValueError(f"Incorrect mask layout: {r}")
                identity = ("dilate", case[3], 3 if suite == "dilate" else int(case[4].split("=")[1]))
            sha = r["sha256"]
            if not re.fullmatch("[a-f0-9]{64}", sha) or seen.setdefault(identity, sha) != sha:
                raise ValueError(f"Missing or inconsistent output digest: {case}")
        verified[suite] = rows
    if args.tool == "rust" and not json.loads((args.out / args.tool / "binaries.json").read_text()):
        raise ValueError("Missing build fingerprints")
    return verified


def rankings(suite, rows):
    samples = defaultdict(lambda: defaultdict(list))
    for row in rows:
        backend, *case = key(row)
        samples[tuple(case)][backend].append(row)
    for case, by_backend in samples.items():
        sp = "stackprocessing" if suite == "tiff" else "stackprocessing-zarr"
        if len(by_backend) != (4 if suite == "tiff" else 2):
            raise ValueError(f"Missing report participant for {case}")
        for metric in METRICS:
            times = {b: median(float(r[metric]) for r in runs) for b, runs in by_backend.items()}
            leader = min(times, key=times.get)
            best = times[leader]
            yield dict(suite=suite, **dict(zip(FIELDS[1:], case)), metric=metric,
                       stackprocessing=times[sp], leader=leader, best=best,
                       gapPercent=100 * (times[sp] - best) / best)


def tool(name, *args):
    subprocess.run([sys.executable, "-B", f"benchmarks/tools/{name}.py", *args], check=True)


def render(args, verified):
    dest = args.out / "merged" / args.tool
    figures = dest / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str((args.out / "mpl").resolve()))
    scores = []
    for suite, fresh in verified.items():
        if suite == "byte-control":
            continue
        name = FILES[suite]
        raw = dest / name
        summary = dest / name.replace("raw.", "summary.")
        old = read(args.baseline / name)
        selected = {r["backend"] for r in fresh}
        counts = Counter(map(key, fresh))
        if set(counts) != {key(r) for r in old if r["backend"] in selected}:
            raise ValueError(f"Baseline and refreshed grids differ for {name}")
        untouched = [r for r in old if r["backend"] not in selected]
        merged = untouched + [{k: r[k] for k in old[0]} for r in fresh]
        write(raw, merged)
        if suite in ("tiff", "zarr", "full"):
            tool("summarize_results", "--input", raw, "--output", summary)
            if suite != "full":
                for path in (raw, summary):
                    def controls(p):
                        return [r for r in read(p) if r["backend"] not in selected]
                    if controls(path) != controls(args.baseline / path.name):
                        raise ValueError(f"Changed competitor data: {path}")
                scores.extend(rankings(suite, merged))
            if suite == "tiff":
                tool("plot_results", "--input", summary, "--output-dir", figures)
            if suite == "zarr":
                tool("plot_zarr_chunk_comparison", "--summary", summary, "--output-dir", figures,
                     "--latex-dir", dest/"latex", "--prefix", "zarr-chunk-fast", "--metrics", "internal,peak")
        else:
            tool(f"plot_chunk_{suite}_parallel", "--input", raw, "--summary", summary, "--output-dir", figures)
        if sorted(int(r["n"]) for r in read(summary)) != sorted(Counter(map(key, merged)).values()):
            raise ValueError(f"Incorrect repeat counts: {summary}")
        print(f"{suite}: {len(fresh)} refreshed, {len(untouched)} retained")
    write(dest / "rankings.csv", scores)
    print(f"Staged results: {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True, choices=TOOLS)
    parser.add_argument("--mask-layout", choices=("packed", "byte"), default="packed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=BASE)
    args = parser.parse_args()
    args.backend = TOOLS[args.tool]
    args.suite = args.operation = args.side = args.repeat = None
    render(args, validate(args))


if __name__ == "__main__":
    main()

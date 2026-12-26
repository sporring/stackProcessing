#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Compare two complete Rust report runs, without changing either participant."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from render_report import METRICS, validate, write
from run_report import FIELDS, TOOLS, key


def campaign(folder):
    layout = folder / "rust" / "mask-layout.txt"
    args = argparse.Namespace(tool="rust", backend=TOOLS["rust"], out=folder,
                              mask_layout=layout.read_text().strip() if layout.exists() else "packed",
                              suite=None, operation=None, side=None, repeat=None)
    runs = defaultdict(list)
    for suite, rows in validate(args).items():
        for row in rows:
            runs[suite, key(row)].append(row)
    return runs


def compare(identity, old, new):
    suite, case = identity
    if len(old) != len(new):
        raise ValueError(f"Different repeat counts: {identity}")
    sha = old[0]["sha256"]
    if sha != new[0]["sha256"]:
        raise ValueError(f"Different outputs: {identity}")
    result = dict(suite=suite, **dict(zip(FIELDS, case)), repeats=len(old), sha256=sha)
    for metric in METRICS:
        a, b = [median(float(r[metric]) for r in rows) for rows in (old, new)]
        result["baseline_" + metric] = a
        result["current_" + metric] = b
        result["ratio_" + metric] = a / b
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old, new = campaign(args.baseline), campaign(args.current)
    primary = {k for k in old if k[0] != "byte-control"}
    if primary != {k for k in new if k[0] != "byte-control"}:
        raise ValueError("Different report grids")
    rows = [compare(k, old[k], new[k]) for k in sorted(primary)]
    # Matched byte-only control when comparing a byte release to a packed development build.
    for (suite, case), runs in new.items():
        if suite == "byte-control":
            rows.append(compare((suite, case), old.get((suite, case), old["tiff", case]), runs))
    write(args.output, rows)


if __name__ == "__main__":
    main()

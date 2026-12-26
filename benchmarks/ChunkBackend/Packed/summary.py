# SPDX-License-Identifier: MPL-2.0
"""Validate the campaign and summarize medians across launches."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

out = Path(sys.argv[1])
groups = defaultdict(dict)
digests = {}


def rows(filename):
    for line in (out/filename).read_text().splitlines():
        p = json.loads(line)
        w,h,d,workers,op,r = p["case"]
        key = (w,h,d,"fork" if op=="retained" else op,r)
        assert digests.setdefault(key,p["sha256"]) == p["sha256"]
        for s in [p["early"],p["cancel"],p["check"],*p["samples"]]:
            if s:
                assert s["rentals"] == s["returns"] and 0 < s["peak"] <= s["reserved"]
        yield p


checks = list(rows("checks.jsonl"))
assert all(p["early"] and p["cancel"] for p in checks)
if out.name == "packed-bbe6819":  # Archived campaign predates fork cleanup.
    assert len(checks) == 44
else:
    assert len(checks) == 46
    assert {p["route"] for p in checks if p["case"][4] == "fork"} == {"byte", "packed"}
for p in rows("raw.jsonl"):
    group = groups[(*p["case"],p["route"])]
    assert p["repeat"] not in group and len(p["samples"]) == 8
    group[p["repeat"]] = p
assert len(groups) == 58
results = []
for key,group in groups.items():
    assert sorted(group) == [0,1,2,3]
    row = dict(zip(("width","height","depth","workers","operation","radius","route"),key))
    for field in ("ms","managed","peak","reserved","chunks","rentals"):
        row[field] = median(median(p["samples"][i][field] for i in range(3,8)) for p in group.values())
    row["cold_ms"] = median(p["samples"][0]["ms"] for p in group.values())
    row["warmup_ms"] = median(median(s["ms"] for s in p["samples"][1:3]) for p in group.values())
    row["rss"] = median(p["rss"] for p in group.values())
    control = {"packed":"byte","blocked":"threshold"}.get(key[-1], key[-1])
    ratios = []
    for i,p in group.items():
        ref = groups[(*key[:-1],control)][i]
        ratios.append(median(s["ms"] for s in ref["samples"][3:])/median(s["ms"] for s in p["samples"][3:]))
    row.update(speedup=round(median(ratios),3), low=round(min(ratios),3), high=round(max(ratios),3))
    results.append(row)
with (out/"summary.csv").open("w") as f:
    writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
print(f"{len(checks)} checks; {len(results)} routes, {sum(map(len,groups.values()))} timed launches")

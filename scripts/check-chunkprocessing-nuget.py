# SPDX-License-Identifier: MPL-2.0
"""Check an application's build/publish output against the original numerical nupkg."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zipfile


def check(app, package, digest, rid):
    deps = json.loads(app.with_suffix(".deps.json").read_text(encoding="utf-8-sig"))
    target = deps["targets"][deps["runtimeTarget"]["name"]]
    key = "ChunkProcessing/0.1.0"
    library = deps["libraries"].get(key, {})
    if library.get("type") != "package" or library.get("sha512") != digest:
        raise SystemExit(f"{app}: wrong or missing {key} package in dependency graph")

    assets = target[key]
    managed = "lib/net10.0/ChunkProcessing.dll"
    if managed not in assets.get("runtime", {}):
        raise SystemExit(f"{app}: missing managed runtime asset")
    native = assets.get("native", assets.get("runtimeTargets", {}))
    selected = [p for p in native if p.startswith(f"runtimes/{rid}/native/") and "chunkprocessing_ffi" in p]
    if len(selected) != 1:
        raise SystemExit(f"{app}: expected one numerical runtime for {rid}, got {selected}")

    # Portable deployments retain all RIDs. RID-specific publish flattens native assets.
    expected = {Path(managed).name: managed}
    for path in native:
        if "chunkprocessing_ffi" in path:
            expected[Path(path).name if "native" in assets else path] = path
    actual = {p.relative_to(app.parent).as_posix() for p in app.parent.rglob("*")
              if p.name == "ChunkProcessing.dll" or "chunkprocessing_ffi" in p.name}
    if actual != expected.keys():
        raise SystemExit(f"{app}: unexpected or missing files: {actual ^ expected.keys()}")
    for path, member in expected.items():
        if (app.parent / path).read_bytes() != package.read(member):
            raise SystemExit(f"{app}: {path} differs from package")
    print(f"{app}: verified {key} ({rid})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nupkg", type=Path)
    parser.add_argument("rid")
    parser.add_argument("apps", type=Path, nargs="+", help="application DLLs, not class libraries")
    args = parser.parse_args()
    digest = "sha512-" + base64.b64encode(hashlib.sha512(args.nupkg.read_bytes()).digest()).decode()
    with zipfile.ZipFile(args.nupkg) as package:
        for app in args.apps:
            check(app, package, digest, args.rid)

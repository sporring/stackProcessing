# SPDX-License-Identifier: MPL-2.0
"""Check application outputs against the original numerical and optional storage nupkgs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zipfile


def check(app, deps, feed, rid, component, version):
    target = deps["targets"][deps["runtimeTarget"]["name"]]
    name = "ChunkProcessing" if component == "ffi" else f"ChunkProcessing.{component}"
    key = f"{name}/{version}"
    nupkg = feed / f"{name}.{version}.nupkg"
    cached = not nupkg.is_file()
    if cached:
        nupkg = feed / key.lower() / nupkg.name.lower()
    digest = base64.b64encode(hashlib.sha512(nupkg.read_bytes()).digest()).decode()
    if cached:
        # NuGet records the archive hash and the signed package's content hash separately.
        if digest != nupkg.with_suffix(".nupkg.sha512").read_text().strip():
            raise SystemExit(f"{app}: wrong archive hash for {key}")
        digest = json.loads((nupkg.parent / ".nupkg.metadata").read_text())["contentHash"]
    library = deps["libraries"].get(key, {})
    if library.get("type") != "package" or library.get("sha512") != "sha512-" + digest:
        raise SystemExit(f"{app}: wrong or missing {key} package in dependency graph")

    assets = target[key]
    expected = {}
    if component == "ffi":
        managed = "lib/net10.0/ChunkProcessing.dll"
        if managed not in assets.get("runtime", {}):
            raise SystemExit(f"{app}: missing managed runtime asset")
        expected[Path(managed).name] = managed
    stem = "chunkprocessing_" + component.lower()
    native = assets.get("native", assets.get("runtimeTargets", {}))
    selected = [p for p in native if p.startswith(f"runtimes/{rid}/native/") and stem in p]
    if len(selected) != 1:
        raise SystemExit(f"{app}: expected one {stem} runtime for {rid}, got {selected}")

    # Portable deployments retain all RIDs. RID-specific publish flattens native assets.
    for path in native:
        if stem in path:
            expected[Path(path).name if "native" in assets else path] = path
    actual = {p.relative_to(app.parent).as_posix() for p in app.parent.rglob("*")
              if (component == "ffi" and p.name == "ChunkProcessing.dll") or stem in p.name}
    if actual != expected.keys():
        raise SystemExit(f"{app}: unexpected or missing files: {actual ^ expected.keys()}")
    with zipfile.ZipFile(nupkg) as package:
        for path, member in expected.items():
            if (app.parent / path).read_bytes() != package.read(member):
                raise SystemExit(f"{app}: {path} differs from package")
    print(f"{app}: verified {key} ({rid})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path, help="NuGet global packages directory or flat candidate feed")
    parser.add_argument("--all-storage", action="store_true", help="require Zarr, Tiff and Hdf5 packages")
    parser.add_argument("--version", default="0.2.0-dev.1", help="expected version for every ChunkProcessing package")
    parser.add_argument("rid")
    parser.add_argument("apps", type=Path, nargs="+", help="application DLLs, not class libraries")
    args = parser.parse_args()
    for app in args.apps:
        deps = json.loads(app.with_suffix(".deps.json").read_text(encoding="utf-8-sig"))
        check(app, deps, args.feed, args.rid, "ffi", args.version)
        for name in ("Zarr", "Tiff", "Hdf5"):
            if args.all_storage or any(key.startswith(f"ChunkProcessing.{name}/") for key in deps["libraries"]):
                check(app, deps, args.feed, args.rid, name, args.version)

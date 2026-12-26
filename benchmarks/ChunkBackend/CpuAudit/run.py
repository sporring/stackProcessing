# SPDX-License-Identifier: MPL-2.0
"""Run from the StackProcessing root. No in-place changes to builds or historical CSVs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

root = Path("tmp/cpu26")
native = "libchunkprocessing_ffi.dylib"
variants = {"base": root/"base/target/release"/native,
            "current": root/"current/optimized/release"/native}


def prepare(project, work):
    for version, library in variants.items():
        dest = work/version
        shutil.copytree(root/"host/bin"/project/"release", dest)
        shutil.copy2(library, dest/native)
        print(version, hashlib.sha256((dest/native).read_bytes()).hexdigest(), flush=True)


def pairs(cases, repeats):
    for repeat in range(repeats):
        for i, case in enumerate(cases):
            for version in list(variants)[::(-1 if (repeat+i)%2 else 1)]:
                yield case, repeat, version


def resident(work, out, repeats):
    prepare("ChunkBackend", work)
    cases = []
    for kind in ("u16", "i16", "u8", "i32", "f32", "f32u16"):
        cases.extend([("direct-"+kind,1024,1,1,0), ("cast-"+kind,1024,8,1,0)])
    for kind in ("u8", "i8", "u16", "f32"):
        cases.extend([("summary-"+kind,1024,1,1,0), ("stats-"+kind,1024,8,1,0)])
    for name in ("lineX", "lineY", "lineZ", "lineXYZ"):
        cases.append((name,1024,3,1,3 if name=="lineXYZ" else 1))
    for workers in (1,3):
        for r in (1,2,3,5,9):
            for name in ("dilate","erode","opening","closing"):
                cases.append((name,256,25,workers,r))
        for name in ("max16","min64","max64","gradient","thresholdOpen"):
            cases.append((name,512,13,workers,3 if name=="thresholdOpen" else 0))
    cases.extend((name,1024,8,1,0) for name in ("project","stretchCast","stretchFloat","castStats","mask","range"))
    cases.append(("directProject",1024,1,1,0))
    cases.append(("minFloatVolume",512,4,1,0))
    hashes = {}
    for case,repeat,version in pairs(cases,repeats):
        dll = work/version/"ChunkBackend.dll"
        cmd = ["dotnet",dll,"cpu",*map(str,case)]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,env=dict(os.environ,DOTNET_TieredCompilation="0")) as proc:
            raw = proc.stdout.read()
            _,status,usage = os.wait4(proc.pid,0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            if proc.returncode:
                raise RuntimeError(cmd)
        row = json.loads(raw)
        row["rss"] = usage.ru_maxrss
        assert hashes.setdefault(case,row["sha256"]) == row["sha256"], (case, repeat, version)
        row.update(case=case,repeat=repeat,version=version)
        print(json.dumps(row,separators=(",",":")),file=out,flush=True)
        if version=="current":
            print(case,repeat,flush=True)


def tiff(work, out, repeats, main_only):
    import numpy as np
    import tifffile
    project = "StackProcessing.Benchmarks"
    prepare(project, work)
    cases = [(side,r,1,"dilate") for side in (256,512,1024) for r in (1,2,3)]
    if not main_only:
        cases += [(side,3,w,"dilate-zonohedral") for side in (256,512,1024) for w in (1,2,3,4)]
    hashes = {}
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow("operation side radius workers repeat version seconds wall rss_bytes sha256".split())
    for case, repeat, version in pairs(cases, repeats):
        side,r,w,op = case
        with tempfile.TemporaryDirectory(dir=work) as trial:
            target = Path(trial)/"out"
            timer = Path(trial)/"seconds"
            operation = "dilate-range-control" if op=="dilate" and not main_only else op
            args = ["dotnet",work/version/(project+".dll"),"run-tiff-series",
                    "--input",f"tmp/benchmarks/input/UInt8_{side}x{side}x{side}",
                    "--output",target,"--operation",operation,"--pixel-type","UInt8","--radius",str(r)]
            if op != "dilate":
                args.extend(["--workers",str(w)])
            env = dict(os.environ, STACKPROCESSING_TIFF="chunkprocessing",
                       BENCHMARK_INTERNAL_SECONDS_PATH=str(timer))
            start = time.perf_counter()
            with subprocess.Popen(args,env=env,stdout=subprocess.DEVNULL) as proc:
                _,status,usage = os.wait4(proc.pid,0)
                wall = time.perf_counter()-start
                proc.returncode = os.waitstatus_to_exitcode(status)
                if proc.returncode:
                    raise RuntimeError(args)
            digest = hashlib.sha256()
            files = sorted(target.glob("*.tiff"))
            assert len(files) == side, (target,len(files))
            for path in files:
                plane = tifffile.imread(path)
                assert plane.dtype == np.uint8 and plane.shape == (side,side) and plane.max() <= 1
                digest.update(plane.tobytes())
            sha = digest.hexdigest()
            assert hashes.setdefault(case,sha) == sha, (case, repeat, version)
            writer.writerow([op,side,r,w,repeat,version,float(timer.read_text()),wall,usage.ru_maxrss,sha])
            out.flush()
            print(case,repeat,version,round(wall,3),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["tiff","main","resident"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root) as work, args.output.open("x") as out:
        if args.suite == "resident":
            resident(Path(work),out,args.repeats)
        else:
            tiff(Path(work),out,args.repeats,args.suite=="main")

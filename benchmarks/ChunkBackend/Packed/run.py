# SPDX-License-Identifier: MPL-2.0
"""Run serially on macOS. One route per process, in alternating order."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

host = os.environ.get("CHUNK_BACKEND_HOST", "tmp/cpu26/bhost/bin/ChunkBackend/release/ChunkBackend.dll")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
hashes = {}


def run(case, route, repeat, rounds, stream):
    w, h, depth, workers, name, r = case
    cmd = ["dotnet", host, "packed", *map(str, case), route, str(rounds)]
    with tempfile.TemporaryFile(dir=out) as tmp:
        with subprocess.Popen(cmd, stdout=tmp, env=dict(os.environ, DOTNET_TieredCompilation="0")) as p:
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            if p.returncode:
                raise RuntimeError(cmd)
        tmp.seek(0)
        record = json.load(tmp)
    key = w,h,depth,("fork" if name=="retained" else name),r
    if hashes.setdefault(key,record["sha256"]) != record["sha256"]:
        raise ValueError((case,route,"different mask"))
    record.update(case=case, route=route, repeat=repeat, rss=usage.ru_maxrss)
    print(json.dumps(record,separators=(",",":")),file=stream,flush=True)


def routes(name):
    if name in ("fork","retained","erode"):
        return ["byte","packed"]
    return ["byte","packed","threshold","blocked"]


# Check early disposal and cancellation independently of timing.
controls = [(w,17,19,3,"open",3) for w in (1,63,64,65,1023,1024,1025)]
controls += [(1,1,1,1,"dilate",1),(129,1,9,3,"erode",2),(65,23,19,3,"retained",3),
             (65,23,19,3,"fork",3),(1025,257,32,1,"close",5),(257,127,83,3,"close",5)]
with (out/"checks.jsonl").open("x") as stream:
    for case in controls:
        for route in routes(case[4]):
            run(case,route,0,0,stream)
        print("checked",case,flush=True)

cases = [(1024,1024,32,k,op,r) for k in (1,3)
         for op,r in (("dilate",1),("open",3),("close",5),("fork",3),("retained",3))]
cases += [(1025,257,32,k,"open",3) for k in (1,3)]
cases += [(128,128,d,1,"open",3) for d in (16,128,1024)]
cases += [(64,64,32,1,"dilate",1),(1024,1024,32,1,"erode",2)]
with (out/"raw.jsonl").open("x") as stream:
    for repeat in range(4):
        for i,case in enumerate(cases):
            order = routes(case[4])
            pos = (repeat+i)%len(order)
            for route in order[pos:]+order[:pos]:
                run(case,route,repeat,8,stream)
            print(repeat,case,flush=True)

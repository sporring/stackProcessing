# SPDX-License-Identifier: MPL-2.0
"""Build a benchmark-only binding; never install it into StackProcessing."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def build_binding(source, work):
    wrapper = work.parent / "wrapper"
    wrapper.mkdir()
    shutil.copy(source / "ChunkProcessing.csproj", wrapper)
    shutil.copy(Path(__file__).with_name("WindowProbe.cs"), wrapper)
    # Instrument ONLY input tables with a single Pin/Free scope. Do not pack
    # destinations, in-place FFTs, or keypoint tables sharing a pin counter.
    for path in source.glob("*.cs"):
        code = path.read_text()
        if path.name in ("Native.cs", "Median.cs", "Planes.cs", "Spatial.cs"):
            expected = 2 if path.name == "Native.cs" else 1
            release = "while (pinned > 0) pins[--pinned].Free();"
            for pattern in ("int pinned = 0;", "ref pinned);", release):
                if code.count(pattern) != expected:
                    raise ValueError(f"Review binding changes in {path} before running")
            code = code.replace("int pinned = 0;", "int pinned = 0; byte[]? slab = null;")
            code = code.replace("ref pinned);", "ref pinned, ref slab);")
            code = code.replace(release, release + "\n            ReturnSlab(slab);")
        (wrapper / path.name).write_text(code)
    subprocess.run(["dotnet", "build", str(wrapper), "-c", "Release", "-o", str(work),
                    "--disable-build-servers", "-p:NuGetAudit=false", "-v:q"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Release directory with StackProcessing.Core and native FFI")
    parser.add_argument("output", type=Path)
    parser.add_argument("--binding", type=Path, default=Path("../ChunkProcessing/bindings/dotnet"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) / "bin"
        build_binding(args.binding, work)
        for path in args.release.iterdir():
            if path.name != "ChunkProcessing.dll" and path.suffix in (".dll", ".so", ".dylib"):
                shutil.copy(path, work)
        subprocess.run(["dotnet", "fsi", "--optimize+", f"--lib:{work}", "--exec",
                        str(Path(__file__).with_name("WindowProbe.fsx")), str(args.output)], check=True)


if __name__ == "__main__":
    main()

// SPDX-License-Identifier: MPL-2.0
// Adapted from ChunkProcessing reference/stackprocessing/TiffSeries.fs (4811834).
// Host-side reference for a new series on a local filesystem.
// The parent must be trusted, stable and already exist.
module internal TiffSeries

open System
open System.ComponentModel
open System.IO
open System.Runtime.InteropServices
open System.Threading

// Directory.CreateDirectory succeeds for existing directories. The owner
// must establish exclusive creation before taking cleanup responsibility.
[<DllImport("libc", SetLastError=true)>]
extern int private mkdir(string path, uint32 mode)

[<DllImport("kernel32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)>]
extern bool private CreateDirectoryW(string path, nativeint attributes)

[<DllImport("libc", SetLastError=true)>]
extern int private renamex_np(string source, string destination, uint32 flags)

[<DllImport("libc", SetLastError=true)>]
extern int private renameat2(int sourceFd, string source, int destinationFd, string destination, uint32 flags)

[<DllImport("kernel32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)>]
extern bool private MoveFileExW(string source, string destination, uint32 flags)

let private failed operation path =
    let cause = Win32Exception(Marshal.GetLastPInvokeError())
    raise (IOException($"{operation} '{path}': {cause.Message}", cause))

let private createPrivate path =
    if OperatingSystem.IsWindows() then
        // Inherit the private parent's ACL.
        if not (CreateDirectoryW(path, 0n)) then failed "Create" path
    elif OperatingSystem.IsMacOS() || OperatingSystem.IsLinux() then
        if mkdir(path, 0o700u) <> 0 then failed "Create" path
    else
        raise (PlatformNotSupportedException("Exclusive directory creation unavailable"))

// A prior existence check cannot protect against a competing publisher.
// Fail closed when the platform or filesystem lacks the no-replace operation.
let private install source destination =
    if OperatingSystem.IsMacOS() then
        let renameExcl = 4u
        if renamex_np(source, destination, renameExcl) <> 0 then failed "Publish" destination
    elif OperatingSystem.IsLinux() then
        let atFdcwd, renameNoReplace = -100, 1u
        if renameat2(atFdcwd, source, atFdcwd, destination, renameNoReplace) <> 0 then
            failed "Publish" destination
    elif OperatingSystem.IsWindows() then
        if not (MoveFileExW(source, destination, 0u)) then failed "Publish" destination
    else
        raise (PlatformNotSupportedException("Exclusive directory rename unavailable"))

/// writeAll must finish every TIFF, verify the expected series and join
/// every worker before returning or propagating an error. Publish once.
let publish (destination: string) (token: CancellationToken) (writeAll: string -> unit) =
    token.ThrowIfCancellationRequested()
    let target = Path.TrimEndingDirectorySeparator(Path.GetFullPath(destination))
    if Path.Exists(target) then raise (IOException($"Destination already exists: {target}"))
    let stage = Path.Combine(Path.GetDirectoryName(target), $".cp-series-{Guid.NewGuid():N}")
    createPrivate stage
    try
        writeAll stage
        token.ThrowIfCancellationRequested()
        if Directory.EnumerateFiles(stage) |> Seq.isEmpty then
            raise (IOException("Refusing to publish an empty TIFF series"))
        token.ThrowIfCancellationRequested()
        install stage target
    with error ->
        try Directory.Delete(stage, true)
        with cleanup -> raise (AggregateException(error, cleanup))
        reraise()

// SPDX-License-Identifier: MPL-2.0
using System;
using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using ChunkProcessing;

if (args.Length != 3)
    throw new ArgumentException("Expected native library path, operation and width.");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var library = NativeLibrary.Load(Path.GetFullPath(args[0]));
NativeLibrary.SetDllImportResolver(typeof(Native).Assembly,
    (name, _, _) => name == "chunkprocessing_ffi" ? library : IntPtr.Zero);
if (!Native.IsAvailable) throw new InvalidOperationException("Native ABI mismatch");

const int depth = 32;
string op = args[1];
bool sobel = op == "sobel";
bool signed = op.EndsWith("i64", StringComparison.Ordinal);
bool min = op.StartsWith("min", StringComparison.Ordinal);
int n = int.Parse(args[2]);
int area = checked(n * n);
int bytes = checked(area * (sobel ? 4 : 8));
var shape = new Shape3(depth, (ulong)n, (ulong)n);
var inputs = new Plane[depth];
var outputs = new byte[depth][];
var pool = ArrayPool<byte>.Shared;
int rented = 0, returned = 0;

byte[] Rent()
{
    var a = pool.Rent(bytes);
    rented++;
    return a;
}

// Small integers make every Sobel intermediate exact before sqrt.
// Integer samples exercise both limits, including adjacent values beyond 2^53.
ulong Sample(int i)
{
    uint h = unchecked((uint)i * 2654435761u);
    h ^= h >> 16;
    if (sobel) return (h & 63);
    ulong delta = h & 1023;
    if (signed) return (h & 1024) == 0 ? (1UL << 63) + delta : (ulong)long.MaxValue - delta;
    return (h & 1024) == 0 ? delta : ulong.MaxValue - delta;
}

void Apply(int z)
{
    int first = Math.Max(0, z - 1);
    var planes = inputs.AsSpan(first, Math.Min(depth, z + 2) - first);
    var dst = outputs[z].AsSpan(0, bytes);
    ulong w = (ulong)n, k = (ulong)z;
    switch (op)
    {
        case "min-i64": Native.MinimumPlaneInto(depth, w, w, k, planes, MemoryMarshal.Cast<byte, long>(dst)); break;
        case "max-i64": Native.MaximumPlaneInto(depth, w, w, k, planes, MemoryMarshal.Cast<byte, long>(dst)); break;
        case "min-u64": Native.MinimumPlaneInto(depth, w, w, k, planes, MemoryMarshal.Cast<byte, ulong>(dst)); break;
        case "max-u64": Native.MaximumPlaneInto(depth, w, w, k, planes, MemoryMarshal.Cast<byte, ulong>(dst)); break;
        case "sobel": Native.SobelMagnitudePlaneInto(shape, k, planes, MemoryMarshal.Cast<byte, float>(dst)); break;
        default: throw new ArgumentException(op);
    }
}

// Clipped extrema have the same support as reflected extrema. For Sobel,
// omitting out-of-bounds terms is equivalent to multiplying by exterior zero.
byte[] Reference()
{
    var result = new byte[checked(depth * bytes)];
    var floats = MemoryMarshal.Cast<byte, float>(result.AsSpan());
    var words = MemoryMarshal.Cast<byte, ulong>(result.AsSpan());
    ulong order = signed ? 1UL << 63 : 0;
    for (int z = 0; z < depth; ++z)
    for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x)
    {
        ulong best = min ? ulong.MaxValue : 0;
        int gx = 0, gy = 0, gz = 0;
        for (int k = Math.Max(-1, -z); k <= Math.Min(1, depth - z - 1); ++k)
        for (int j = Math.Max(-1, -y); j <= Math.Min(1, n - y - 1); ++j)
        for (int i = Math.Max(-1, -x); i <= Math.Min(1, n - x - 1); ++i)
        {
            ulong value = Sample((z + k) * area + (y + j) * n + x + i);
            if (sobel)
            {
                int v = (int)value - 32;
                int a = i == 0 ? 2 : 1, b = j == 0 ? 2 : 1, c = k == 0 ? 2 : 1;
                gx += i * b * c * v;
                gy += j * a * c * v;
                gz += k * a * b * v;
            }
            else best = min ? Math.Min(best, value ^ order) : Math.Max(best, value ^ order);
        }
        int p = z * area + y * n + x;
        if (sobel) floats[p] = MathF.Sqrt(gx * gx + gy * gy + gz * gz) / 16;
        else words[p] = best ^ order;
    }
    return result;
}

try
{
    for (int z = 0; z < depth; ++z)
    {
        inputs[z] = new Plane((ulong)z, Rent(), bytes);
        outputs[z] = Rent();
        var src = inputs[z].Storage.AsSpan(0, bytes);
        for (int i = 0; i < area; ++i)
        {
            ulong v = Sample(z * area + i);
            if (sobel) MemoryMarshal.Cast<byte, float>(src)[i] = (int)v - 32;
            else MemoryMarshal.Cast<byte, ulong>(src)[i] = v;
        }
    }
    var expected = Reference();
    for (int repeat = 0; repeat <= 5; ++repeat)
    {
        foreach (var dst in outputs) dst.AsSpan(0, bytes).Fill(0xa5);
        var start = Stopwatch.GetTimestamp();
        for (int z = 0; z < depth; ++z) Apply(z);
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        for (int z = 0; z < depth; ++z)
            if (!outputs[z].AsSpan(0, bytes).SequenceEqual(expected.AsSpan(z * bytes, bytes)))
                throw new InvalidOperationException($"Mismatch: {op}, {n}, z={z}");
        Console.WriteLine($"{op},{n},{repeat},{ms:F6}");
    }
}
finally
{
    foreach (var p in inputs)
        if (p.Storage != null) { pool.Return(p.Storage); returned++; }
    foreach (var a in outputs)
        if (a != null) { pool.Return(a); returned++; }
}
if (rented != 2 * depth || returned != rented) throw new InvalidOperationException("Unbalanced rentals");

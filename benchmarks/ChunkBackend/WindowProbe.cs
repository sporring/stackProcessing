// SPDX-License-Identifier: MPL-2.0
// Compiled only in a temporary copy of the .NET binding by window_probe.py.
using System;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Threading;

namespace ChunkProcessing;

public static unsafe partial class Native
{
    /// <summary>Pack multi-plane inputs instead of borrowing them.</summary>
    public static bool PackWindows;
    /// <summary>Record slab traffic only during untimed verification.</summary>
    public static bool CountCopies;
    /// <summary>Total active bytes copied.</summary>
    public static long CopiedBytes;
    /// <summary>Number of rented slabs.</summary>
    public static long Rentals;
    /// <summary>Number of returned slabs.</summary>
    public static long Returns;

    private static void Pin(ReadOnlySpan<Plane> planes, int elementSize, PlaneDescriptor* table,
        Span<GCHandle> pins, ref int pinned, ref byte[]? slab)
    {
        if (!PackWindows || planes.Length <= 1)
        {
            Pin(planes, elementSize, table, pins, ref pinned);
            return;
        }
        int size = planes[0].ByteLength;
        int bytes = checked(size * planes.Length);
        slab = ArrayPool<byte>.Shared.Rent(bytes);
        if (CountCopies)
        {
            Interlocked.Add(ref CopiedBytes, bytes);
            Interlocked.Increment(ref Rentals);
        }
        pins[0] = GCHandle.Alloc(slab, GCHandleType.Pinned);
        pinned = 1;
        var first = pins[0].AddrOfPinnedObject();
        for (int i = 0; i < planes.Length; ++i)
        {
            ref readonly Plane p = ref planes[i];
            if (p.ByteLength != size || size % elementSize != 0)
                throw new ArgumentException("Expected equally sized planes.");
            p.Storage.AsSpan(0, size).CopyTo(slab.AsSpan(i * size, size));
            table[i] = new PlaneDescriptor {
                Data = first + i * size, Length = (ulong)(size / elementSize), Z = p.Z
            };
        }
    }

    private static void ReturnSlab(byte[]? slab)
    {
        if (slab == null) return;
        ArrayPool<byte>.Shared.Return(slab);
        if (CountCopies) Interlocked.Increment(ref Returns);
    }
}

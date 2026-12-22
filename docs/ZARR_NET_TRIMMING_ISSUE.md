# Zarr v3 group parsing fails in trimmed .NET 10 apps

Zarr.NET 0.5.0 ([4375831](https://github.com/sporring/Zarr.NET/tree/4375831314a1adc2ee6c0de04f0a4ca85786440c))
fails to open a valid OME-Zarr group when JSON reflection is disabled.
Reproduced on macOS ARM64 without native libraries or trimming.

In a .NET 10 console app referencing Zarr.NET, run this with
`dotnet run -p:JsonSerializerIsReflectionEnabledByDefault=false`:

```csharp
using ZarrNET;

var json = """{"zarr_format":3,"node_type":"group","attributes":{}}"""u8.ToArray();
Console.WriteLine(ZarrJsonDocument.Parse(json).NodeType);
```

**Expected:** prints `group`, as it does with reflection enabled.

**Actual:** [ZarrJsonDocument.cs:66](https://github.com/sporring/Zarr.NET/blob/4375831314a1adc2ee6c0de04f0a4ca85786440c/ZarrJsonDocument.cs#L66)
throws `InvalidOperationException: Reflection-based serialization has been disabled for this application.`

**Suggested fix:** Use source-generated `JsonTypeInfo` for both parse overloads,
preserving existing parser options. Test with reflection disabled.

**Verified workaround:** Publish untrimmed or use
`-p:JsonSerializerIsReflectionEnabledByDefault=true` with clean build and publish directories.

# Zarr v3 metadata parsing fails when JSON reflection is disabled (.NET 10 trimming)

Opening a valid Zarr v3 group throws before any pixel data is read when
`System.Text.Json` reflection is disabled. This blocks the default
self-contained, partially trimmed StackProcessing deployment for Zarr.
The failure reproduces with Zarr.NET alone, without trimming or native libraries.

**Tested:** [sporring/Zarr.NET at 4375831](https://github.com/sporring/Zarr.NET/tree/4375831314a1adc2ee6c0de04f0a4ca85786440c)
(project version 0.5.0), .NET SDK 10.0.203, runtime 10.0.7, macOS 26.7.4 ARM64.

## Minimal reproduction

From the parent of the Zarr.NET checkout, create a sibling console app:

```sh
dotnet new console -f net10.0 -o Repro
dotnet add Repro/Repro.csproj reference Zarr.NET/Zarr.NET.csproj
```

Use this `Repro/Program.cs`:

```csharp
using System;
using ZarrNET;

var json = """{"zarr_format":3,"node_type":"group","attributes":{}}"""u8.ToArray();
Console.WriteLine(ZarrJsonDocument.Parse(json).NodeType);
```

```sh
dotnet build Repro/Repro.csproj -c Release -p:GeneratePackageOnBuild=false
dotnet Repro/bin/Release/net10.0/Repro.dll
dotnet build Repro/Repro.csproj -c Release -p:GeneratePackageOnBuild=false \
  -p:JsonSerializerIsReflectionEnabledByDefault=false
dotnet Repro/bin/Release/net10.0/Repro.dll
```

**Expected:** both executions print `group`.

**Actual:** the control prints `group`. The second execution throws:

```text
System.InvalidOperationException: Reflection-based serialization has been disabled for this application.
Either use the source generator APIs or explicitly configure the 'JsonSerializerOptions.TypeInfoResolver' property.
   at System.Text.Json.JsonSerializer.Deserialize[TValue](ReadOnlySpan`1 utf8Json, JsonSerializerOptions options)
   at ZarrNET.ZarrJsonDocument.Parse(Byte[] utf8Json) in ZarrJsonDocument.cs:line 66
```

In a real OME-Zarr read, the path is `OmeZarrReader.OpenAsync` ->
`ZarrGroup.OpenRootAsync` -> [ReadZarrJsonFromStoreAsync](https://github.com/sporring/Zarr.NET/blob/4375831314a1adc2ee6c0de04f0a4ca85786440c/ZarrGroup.cs#L226)
-> [ZarrJsonDocument.Parse](https://github.com/sporring/Zarr.NET/blob/4375831314a1adc2ee6c0de04f0a4ca85786440c/ZarrJsonDocument.cs#L66).

## Suggested fix

Use source-generated `JsonTypeInfo` for the metadata types and pass it
explicitly to the serializer. Preserve both public parse overloads and
the existing case-insensitive property handling, comment skipping,
trailing commas and raw attributes. Avoid a global reflection switch.

Only the v3 group read above is confirmed failing. Audit the other
reflection-dependent calls in `OmeAttributesParser.cs`, `ZarrV2Document.cs`,
`CodecFactory.cs` and `OmeZarrWriter.cs`. In particular, the writer passes
an `object` to `SerializeToUtf8Bytes`; its runtime types must be covered,
or the writer can emit metadata with `Utf8JsonWriter`.

## Acceptance checks

- With JSON reflection explicitly disabled, parse group and array documents
  from strings and UTF-8 bytes. Retain the current parsing options and
  malformed-input errors.
- Publish a clean .NET 10 consumer with `--self-contained true
  -p:PublishTrimmed=true -p:TrimMode=partial` and no reflection override.
  Open an OME-Zarr v3 group, read and write a compressed array, reopen it,
  and compare metadata and pixel values with an untrimmed control.
- Run the existing Zarr.NET suite and repeat StackProcessing's
  `tests/StorageInterop/check.py` against the trimmed StorageInterop DLL.
  The original failure occurs in the first Zarr case, `limited`.

**Verified workaround:** use an untrimmed app, or set
`-p:JsonSerializerIsReflectionEnabledByDefault=true` when publishing with
fresh intermediate and output directories. Both passed the full consumer
storage suite. An incremental publish reused a previously linked
`System.Text.Json.dll` and still failed despite the changed runtime setting.

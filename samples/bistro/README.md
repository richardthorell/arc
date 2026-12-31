# ARC Bistro

ARC's permanent Windows x64 Vulkan sample uses the original Amazon Lumberyard
Bistro v5.2 exterior and detailed wine interior. Progress and outstanding
acceptance evidence are tracked in [#1275](https://github.com/richardthorell/arc/issues/1275).

## Source assets

Install Git LFS before checkout, then run from the repository root:

```powershell
git lfs pull --include="samples/bistro/Content/Source/**"
py -3 samples/bistro/tools/assets.py
```

The manifest pins 641 original files totaling 1,677,299,229 bytes. Original FBX,
DDS, TGA and HDR files are kept once under `Content/Source/Bistro`. Imported
materials, assembly and collision are authored separately. The redundant
interior without wine is intentionally omitted. See [attribution](ThirdParty/ATTRIBUTION.md).

If LFS hosting is unavailable, the same exact source set can be restored from
NVIDIA's original archive; this verifies the archive and every extracted file:

```powershell
py -3 samples/bistro/tools/assets.py --acquire
# Or reuse a previously downloaded archive:
py -3 samples/bistro/tools/assets.py --acquire --archive path/to/Bistro_v5_2.zip
```

This fallback does not replace or modify the pinned assets. Archives, imported
caches, cooked artifacts and build output are not committed.

## Import contract

The sample is a normal `Bistro.arcproject` based on ARC's C++ project template.
It uses the standard FBX importer, asset GUIDs, scene components and packaged
runtime entrypoint. Reimport retains original source files and authored material
overrides. Source metadata requests `geometryArtifacts: "conventional"`, which
cooks full-detail indexed geometry without unused virtual-geometry or GI data.
Other projects retain their default `"all"` artifact policy.

`arc-scene-inspect <source.fbx> <project-root> <report.json>` produces a read-only
inventory of source identities, hierarchy, instance counts, bounds and material
references through the same importer used by the editor and cooker. It creates
no materials, textures or import caches beside the source.

Build the normal editor preset and the inspection/cook tools, then assemble or
reimport the sample from the repository root:

```powershell
cmake --preset editor-vulkan
cmake --build out/build/editor-vulkan --config RelWithDebInfo --target arc-scene-inspect arc-cook --parallel
py -3 samples/bistro/tools/prepare.py --inspector out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-scene-inspect.exe
$env:ARC_SLANGC_EXECUTABLE = (Resolve-Path out/toolchains/slang/2026.14.1/windows-amd64/bin/slangc.exe)
out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-cook.exe cook --project samples/bistro --output samples/bistro/Build/Cooked --json
```

`run_editor.py` provisions that pinned Slang compiler when necessary. Other
build generators may place executables directly in `tools/asset_cooker`.

The committed startup scene is editable normally. Reimport adds new source
nodes by deterministic identity and retains existing entities, material files,
material bindings and transforms. Source deletions require explicit review;
reimport does not delete an authored entity. Alignment and future doorway
adjustments belong in [Assembly.json](Authoring/Assembly.json), never the FBX.
For existing entities, editor-authored values take precedence over regenerated
defaults. No doorway adjustments have been approved by visual traversal yet.

The source inventory reconciles to the original binary FBX polygon arrays:

| Source | Triangles | Material sections | Indexed vertices |
| --- | ---: | ---: | ---: |
| Exterior | 2,832,120 | 1,591 | 2,957,567 |
| Wine interior | 1,320,323 | 2,289 | 1,075,346 |
| Combined | 4,152,443 | 3,880 | 4,032,913 |

The supplied README's wine-interior count is 26,632 triangles lower than the
actual v5.2 file. ARC retains the entire file. Its changelog records replacement
of the wine interior in v5.2. These FBX exports already expand their repeated
geometry into separate geometry objects; importing adds no further triangle
copies. Explicit FBX instances in the small regression fixtures share meshes.

Cooker version 8 emits `ARC_MESH_3`, retaining stable source identities and legacy
instance-name aliases. Re-cook existing content; runtime decoding still accepts
`ARC_MESH_2`. The conventional-only pair occupies 308,629,992 bytes in the cache.

The source's `_Specular` maps contain AO in red, roughness in green and metallic
in blue; its normal maps use the DirectX convention. Falcor-specific exposure
and nested-glass settings in the original `.pyscene` files are reference data,
not ARC executable scene scripts.

## Validation

Use the committed source manifest to verify checkout integrity. Full rendering,
walking, packaging and performance evidence will be recorded with the completed
sample; successful source acquisition or compilation alone is not visual acceptance.

The initial imported materials retain base color assignments only. Reviewed
packed maps, normals, transparency and lighting are the next delivery group.
Current source/geometry evidence: all 641 files verified after an independent
GitHub LFS checkout; complete FBX imports have no diagnostics; the conventional
pair cooks as exactly two mesh artifacts. The small `arc-conventional-mesh-cook`
test verifies deterministic cooking, unchanged source files, and preservation
of the default virtual-geometry/GI artifact policy for other projects.

# Cookies and Type C IES acceptance (#916)

ARC evaluates light shaping after intensity-unit conversion and color temperature.
Deferred, conventional forward and compiled Material ABI forward use the same
projection source, `assets/shaders/include/arc_light_shaping.shared`.

## Authored contract

| Light | Cookie | IES |
| --- | --- | --- |
| Directional | Tiled 2D projection, anchored at the entity position; Cookie Size is its square extent in metres | Unsupported |
| Spot | Perspective 2D projection through the outer cone | Oriented Type C distribution |
| Point | 2D projection unsupported, diagnosed and left unmasked | Oriented Type C distribution |
| Rectangle/disk | Unsupported | Unsupported |

The transform's local -Z is the emission axis and +X fixes the orientation around
that axis. Cookie U increases along +X and V decreases along +Y. Cookie RGB is
sampled in linear space (sRGB textures are decoded by the sampler); alpha is
ignored. RGB is clamped to [0,1]. Unassigned masks multiply radiance by one.

IES values are normalized by peak candela, with their original peak and declared
lumens retained in the artifact. The angular table multiplies the light's nominal
intensity. In particular, lumens specify flux **before** shaping; ARC does not
renormalize the shaped distribution to preserve total flux. Exposure is never
baked into the table. Editor and packaged runtime call the same conversion.

Type C axial, quadrant, 0–180-degree, 90–270-degree and full-rotation horizontal
coverage are supported. Unmeasured vertical hemispheres are dark. Type A/B and
external/embedded TILT corrections are rejected by the executable path rather
than projected as Type C.

## Resource and compatibility contract

- Authored GUID references enter the scene dependency manifest as required assets.
  The cooker emits a versioned `.arcies` representation; packaged hosts load it
  through the integrity-verified catalog without consulting source files.
- Scene components retain GUIDs and transient renderer-generation handles.
  Reloads retire old texture ownership and rebind the new generation. Point and
  spot cooked component decoders preserve authored photometric settings.
- Vulkan caches a linear RGBA16F texture array: 256-square layers, or 64-square on
  Low. A compute copy handles regular/compressed source images; atlas mipmaps are
  filtered from the base layer even when source assets have no mip chain.
- The array uses ordinary descriptors and requires no bindless-texture feature.
  Missing/stale handles and unsupported point cookies have explicit diagnostics.
  Resource replacement happens after in-flight readers retire.
- Material pass contract **7**, code generation **13**: recook compiled materials.
  Forward punctual BRDF evaluation now matches deferred's diffuse energy split
  and multiscatter compensation. Previously, even an unshaped light differed.
- Editor capture JSON includes `lightShaping` counts, resident layer count,
  backend diagnostics and `assetDiagnostic`. Failed authored asset resolution is
  also reported in the editor lighting log.

## Regression commands

Build `arc_render_tests`, `arc_scene_tests`, `arc_project_tests`,
`arc_render_tools_tests`, `arc_render_vulkan_tests`, `arc_editor_host_tests` and
`arc-cook` with the `editor-vulkan` preset. Set `ARC_SLANGC_EXECUTABLE` to the pinned
Slang compiler and `VK_LAYER_VALIDATE_SYNC=1` for native capture tests.

- Native `[shaping]` tests compare deferred/compiled-forward HDR pixels, white and
  black cookies, rotated patterns, replacement and destroyed/reused handles,
  oriented point/spot IES distributions, and unsupported point cookies.
- CPU tests cover normalization, angular symmetry/hemispheres, malformed profiles,
  resource identity, scene hydration and cooked component restoration.
- The packaged-catalog test compares loaded GPU data to the editor conversion
  with no IES source file present.
- `ctest --test-dir out/build/editor-vulkan -C RelWithDebInfo -R arc-light-shaping-cook`
  exercises the actual cooker, required dependencies, packaging, verification,
  unsupported photometry and missing-source failure.
- Compile and SPIR-V-validate every built-in shader variant. Run the inspector
  tests and TypeScript check when changing authoring controls.

These focused 64-square GPU specimens do not establish 1440p performance or the
interior/courtyard visual gate. The maintained golden-image matrix remains tracked
by #1087; sky/environment calibration remains separate under #1002.

## Validation record (2026-12-30)

On Windows with the RTX 5070 Ti, all 28 Vulkan tests passed (5,779,674 assertions)
with synchronization validation enabled and zero validation errors. Shaping
coverage includes Low and Medium tiers, combined sRGB cookie/linear IES masks,
oriented distributions, replacement, and missing/stale resources.

The renderer (260 cases), scene (163), project (184), material tools (82), and
asset (157) suites passed. The two focused editor-host tests passed 43 assertions
covering assignment, generation reuse/retirement, scene references and reload.
The actual cook/package/verify regression passed, including Type B and missing
source rejection. All 59 built-in shaders compiled and passed SPIR-V validation;
the 15 inspector tests, TypeScript and formatting checks passed.

The Windows packaged presenter compiled. Android shares the same resource loader
and hydration contract, but no Android device rendering was exercised locally.

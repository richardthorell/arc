# Area-light acceptance (#917)

Rectangle and disk lights use one LTC integration implementation in
`assets/shaders/include/arc_area_ltc.shared`. Clustered deferred, generated
Material ABI forward and terrain forward consume that source. The cooker/editor
embed it into generated Slang, so installed tools need no source-tree include path.

The lookup is the pinned 64 x 64 GGX numerical fit from
[Heitz, Dupuy, Hill and Neubelt's reference implementation](https://github.com/selfshadow/ltc_code/tree/31e5e96b54f98f33098f8503003119ba2231a1c6).
See `third_party/ltc` for attribution, license and a hash-checked import command.
It replaces the analytic placeholder, which did not narrow the highlight with
roughness at normal incidence. No new runtime library is required.

## Rendering contract

- Emitter intensity uses the existing scene-linear luminance contract. Nit values
  pass through; lumens divide by emitting area, pi and the number of emitting sides.
  This change does not resolve the separate global sky/exposure calibration #1002.
- Diffuse integrates the normalized clamped cosine. The specular fit combines
  independent magnitude and Fresnel-weighted magnitude coefficients. No extra pi
  factor or point-light inverse-square attenuation is applied after integration.
- Rectangle boundaries are exact. Disks use an inscribed 32-sided polygon (about
  0.64% smaller area); diameter is `width`, matching the light packing contract.
- Clip against both the receiver hemisphere and the transformed cosine horizon.
  Emitters entirely below the receiver contribute zero, including two-sided ones.
  A receiver exactly on the emitter plane uses a finite zero-contribution boundary.
- One-sided emitters cull their back side; two-sided emitters retain both sides.
- Conventional area shadows remain explicitly unsupported/unshadowed. The local
  punctual shadow atlas is not an area-shadow approximation. The packed
  `area_shadow_representation` remains the integration boundary for future VSM
  source-shape support. Low quality retains its named point-light fallback.
- Material pass contract **7**, code generation **13** (including light shaping): rebuild cooked material
  programs. Generated forward descriptors now include the LTC buffer at set 2,
  binding 16, on devices both with and without virtual-shadow sampling.

## Regression specimens

The `[ltc]` native tests in `vulkan_render_capture_tests.cpp` use fixed 64 x 64
surfaces, manual exposure, no temporal jitter, no ambient lighting, actual HDR
readbacks and Vulkan validation. Pinned Slang is required for compiled forward.

- 84 configurations compare clustered deferred against compiled forward:
  rectangle/disk, three roughnesses, dielectric/metal, front/back/two-sided,
  size/distance, grazing view, below-surface and horizon-crossing emitters.
- Independent 256 x 256 midpoint quadrature of Lambert + GGX checks radiance at
  two roughnesses for both shapes, without consulting the LTC table.
- Image moments verify horizontal/vertical rectangle highlights, radial disk
  symmetry, roughness broadening, size response and distance falloff.
- Captured compiled-material draw counts prove execution of the intended path.
  A plausible image produced by a fallback cannot satisfy that assertion.
- With no environment asset, deferred lighting leaves its environment-texture
  presence flag false. The zero-contribution specimens catch the previous white
  fallback texture being sampled as unintended IBL.
- Creating opaque and transparent forward materials in one frame keeps descriptors
  valid through the scene-color snapshot. Camera changes update the next frame's
  uniforms without rewriting sets already bound by recorded commands.

Tolerances are explicit in the tests and are not updated by runs: half-float
storage and LTC fitting are approximations. No golden images are created or
approved by these tests. This completes the area-light integration acceptance;
the full Materials Baseline golden matrix remains in #1087.

```powershell
$env:ARC_SLANGC_EXECUTABLE = '<pinned Slang 2026.14.1>/bin/slangc.exe'
$env:VK_LAYER_VALIDATE_SYNC = '1'
cmake --build --preset editor-vulkan --target arc_render_vulkan_tests --parallel 1
ctest --test-dir out/build/editor-vulkan -C RelWithDebInfo -R '^Vulkan LTC' --output-on-failure
```

These are correctness checks, not 1440p/60 performance acceptance. In particular,
the polygon integration cost and the existing serialized shared-buffer lifetime
must be measured in separate capture-free performance runs.

## Validation record — 2026-12-29

Windows / RTX 5070 Ti / Vulkan 1.4, RelWithDebInfo, Slang 2026.14.1:

- Native editor host and affected renderer/test targets built successfully.
- All **26 Vulkan tests** passed (4,586,682 assertions), including the four new
  LTC specimens; zero skips and zero Vulkan validation errors with
  `VK_LAYER_VALIDATE_SYNC=1`. Validation reports existing unused vertex-output
  interface warnings, which are not errors.
- All **258 renderer tests** (242,181 assertions) and **82 render-tools tests**
  (1,020 assertions) passed.
- All **58 built-in shader variants** compiled and passed SPIR-V validation;
  the checked-in generated header matched the compiler output.
- Materials Baseline structural validation passed all **13 assignments**.
- Runtime package manifest tests passed, including required LTC license
  inclusion and detection of a changed notice. Dependency and changed native
  C++ formatting checks passed.

No live editor review, manually approved golden images, lower-end device run,
or 1440p performance acceptance is claimed by this record.

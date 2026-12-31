# Physical lighting calibration

This is the quantitative prerequisite for #1002. Native captures verify the
photometric input/output contract and record the existing analytic sky and
follow-sky mismatch. Passing these tests does **not** complete sky/IBL calibration
or the reviewed interior/courtyard reference matrix in #1087.

## Scene-linear units

ARC uses linear Rec.709/sRGB primaries with photometric RGB magnitudes. Scene
luminance is `0.2126 R + 0.7152 G + 0.0722 B`, in cd/m² (nits). A neutral RGB value
of 100 therefore represents 100 nits. This is a photometric convention, not a
claim of spectral radiometric simulation.

Directional lights specify normal-incidence illuminance in lux. Point/spot
lights use candela after conversion from authored lumens; inverse-square
attenuation converts that intensity to receiver illuminance. Area emitters use
nits. Colored light values multiply the nominal white intensity without an
additional luminance normalization. These conventions agree with the
[Khronos punctual-light contract](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md).

Material emission is linear RGB output: color × decoded texture × strength.
White color and a white texture at strength 1 emit 1 nit; saturated blue at the
same strength has 0.0722 nit luminance. No automatic color normalization or
exposure compensation is applied to emission. Existing authored values and
parameter names are preserved. Standard Lit's inspector help explains these
units; strength remains unbounded by a cosmetic 0–1 slider. Emission diagnostic
views bypass photographic exposure and are not a luminance comparison to Lit.

HDRI texels are scene-linear RGB. Their absolute luminance is only meaningful
when the source is calibrated; `radiance_intensity` is the authored conversion
or multiplier. Constant and HDRI backgrounds do not receive procedural sun,
moon, stars, clouds, or the physical atmosphere's exposure multiplier.
The inspector exposes night-sky/cloud controls only for Physical Atmosphere;
switching sources preserves those settings for a later return to that source.

## HDR storage and diagnostics

The Vulkan path selects RGBA32F for scene color, G-buffer emission, the forward
scene-color copy, temporal color history and sharpening when the adapter supports
all required operations. The capability check includes color attachment, blend,
sampled image, linear filtering, storage image and transfer source/destination
support, following [Vulkan format feature queries](https://docs.vulkan.org/spec/latest/chapters/formats.html).
Both Low and higher quality tiers preserve this range on capable hardware.
Albedo, normals, material properties and motion retain their existing formats.

This is an unexposed scene-linear representation: capture values remain in nits,
independent of camera EV and temporal history ownership. There is no hidden
pre-exposure multiplier and no silent half-float conversion in capture. Generated
material outputs remain float4 with the existing ABI; framebuffer formats and
compute storage declarations select the actual storage precision together.

Adapters missing any required operation keep the RGBA16F compatibility path.
The startup diagnostic override `force_half_precision_hdr` exercises this same
path on capable devices. Resolved configuration, logging and captures report its 65504 component
limit. This path does not satisfy solar-radiance acceptance, and values above
that limit are not supported. It is not advertised as physically calibrated HDR.

Temporal moments store **log2(1 + luminance_nits)** and its square in RG16F.
Raw squared luminance overflowed half-float above about 256 nits. Color history
itself remains linear. Optional `temporalColor` and `temporalMoments` captures
expose these representations; capture clients must use each image's format.
The editor and packaged graphics checker preserve `rgba32f` raw bytes and also
read existing `rgba16f` references. A diagnostic PNG clamps values to [0,1]; use
raw artifacts for photometric comparison and `color` for the exposed SDR image.

**Cost:** RGBA32F uses 16 bytes per pixel versus 8 for RGBA16F. At native 2560x1440,
each widened image adds 28.125 MiB. Scene color plus emission add 56.25 MiB;
the two temporal histories and two allocated sharpening images add 112.5 MiB;
the forward scene-color copy can add another 28.125 MiB. These figures exclude
alignment and all unchanged resources. Render-graph format estimates now reflect
the wider radiance targets. Bandwidth also increases. This establishes a range
reference for calibration, not a 1440p/60 performance claim. A future pre-exposed
16-bit optimization must preserve these captures within reviewed tolerances,
including bright-to-dark transitions, before replacing this path.

## Exposure and output contract

The reflected-light meter uses ISO 100 and K=12.5:

```text
EV100 = log2(8 × luminance_nits)
exposure_multiplier = 2^(compensation_EV - EV100) / 1.2
output = sRGB(ACES_fitted(scene_linear × exposure_multiplier))
```

The saturation-based exposure convention follows
[Filament's exposure derivation](https://google.github.io/filament/Filament.html#imagingpipeline/physicallybasedcamera/exposure).
It maps the metered luminance to 1/9.6 before tone mapping, not to an assumed
0.18 display value. Doubling luminance adds one EV; adding one compensation EV
doubles exposed RGB. Exposure and output encoding must each happen once.

Automatic metering uses 512 equal log2 bins from -20 to +36 and trims the bottom
0.5% and top 2% of weighted samples. Bin quantization is at most 0.0546875 EV for
an in-range uniform image. Average metering gives each sample weight 1.
Center-weighted metering uses integer weights from 1 to 16 with a smooth radial
falloff; peripheral pixels still contribute. Non-finite HDR samples are ignored.
These are fixed, documented camera policies, not sky-specific brightness hacks.

Manual exposure applies immediately, bounded by the configured EV limits;
adaptation speeds apply only to automatic exposure. Automatic adaptation uses
presentation elapsed time. A camera cut or world change resets the history.

Capture results and editor capture JSON retain settings from the submitted
frame, resolved EV100, multiplier, unclamped metered EV100 and histogram sample
weight. The latter is a weighted count, not the number of full-resolution pixels.
The meter is available in manual mode for comparison without controlling output.

## Temporal exposure contract

The histogram meters current scene-linear color after opaque/transparent lighting
and before temporal reconstruction and sharpening. It must not meter a previous
frame, a temporal blend, or sharpened presentation color. The resolved exposure
is available to both the temporal mask and output transform in the same frame;
automatic adaptation advances only once per presentation. Histogram and resolve
have separate graph execution/profiling boundaries.

The existing highlight-reactivity heuristic is evaluated in exposed linear RGB:
`clamp((maxRGB * exposure_multiplier - 1) * 0.25 * reactive_response, 0, 1)`.
The shader evaluates it in log space to avoid overflow at extreme radiance.
Thus multiplying radiance by `2^k` and increasing EV100 by `k` preserves history
weight. This is a highlight heuristic, not a replacement for future material or
transparency-specific reactive masks. Temporal color remains raw scene-linear
radiance; changing exposure does not rescale or erase color history.

A manual EV or compensation change affects the mask and output immediately.
Automatic exposure uses the current adapted GPU EV, not the CPU readback or the
previous presentation EV. Camera orientation/projection cuts reset exposure as
well as temporal history, including when position is unchanged. Ordinary view
movement continues to adapt over elapsed presentation time.

Three native `[temporal-exposure]` cases check actual history blending across
radiance scales, metering independence from TAA/sharpening, and exposure reset
on orientation/projection cuts. The blending specimen transitions from a uniform
previous frame to a checkerboard whose neighborhood bounds contain that history.
It checks normalized resolved radiance against fixed expected weights for manual
EV, compensation, automatic EV, partial highlight response and full rejection.
Full-range Medium and forced half-float Low are exercised separately. An
independent graph test checks forward/deferred and TAA/upscale dependencies.
The blending tolerance includes one R8 mask step propagated into color plus
0.0002 normalized float32 error (0.003 for half float). This follows Vulkan's
[float-to-UNORM conversion allowance](https://docs.vulkan.org/spec/latest/chapters/fundamentals.html#fundamentals-fpfixedconv),
not a tolerance regenerated from the rendered image.

## Native acceptance

Build `arc_render_tests`, `arc_render_vulkan_tests` and `arc_editor_host_tests`
with the `editor-vulkan` preset. Set `ARC_SLANGC_EXECUTABLE` to the pinned Slang
compiler and `VK_LAYER_VALIDATE_SYNC=1`. Run:

```powershell
& out/build/editor-vulkan/engine/render-vulkan/tests/RelWithDebInfo/arc_render_vulkan_tests.exe '[calibration]'
```

The suite captures raw scene color, SDR output and the deferred emissive channel.
`CALIBRATION` log records contain mean/peak/center luminance, EV100, meter EV,
multiplier and the exact built-in shader bundle. The suite never rewrites
reference values. Assertions use fixed tolerances against analytical inputs:

- Constant/HDRI fields from 0.000001 through 1,000,000,000 nits on Low/Medium.
  Fixtures extend camera EV limits explicitly; default authoring limits remain unchanged.
- Manual exposure changes and limits, compensation, and exactly one fitted ACES
  and sRGB transform.
- A dim central subject against bright surroundings, average versus center
  metering, adaptation, and world-change reset.
- Unlit emission at strengths 1/100/1000 through deferred and compiled forward;
  the deferred emissive channel is checked independently of final scene color.
- A neutral 18% receiver under 100/10000 lux, compared to the normal-incidence
  Lambert/GGX response in both paths.
- Day/night zenith/horizon, resolved sun disk and follow-sky neutral receiver
  measurements. These last measurements expose the existing mismatch; their
  finiteness checks do not assert that the model is physically calibrated.

The separate 30/60/120 FPS regression now exercises **automatic** adaptation
using a known uniform luminance step. Manual EV is intentionally immediate.

## Measured baseline before the HDR-range change, 2026-12-30

Windows / RTX 5070 Ti, Medium, native 64×64, AA disabled, synchronization
validation enabled. The five calibration cases passed 1,206,638 assertions with
zero validation errors. The full Vulkan suite passed 33 cases / 6,986,314
assertions; the renderer passed 261 cases, material UI 232 tests, and environment
UI 2 tests. TypeScript, formatting/lint and all 59 built-in shader compilation /
SPIR-V checks passed. Shader bundle:
`9a18caff2f11eab8e1a65a922d93bf04b0f96297a9511459ab8ca2918b3c30e8`.

| Specimen | Mean luminance (nit) | Center luminance (nit) | Resolved EV100 |
| --- | ---: | ---: | ---: |
| Day zenith view (includes sun halo) | 3463.41 | 7444.58 | 14.7416 |
| Day horizon view | 4114.38 | 4755.02 | 14.9960 |
| Night zenith, no moon/stars | 68.9802 | 69.4781 | 9.10156 |
| Night horizon, no moon/stars | 61.6328 | 56.9805 | 8.9610 |
| Resolved sun disk | 16413.7 | 16461.2 | 16.9766 |
| Neutral follow-sky receiver, day | 0.0383499 | 0.0383499 | -1.72656 |
| Neutral follow-sky receiver, night | 0.0383499 | 0.0383499 | -1.72656 |
| Neutral receiver, 10000 lux, deferred | 582.706 | 582 | 10 (manual) |
| Neutral receiver, 10000 lux, compiled forward | 582.918 | 582 | 10 (manual) |

The mixed-light specimen (1-nit center, 1000-nit surround) meters EV 10.4114 with
average weighting and 6.75545 with center weighting. Both capture the same HDR
image. Against the daylight sky, blue emission strengths 1/100/1000 produce
center luminances 0.1105/7.2544/72.2344 nits and SDR RGB 0:0:0 / 0:0:1 / 0:0:25.
The emissive channel contains exactly the authored strengths: the shader path
works, but sky/receiver calibration still dominates perceived brightness.

These values are evidence of current behavior, **not approved physical-sky
goldens**. They are retained here for review rather than regenerated by tests.

## Remaining #1002 acceptance

The analytic sky still scales its output by 6000 and keeps a substantial night
floor, while follow-sky ambient still uses tint × 0.28 independently of time.
Deferred and forward IBL remain different and do not consume complete dedicated
irradiance/specular/BRDF products. These are the next implementation targets.

The previous RGBA16F-only path blocked solar disk calibration. At
65000 lux and 0.2666° angular radius, a uniform disk requires roughly 10^9 nits
(`E = pi × L × sin(radius)^2`), beyond the 65504 maximum of the compatibility representation. The new RGBA32F
radiance path removes this storage blocker on capable adapters. It does not
calibrate the analytic sky or justify raising the old sky scalar.

Day/night celestial/cloud transitions, calibrated HDRI assets, sky/receiver IBL
agreement and reviewed reference scenes remain open. These 64×64 captures are
correctness measurements, not 1440p performance acceptance.

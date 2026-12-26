# Experimental ANR frame generation on Metal

## Current result

The ANR `FG-V.B20` addon (as well as legacy `FG-V.B14` kits) is supported via
an **independent native Metal runtime**. It does not load or launch `bin/check`
in a game. Model inference runs on the game's own Metal command buffer.

`hook/anr_metalfx.mm` intercepts the **frame interpolator** D3DMetal creates
for DLSS FG. It is separate from the temporal-upscaling hook:

```text
Game DLSS FG -> D3DMetal -> MetalFX FG encode -> our ANR runtime -> game output
```

- **2x FG (`anr`)**: one intermediate frame (`t=0.5`) per real-frame pair. D3DMetal
  continues to submit commands and present frames with zero presentation hook overhead.
- **3x FG (`anr3x`, V.B20 only)**: two intermediate frames (`t=1/3` and `t=2/3`)
  generated from a single shared pair-encoder pass. `t=1/3` writes to MetalFX's
  output texture; `t=2/3` writes to a per-slot texture and is inserted right after
  `t=1/3` via a lazy `CAMetalDrawable` / `MTL4CommandQueue` (Metal 4) or
  `MTLCommandBuffer` (Metal 3) presentation hook with
  [absolute display times](#anr-3x-display-times).
- **Dynamic resolution & native encodings (V.B20 `fsr4_anr_runtime_v2`)**: serves
  any resolution from `640x360` to `7680x4320` (e.g., `1710x1073`, `1920x1080`,
  `2560x1440`, `3840x2160`) directly in native `srgb8`, `pq10`, or `scrgb16`
  without SDR/PQ10 round-trip conversion.

**Verified here:** V.B20 dynamic replay, reference quality gates (`t=0.5` and `t=0.75`),
real MetalFX objects on Metal 3 and Metal 4 (PQ10, linear HDR, and `1710x1073` native
`srgb8`), x86_64/Rosetta, live `MetalFX <-> ANR 2x <-> ANR 3x` switching, `CAMetalLayer`
3x frame insertion, motion-position checks (`t=0.5`, `t=1/3`, `t=2/3`), UI recomposition,
and interleaved M5 A/B benchmarks.

**Not yet verified:** long gameplay sessions across arbitrary CrossOver titles,
game-specific camera/color conventions, or live 3x frame-pacing smoothness in every
display/VSync configuration. This remains an experimental integration.

## Source of the model and shaders

Release: https://github.com/apex-compute/ANR/releases/tag/FG-V.B14

The downloaded macOS archive matches GitHub's asset SHA-256:

```text
0e2abcadf32bf3588199908dff23765fb7693cf74e6e2f8d5562867a3512dc50
```

Its `NRX1` containers contain:

- `program.json`, including dispatch order, buffer shapes, bindings and uniforms;
- `weights.bin`: 43,520 bytes in the selected Metal program;
- seven native Metal libraries and 21 DXIL shaders used by the full selected
  graph, plus reflection metadata;
- test input pairs and reference images.

The NRX loader was reconstructed from the arm64 `bin/check`, SHA-256
`64aa5480521e6bdfff499b759c6f2732eed4a12a3f88953244a25272fce0285d`,
transform at `0x100040954` and container parser at `0x10003f6b8`.
Packing is a SplitMix64-derived XOR stream over a Zstd frame, not missing
remote model data. REA/Ghidra static evidence for the transform was retained
as `ev_ca098a0ffdb44ce9bdf2ff1bc16a3bd31ea444f0631eac67618d96129a382b15`.
Addresses/evidence are build-specific, and recovered code is not original
source. The diagnostic extractor never executes the kit.

Native shader reflection reveals `_nr_root` at Metal buffer index 2,
pointing to a table of 24-byte resource entries. The `nativeMetal.index`
JSON field is **not** a direct Metal buffer binding. Treating it as one
produced a wrong image; the independent runtime now follows the actual
compiled ABI and verifies output images, not just dispatch counters.

The DXIL shaders are converted locally using the Apple-signed
`libmetalirconverter.dylib` included in the kit. No modified Apple library,
Windows DLL execution, kernel source reconstruction or NVIDIA model is
required for ANR.

## Prepare local runtimes

### Preparing `FG-V.B20` (recommended: dynamic resolution + 3x + M5 MPP)

Download the official `anr-fg-V.B20-addon.zip` from
https://github.com/apex-compute/ANR/releases/tag/FG-V.B20 (requires `spirv-cross`
and Xcode's `metal` compiler; no Windows DLL or Metal Shader Converter SDK required):

```sh
python3 tools/anr/prepare.py --addon /path/to/anr-fg-V.B20-addon.zip \
  --output out/anr_runtime_v20
```

This emits a single ~1.5 MB `fsr4_anr_runtime_v2` directory containing:
- `manifest.json`, `program_{pq10,srgb8,scrgb16}.json`, and `weights_{pq10,srgb8,scrgb16}.bin`;
- `kernels.metallib` (portable Metal 3.1/Apple7+ shaders with `optnone` stripped and
  plain threadgroup loads/stores in gather kernels);
- `kernels_mpp.metallib` (Metal 4.0 MPP NAX `conv_packed_m1` kernel automatically
  used on `MTLGPUFamilyApple10` / Apple M5+, falling back cleanly on M1-M4).

### Preparing legacy `FG-V.B14`

Supply an extracted kit and an Apple Metal Shader Converter header directory.
The headers can come from an existing SDK installation. This project does not
install the SDK or silently download it. The conversion tool uses the C API
in `metal_irconverter/metal_irconverter.h`; the locally tested headers were
Apple's 1.1 declarations, also retained in
[MethanePowered/MetalShaderConverterBinary](https://github.com/MethanePowered/MetalShaderConverterBinary/tree/cfed9ebffb64e1d784853edb8cdeea32456a75a0/include).
Headers were used externally and are not vendored here.

```sh
python3 tools/anr/prepare.py --kit /path/to/anr-fg-V.B14-kit-macos \
  --converter-headers /path/to/include --size 1080p \
  --output build/anr_runtime/1920x1080
```

Repeat with `--size 1440p` / `--output build/anr_runtime/2560x1440`, or
`2160p` / `build/anr_runtime/3840x2160`. `--backend packed` prepares an
alternative packed-FP16 graph from the same pinned weights. It uses three
native and 25 converted kernels. Keep it in a separate runtime directory;
run the same verification before choosing it for a game. Existing outputs are refused and a
failed preparation does not expose a half-built runtime. Original kit
files are not modified. The selected packs, weights and converter have
pinned identities, and each generated runtime has an asset hash inventory.

All prepared/proprietary assets stay under ignored `build/`.

## Standalone model verification

```sh
python3 tools/anr/verify.py --runtime build/anr_runtime/1920x1080 \
  --kit /path/to/anr-fg-V.B14-kit-macos --size 1080p \
  --frames 64 --out build/anr-verification-new
```

By default this runs only our native executable. `--compare-testkit`
explicitly also invokes the supplied upstream `bin/check` for a comparison.
The suite checks `t=0.5` and `t=0.75` against the release's reference-quality
thresholds. A second phase alone is not a full multi-frame presentation test.

Observed reference PSNR on M5:

| Resolution | `t=0.5` | `t=0.75` | Both kit gates passed |
| --- | ---: | ---: | --- |
| 1920x1080 | 87.87 dB | 89.18 dB | yes |
| 2560x1440 | 88.37 dB | 89.26 dB | yes |
| 3840x2160 | 88.53 dB | 90.12 dB | yes |

Outputs are **not byte-identical**. Even repeated kit runs have small
variations. These checks establish scoped inference/format regression,
not perceptual quality in arbitrary games. ANR itself labels the checkpoint
as trained, with quality not validated.

### Pure V.B20 SPIR-V GPU oracle (`tools/anr/verify_oracle.py`)

For `FG-V.B20`, `tools/anr/verify_oracle.py` builds an unoptimized reference
runtime from the same V.B20 SPIR-V graph and compares it directly against the
optimized `build/anr_runtime_v20` on the same GPU across all three phases
(`0.5`, `1/3`, `2/3`) in both Portable and MPP NAX modes (gate: `>= 82.0 dB`
RGB10 PSNR and `max_abs_q10 <= 8`):

```sh
python3 tools/anr/verify_oracle.py --addon /path/to/anr-fg-V.B20-addon.zip \
  --runtime build/anr_runtime_v20
```

Verified on Apple M5 (`v4.5`): **6/6 PASS** - Portable **87.90 / 89.81 / 89.69 dB**
(max `2/1023`), MPP NAX **85.86 / 87.20 / 87.27 dB** (max `2/1023`).

## Optimizations and timings

- Grouped compute encoders reduce encoder creation and global barrier cost;
  memory barriers preserve pass ordering. Set `FSR4_ANR_COALESCED=0` for
  the separate-encoder A/B route.
- V.B20 keeps the 2x and 3x phase pipelines ready for live switching. The
  legacy V.B14 runtime loads only the 2x phase.
- Identical pipelines are cached by shader hash, entry point and GPU device.
  Model/history state is never shared between scalers.
- Eight independent slots retain constants, resource tables, textures and
  fences until GPU completion. In 3x, prefer a completed slot with an existing
  extra output. After handoff, only the presenter releases its ticket. Clearing
  a pacing event cannot make an in-flight output available for reuse.
- Allocate input conversion and generated-frame scratch textures independently
  on first use. Keep them for subsequent HUD or format transitions. Native
  direct output uses a 16x64 scene-cut repair tile with a 16x16 fallback for
  older helper libraries. Both dispatches copy the same pixels on a cut.
- Previous/current buffers and recurrent histories switch via CPU bindings,
  without full-frame copies.
- GPU-ordered history clearing makes resets safe with queued work.
- Native PQ10/full-resolution input takes a zero-conversion path directly
  into the model and directly back to the game's output texture.
- Failure initialization is briefly cached to avoid recompiling or hashing
  a broken runtime on every encode.

- **V.B20 shader & Metal 4 MPP optimizations (M5+, v4.1-v4.5)**:
  - `strip_optnone_msl()` in `tools/anr/prepare.py` strips SPIR-V Cross
    `[[clang::optnone]]` barriers while keeping depth-tie/scatter kernels
    (`phase_gather_sil_pd`, `bin_blocks`, `logdepth_final`) in strict IEEE math
    (`STRICT_MATH_KERNELS`), and `opt_gather.py` fixes `phase_gather_sil_pd` tap
    ordering, padding masking, and scoped `#pragma clang fp contract(off)` to
    match SPIR-V rounding.
  - Gather kernels (`*gather*`) use plain threadgroup loads/stores outside atomic
    phases (separated by `threadgroup_barrier`), single-atomic cell binning, and
    shared middle-row traversal; `opt_msl.py` replaces emulated ULP division loops
    with `precise::divide`, collapses `TRUST_TAIL` global atomics via `simd_max`,
    hoists loop-invariant math in `trust_half`, and shrinks `occl_flags` /
    `reverse_gather` / `pair_inputs` threadgroup work.
  - On Apple M5+ (`MTLGPUFamilyApple10`), `conv_packed_m1` and `conv_fuse_packed_m1`
    automatically dispatch native Metal 4 `mpp::tensor_ops::matmul2d` NAX kernels
    (`kernels_mpp.metallib`, toggleable via `FSR4_ANR_MPP=0`).
  - Live runtime fuses the frame (`import + decision + pair + phase + export + retire`)
    into **1 compute encoder** with DAG barrier elision (`FSR4_ANR_DAG_BARRIER=0`),
    cached per-slot `MTLResidencySet`s, lazy depth/motion scratch allocation,
    render-sized `anr_import_dm` on exact 1:1/2:1 axes (`FSR4_ANR_NATIVE_DM=1` opt-in),
    and zero-conversion native `srgb8`/`pq10`/`scrgb16` bridge fast paths.
- **V.B20 measured M5 interleaved A/B results**:
  - **1080p 2x (v4.4 cool ABBA)**: **2.82 ms** (**-31%** vs first V.B14 native at
    4.07 ms); **1080p 3x**: **4.22 ms** (**-16.8%** vs v4.1 at 5.07 ms).
  - **1440p 2x (v4.3 ABBA)**: **4.931 ms** (**-29.4%** after `TRUST_TAIL` atomic collapse).
  - **V.B20 pure SPIR-V oracle (`verify_oracle.py`, v4.5)**: **6/6 PASS**,
    Portable **87.90 / 89.81 / 89.69 dB** and MPP NAX **85.86 / 87.20 / 87.27 dB**
    (max **2/1023** across all three phases).
- **V.B14 baseline timings (M5)**:
  - Grouped encoders measured ~4.07 ms (native) / ~3.83 ms (packed) at 1080p,
    6.91 ms at 1440p, and 14.78 ms at 4K.
- Raw GPU counter ticks are calibrated with `sampleTimestamps` and the CPU's
  Mach timebase (~41.667 ns on M5). Standalone GPU durations are **not game FPS
  or a guaranteed ceiling**; thermal state and GPU clocks vary under load.

### M5 allocation and frame comparison against v5.0

We ran the same sequential benchmark against v5.0 (`9fc0f16`) and the
updated bridge on battery at 1920x1080, using V.B20 and classic Metal. Each
number is the median of four runs per build, interleaved ABBA then BAAB.
The memory columns measure the change in Metal device allocations during
this test. GPU time covers the entire generation command buffer.

| Mode | v5.0 MiB | Updated MiB | Saved MiB | v5.0 GPU ms | Updated GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x PQ10 | 120.31 | 104.12 | 16.19 | 3.071 | 3.115 |
| 3x PQ10 | 185.06 | 112.22 | 72.84 | 4.678 | 4.672 |
| 3x linear HDR | 287.72 | 143.16 | 144.56 | 5.245 | 5.368 |

Both 3x cases used one extra output instead of eight when the presenter
released each frame immediately. A game that keeps several frames in flight
will save less. GPU time varied across runs with no consistent overall gain.
In isolation the 1080p cut-copy pass went from 17.9 to 5.0 microseconds on
ordinary frames and from 79.2 to 84.7 microseconds on an actual cut.

For a separate quality check we compared SHA-256 hashes of the full PQ10
readbacks from the synthetic motion test against v5.0, including the second
3x output. All 100 frames matched, with 20 in 2x and 30 in 3x per Metal API
(Metal 3 and 4). This covers stationary and moving patterns with full and
reduced resolution depth and motion. It does not establish identical results
for arbitrary gameplay, HDR or display pacing.

### ANR 3x presentation on multiple layers

Each frame interpolator owns a queue of pairs. Both the inserted frame and
the delay for the following real frame belong to the same Metal layer.
Releasing or invalidating another interpolator leaves those pairs alone.
The FPS limiter applies the 3x correction only to the identified layer.

The hook checks the device, Metal API and output dimensions. A drawable that
is itself the interpolation output identifies its layer immediately. When
the game copies through a private texture, the hook observes a normal pair
on the same layer first. It skips insertion for that pair. This is a
heuristic. Two same-size presents by a different window during discovery
can still misidentify the window. Ambiguous owners or a scaled drawable
with different dimensions get no extra frame. A reset, a mode change, a
replacement view or a 250 ms presentation gap allows fresh discovery.

On Metal 3 a single command buffer can present several layers. It keeps
all pending insertions in presentation order until commit. Discarding an
uncommitted buffer releases its tickets.

On Metal 4 the hook uses the queue that signaled that particular drawable.
It probes the queue class once per device after successful installation.
Each in-flight copy has its own completion event, so faster work on a
different queue cannot retire an unfinished copy. Presentation resources
grow on demand up to eight slots.

On an Apple M5, the Metal 4 ANR 3x benchmark at 1920x1080 PQ10 measured
0.210 ms of median CPU time per encode at `ee564f5` and 0.034 ms with
these changes. The corresponding p95 values were 0.452 and 0.077 ms.
These are medians across six runs per build with alternating run order,
using the same benchmark harness on battery power. The test excludes
display work and GPU waits. It does not measure game FPS.

### ANR 3x display times

`src/anr/anr_pacing.h` gives each of the three frames an absolute display time:
the moment it represents in the game plus one shared delay. The hook presents
with `presentAtTime:` (Metal 4) or `presentDrawable:atTime:` (Metal 3).

Earlier builds used `presentAfterMinimumDuration:`. It counts from the previous
frame and rounds every gap up to a display refresh, so one late frame pushed
back all following ones. The compensation shortened the gap whenever
`nextDrawable` waited more than 1.5 ms, which is normal on a busy GPU, and that
showed up as judder.

The delay follows the GPU: it covers the 75th percentile of the last nine
completion times plus 1 ms, and at most one rendered frame. A longer delay
would hold all three drawables of the layer and stall the game. A pause or a
gap above 2.5 times the usual one restarts at the usual spacing.

`tools/bench/present_pacing.mm` measures when frames reach the screen. It opens a
64x36 pt window, or uses a temporary virtual display for other refresh rates:

```sh
make build/anr_tools/present_pacing
build/anr_tools/present_pacing "$PWD" "$runtime" --mode anr3x --fps 15 --jitter 0.25 --gpu 15
```

Animation error is the difference between a gap on screen and the same gap in
the game. RMS in ms on an Apple M5, synthetic load. Each value is the median of
three to five runs, and ranges cover repeated sessions:

| Rendered FPS and load | Display | Before | After |
| --- | --- | ---: | ---: |
| 12 FPS, 30 ms GPU | 60 Hz | 14.5-15.0 | 11.0-11.9 |
| 15 FPS with 25% jitter, 15 ms GPU | 60 Hz | 10.8-11.4 | 8.5-9.8 |
| 18 FPS, 20 ms GPU, Metal 3 | 60 Hz | 5.46 | 5.47 |
| 24 FPS, 15 ms GPU | 120 Hz virtual | 7.9 | 5.8-5.9 |
| 30 FPS, 20 ms GPU | 120 Hz virtual | 3.93 | 4.26 |
| 60 FPS, 20 ms GPU | 120 Hz virtual | 3.09 | 2.92 |

Displayed FPS did not drop. Latency grew by 5-6 ms at 24 FPS and by 12 ms at
18 FPS. A fixed refresh rate sets a floor: 90 FPS on a 120 Hz display cannot be
even, because its frames last one or two refreshes (about 3.9 ms RMS). Prefer a
base rate whose triple matches the display, such as 40 FPS on 120 Hz.

These are synthetic loads. Real games, ProMotion and variable refresh were not
measured.

### Outputs that only allow rendering

Some games create the interpolation output without `ShaderWrite` usage. ANR used
to refuse those with `FG texture shader usage flags unavailable`. It now writes a
private texture and copies it into the game's output with one draw call. The
motion test gives identical errors on both paths in all 140 cases. Set
`ANR_TEST_RENDER_ONLY=1` to run the live and motion tests this way.

## Test the real MetalFX seam

```sh
runtime="$PWD/build/anr_runtime_v20"
make test-anr-live test-anr-motion test-anr-ui ANR_RUNTIME="$runtime"
build/anr_tools/anr_live_test "$PWD" "$runtime" classic --bench-cpu
build/anr_tools/anr_live_test "$PWD" "$runtime" classic --bench-3x
build/anr_tools/anr_live_test "$PWD" "$runtime" metal4 --bench-3x
ANR_TEST_HDR=1 build/anr_tools/anr_live_test "$PWD" "$runtime" classic --bench-3x
make test-anr-input
python3 -m unittest discover -s tests/anr -p 'test_*.py'
```

The benchmarks use 8 warmups and 96 measured frames on classic Metal. They
wait for each frame, measure encode CPU time separately from command-buffer
GPU time and report the change in device allocations since before priming.
Metal 4 uses 16 warmups and 96 samples. It reports CPU encode time only.
Both paths exclude the queue wait from the CPU timer.
The 3x benchmark releases each extra output without waiting for a display.
It measures the minimum pool size. Games with multiple frames in flight or
HUD conversion can use more memory. The normal live test also holds one
presentation ticket through a queue reset and ten subsequent frames.
It interleaves a 480x270 layer and a second full-size layer with the game,
checks the real-frame event, exercises both presentation methods, then
checks the insertion count and binds a replacement layer. It also checks
that a Metal 4 drawable without a queue signal cannot take a frame.
The PQ10 test up to 1080p runs two interpolators on one GPU, including
two Metal 3 presents in a single command buffer and independent teardown.

The live test creates real MetalFX interpolators and verifies first-frame
priming, replacement, disable/resume, queued frames and a stationary image.
Earlier runs on classic Metal and Metal 4 both gave about 0.022 RGB10 code
steps of average stationary-image error. The HDR
conversion route also passed, at about 1.22 normalized RGB10 steps average
error on the synthetic linear float scene. That quantization/conversion
error is not an HDR visual-quality guarantee for games. A source frame
is still needed for a proper camera-motion/game quality evaluation.

## Install just FG into CrossOver

Close the game and bottle first. This changes the selected bottle's framework
and FG environment keys and backs up its config. The original CrossOver app
is not modified. Existing SR profile/sharpness preferences are preserved.

```sh
python3 tools/crossover/crossover_fsr4.py frame-generation anr \
  --anr-runtime "$PWD/build/anr_runtime" --bottle "Games"
```

Use the actual bottle name or full `cxbottle.conf` path. The implementation
builds the combined hook, copies and patches D3DMetal, runs a Rosetta MetalFX
FG test and only then updates the selected bottle. Set the game to **DLSS
frame generation** (the NVIDIA option), so D3DMetal reaches the replaced seam.

To use ANR during the regular SR installer, add
`--frame-generation anr --anr-runtime /path/to/runtime`.

Return FG alone to MetalFX without changing the SR mode:

```sh
python3 tools/crossover/crossover_fsr4.py frame-generation metalfx --bottle "Games"
```

The regular `restore` also removes the ANR keys and restores the framework
route to CrossOver's bundled D3DMetal.

### Startup safety

The initial live-switch implementation could crash during `dlopen` when ANR
was selected at launch. The hook constructor called the runtime before the
C++ maps in `anr_live.mm` were initialized; standalone inference tests linked
those files in the opposite order and missed the failure. Runtime state is
now constructed lazily and kept for the process lifetime, including owner
teardown and controller callbacks. No model or device is created at startup.

`make test-anr-startup` deliberately links the constructor before the runtime
and checks ANR/MetalFX, file/environment overrides, status IO and timer ticks
in fresh processes without proprietary assets or GPU dispatch. Installation
smoke/dlopen tests also explicitly select the requested FG engine instead of
accidentally testing only MetalFX.

### Live panel switch and native passthrough

The panel offers `MetalFX / ANR 2x / ANR 3x` under `Генерация кадров`, with the
visible orange warning `! Экспериментальная функция`. This selects an FG engine
and multiplier; DLSS Frame Generation must still be enabled in the game.
Switching between `ANR 2x` and `ANR 3x` on a V.B20 runtime keeps pipelines and
allocations warm (no reload hitch); `ANR 3x` requires a `fsr4_anr_runtime_v2`
runtime and automatically falls back to 2x on legacy V.B14 runtimes.

`dist/crossover/fg-settings.conf` stores only the FG choice, independently
of SR `panel.conf`. The shared-root preference overrides `FSR4_FG` and is
read by a background controller twice per second. `FSR4_FG_SETTINGS=none`
disables file overrides for controlled tests. CLI install/FG commands
synchronize that preference. All bottles using the same root share it.

MetalFX at startup retains the original FG encode IMP. ANR mode installs
the replacement; switching back requires one original-history reset per
used interpolator, then restores the original method. An inactive cached
interpolator may still owe its reset; already-reset instances take a tiny
bridge with no registry scan or ANR GPU work until all pending instances
are handled/retired. ANR resources are retired without waiting for the GPU.
Native mode never enters the ANR frame encoder or submits ANR kernels,
imports, exports or barriers. Descriptor discovery and the 2 Hz controller
remain startup/background costs, not a claim of zero total process overhead.

The SR hook caches descriptor flags and optional selector availability at
creation, while still reading changing offsets every frame. A launch with
`FSR4_REPLACE=0` does not swizzle SR methods at all. Netal and FSR keep the
same SR router, not competing temporal-scaler hooks.

`tools/crossover/benchmark_passthrough.py` measures a supplied compiled
hook against original Metal3/4 FG in fresh x86_64/Rosetta processes, with
alternating A/B order, 32 warmups, 512 samples, exact output hashes, method
identity assertions and zero ANR encodes. M5 runs with controller status IO
enabled showed about +0.63% GPU median for Metal3 and -0.62% for Metal4;
these small differences are within observed run variation. This is an
isolated fixed-frame FG measurement, not overall CrossOver/game FPS.
See [the compact report](reports/metalfx-passthrough-m5.json).

Status is separate from SR: `dist/crossover/fg-status.conf` reports active
ANR, generated/primed/fallback counts and the exact fallback reason. UI
mode/counts and input pixel formats are recorded separately. The panel
shows `HUD recomposited` or `UI overlay` for the active mode. `hook.log`
includes `[anr-fg]` diagnostics. Synthetic checks disable receipt publishing
so they cannot impersonate a running game in the panel.

Mac games and NotProton share one runtime directory, so each game has its own
file there: `~/Library/Caches/fsr4-native-macos/anr-status/<process>.conf`. It
appears with the first ANR frame and stays after the game quits.
`pacing_error_ms`, `displayed_fps` and `skipped_3x` describe what reached the
screen in 3x mode.

## UI recomposition

MetalFX `uiTextureComposited` describes the optional **UI texture**, not
whether `colorTexture` already includes a HUD. With the flag set, UI is the
current clean scene plus the HUD; without it, UI is a premultiplied RGBA
overlay. A flag without a UI resource is ignored.

ANR receives only the clean color/depth/motion data. UI is applied once in
the export pass, at the current screen coordinates, without adding it to
temporal history. Separate UI uses premultiplied alpha. For a precomposited
resource, the current clean RGB is removed algebraically and the overlay
residual is applied to the neural result, using a bounded-RGB minimum-opacity
estimate and a smooth contrast gate. Small differences have zero opacity,
so full-screen rounding, dither or grain does not switch world geometry
from the midpoint to the current real frame. High-contrast UI is boosted
continuously; there is no binary changed-pixel phase switch. Alpha of a
precomposited texture is not an opacity mask and is ignored.

The noise floor is `2.5 / 255` for 8-bit, `2.5 / 1023` for PQ10, and
`2.5 / 1024` for `RGBA16Float` HDR (matching FP16 1-ULP precision around `1.0`
so FP32->FP16 rounding does not mark clean backgrounds as HUD). Precomposited
float hudless inputs with sRGB/PQ10 backbuffers are matched via `anr_hudless_match`,
and `_sRGB` hardware texture views are decoded/encoded consistently. A 1/32-grid
opacity sample is collected at most twice per second. `ui_raw_changed`, `ui_soft`,
`ui_opaque` and `ui_opacity_mean` distinguish the old mask footprint from the
new estimated opacity without a heavy video capture. Only completed GPU slots
are read.

Two opaque RGB images cannot uniquely determine the original UI opacity.
This is approximate recomposition, not a claim to match internal MetalFX
decomposition or every translucent/low-contrast UI case.

Unsupported formats, extents, devices, unreadable UI or UI/output aliasing still
use MetalFX. The direct PQ10 fast path is used only without UI; recomposition
has its own generated input texture and retains UI in each of the four in-flight
frame slots. The helper binary uses a versioned name (`anr_helpers_ui_v2.metallib`)
so an old running hook cannot load the new ABI.

`make test-anr-ui` validates Metal 3/4 export over PQ10, linear HDR (`RGBA16Float`),
hardware `_sRGB` and 8-bit SDR (**25 scenarios** per backend, including 50% HUD,
exposure shift, transfer mismatch, clean/noisy composites, near-black one-bit
dither, alpha/NaN controls, immutable inputs, sampled statistics and out-of-range
dispatch canaries). The real MetalFX seam test also checks exact HUD pixels,
flag-only input, both UI modes, three queued changing modes, DRS, scene cuts,
infinite far planes, and rejection of unsafe UI resources.
These are synthetic checks, not Spider-Man gameplay/visual acceptance.

## Camera-shake investigation, 2026-11-12

The real game reached 1920x1080 and recorded 5,197 ANR encodes with no
fallbacks. The user reported shake before pressing diagnostics. Eight
SR-only captures contain 64 frames; seven moving sequences favor the
declared signed MV mapping. A stationary sequence retains a stable SR
output despite varying render jitter. No generated ANR image or presentation
timeline exists in those original captures.

A concrete UI fault was reproduced: one code step of full-screen noise
made the old binary mask copy the current real frame, e.g. 0.130987 instead
of the generated-world value 0.430978. UI v2 removes that phase switch.
This is a verified shader defect and a suspected contributor to the reported
game shake, not proof that every in-game artifact has been resolved.

`make test-anr-motion ANR_RUNTIME=/path/to/1920x1080` adds a real MetalFX
seam regression: constant 24-pixel motion, five consecutive midpoints,
full-size/1280x720 motion inputs, and varying jitter. ANR matches the
12/36/60/84/108-pixel positions on Metal3 and Metal4. The jitter-correction
fields are gated by ANR flag 16, which this bridge does not set. D3DMetal
passes NGX motion scale through its wrapper/replayer; no preliminary scale
operation was observed there. Neither hypothesis justified changing game
motion settings. Native static evidence is retained locally in
`build/anr_diagnostics/d3dmetal-native-evidence.json`.

## Remaining game limitations

- Legacy `FG-V.B14` runtimes only support their prepared fixed output sizes;
  `FG-V.B20` (`fsr4_anr_runtime_v2`) supports any dynamic size from `640x360`
  to `7680x4320` as well as color/depth/motion/output subrect offsets (ABI v2).
- Distortion textures are unsupported and fall back to original MetalFX.
  UI recomposition is supported as documented above; unsupported UI resource
  layouts still fall back rather than dropping the HUD.
- Mismatched input/output formats are accepted for 8-bit BGRA/RGBA/`_sRGB` twins
  and precomposited `RGBA16Float` hudless + 8-bit/PQ10 backbuffers; other
  ambiguous mixtures fall back to MetalFX.
- Raw RGB10A2 defaults to PQ10; 8-bit unorm and `_sRGB` views use SDR code
  values; linear float textures use the scRGB route. Metal does not report
  transfer functions, so verify the game's colorspace. Override with
  `FSR4_ANR_COLOR=linear|srgb|pq10` when known. Linear HDR is normalized using
  `FSR4_ANR_WHITE_NITS` (203 by default). This is not game-specific HDR proof.
- Valid positive near plane and `farPlane > nearPlane` (including infinite far
  planes, tracked across previous/current frames), known motion scaling, and
  subpixel jitter are required. Motion follows MetalFX's previous-minus-current
  convention. GPU scene-cut detection (`fsr4_anr_scene_cuts()`) and >500 ms frame
  gaps re-prime history cleanly rather than blending across cuts/menus. Camera
  matrices are not fabricated: the model's explicit no-matrix path is selected.
- If all eight slots are still in use, the game falls
  back and primes the next accepted history instead of overwriting GPU input.
- Submission order must be one ordered queue per interpolator. This is the
  MetalFX contract used by the tested seam; arbitrary cross-queue use is not
  supported by this bridge.

## Rights and reproducibility

No ANR weights, kernel binaries, original kit executable, Apple converter or
NVIDIA DLL is committed or packaged. Extraction and execution use explicit
local inputs. ANR's release source for the model/runtime is still unavailable;
extractability does not automatically grant redistribution rights. Preserve
upstream and Apple terms and review them before publishing a binary bundle.
The code here is an independently implemented host/format bridge, not a
claim that ANR's model or compiled shaders are MIT-licensed.

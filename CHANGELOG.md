# Releases

## v5.3 (2026-12-26)

[Release notes](docs/releases/v5.3.md)

- Update FSR4Mac from inside the app. It checks the latest GitHub release at launch
  and once a day, accepts only releases signed with the project's key and
  replaces itself in one step.
- Mark CrossOver bottles that still run files from another FSR4Mac version.
- Redesign FSR4Mac as a compact launcher with **Steam**, **Mac** and **CrossOver**
  tabs. Download, plugin and bottle setup sit next to the games that need them.
  The upscaler and frame generation controls stay at the bottom of the window.
- Redesign FSR4 Panel. It opens compact with FPS, upscaler, frame generation and
  sharpness; **All settings** reveals the rest. The panel is available in Russian.
- Add **MetalFX V4** and **MetalFX BBR** to the panel of source installs, and
  support both in games that use Metal 4. The panel says when a variant is still
  starting or does not work in the current game.
- MetalFX BBR no longer freezes classic Metal games under Rosetta for about four
  seconds. It starts in the background while system MetalFX keeps running.
- Replace the panel's quality slider with a list. **Exact** is now called **Full**.
  The old FSR 4.0.2 model left the list, but `FSR4_PROFILE=fsr4` still selects it.
- Remove the FSR4Mac menu bar icon. The app stays in the Dock, and its window
  shows the active games.
- ANR 3x: give every frame an absolute display time instead of a minimum gap
  after the previous one. Synthetic tests show 13-27% less uneven motion at low
  frame rates and about the same near the refresh rate, without losing FPS. Latency
  grows by 5-12 ms in some cases.
  [Measurements](docs/ANR_RESEARCH.md#anr-3x-display-times).
- One NaN or infinite input pixel no longer spoils the whole frame when a game
  uses auto exposure, in FSR 4.1.1 and 4.1.2. Valid frames stay byte-identical.
  Thanks to testamanesca for the guards.
- ANR accepts interpolation outputs that only allow rendering. It used to refuse
  them with `FG texture shader usage flags unavailable`.
- List non-Steam games that use NotProton, launch them and show their activity.
  Thanks to @ANKITRA-J for the shortcut parser.
- Write ANR counters for Mac and NotProton games to
  `~/Library/Caches/fsr4-native-macos/anr-status`, one file per game (#27).

## v5.2 (2026-12-23)

[Release notes](docs/releases/v5.2.md)

- Ship the 4320 tier in the Mac app. Full, Lite and Lite with the pixelization
  fix no longer fall back to system MetalFX on outputs taller than 2160 pixels,
  such as 3456x2232 on a 16-inch MacBook Pro (#53).
- List Windows games that NotProton runs with its own default runner when Steam
  has no compatibility tool selected (#52).
- Write `display-status.conf` only from the process drawing the game. Steam, its
  overlay and idle CrossOver helpers no longer replace live FPS with zero (#47).
- Run the 3×3 network convolutions and the standard Lite POST projection as
  matrix products on Apple GPU family 10.
  [M5 replay tests](docs/benchmarks/lite-direct-color-m5.md#row-products-and-the-lite-post-projection).
  `FSR4_LITE_POST_MPP=0` disables the POST path.
- Lite RG above 2560 pixels wide: convert colour inside the final pass instead
  of a separate FP32 texture. `FSR4_RG_INLINE_COLOR=0` disables it.
- Full RG and Lite RG: run the last CNB and the heads in one kernel.
  `FSR4_RG_FUSE_HEADS=0` disables it.
- Lite and Lite RG: compile the PRE convolution weights into the direct-colour shaders.

GPU time saved per upscaled frame on M5 against v5.1. Each range covers two
runs of 12 interleaved rounds. Output matched byte for byte in every mode (32
recorded 720p to 1080p frames and 8 synthetic 1440p to 4K frames).

| Mode | 720p to 1080p | 1440p to 4K (synthetic) |
| --- | ---: | ---: |
| Full | 7.1-7.2% | 3.7-4.0% |
| Lite | 8.5-8.7% | 6.4-7.8% |
| Full RG | 5.7-6.7% | 6.0-8.2% |
| Lite RG | 5.1-5.2% | 14.3-16.1% |

Rebuild the CLI and reinstall the CrossOver hook after updating. Binaries older
than the shaders fall back to slower kernels or fail to load Full.

## v5.1 (2026-12-20)

- Support thin arm64 and universal D3DMetal in the app and prebuilt CrossOver
  installer. Check each architecture and reject mismatched backups (#51).
- Detect Windows games inheriting Steam's global NotProton choice and allow
  plugin installation before any games appear (#52).
- Reduce ANR texture allocations and Metal 4 CPU overhead. Keep 3× frames
  alive through presentation and separate presentation state by layer.
- Fuse CNB and DS16 on verified standard Lite M5 layouts.

- Extend FSR 4.1.2 Lite Direct Color through Native AA on Apple GPU family
  10 and newer. [M5 replay tests](docs/benchmarks/lite-direct-color-m5.md)
  measured 14-23% lower upscaling time at 75-100% render scale with
  byte-identical output. Smaller scales keep the existing tiles.

## v5.0 (2026-12-18)

[FSR4Mac v5.0](docs/releases/v5.0.md) brings native Mac games, Steam,
NotProton and CrossOver into one manager.

- Switch Full, Lite, Reduced Grid and system MetalFX during play. Check
  upscaling FPS, resolution and sampled GPU time separately from frame generation.
- Install the prebuilt CrossOver runtime without developer tools. Integrate
  other launchers through [MFXSwitch](docs/MFXSWITCH.md) or the iOS SDK.
- Reduce temporary texture traffic in Lite and Fast Beta. Accelerate Full and
  Reduced Grid on M5. All 320 local replay comparisons matched the original
  output byte for byte. See [measurements and limitations](docs/benchmarks/m5-pr-integration.md).
- Thanks to [pikandchute](https://github.com/pikandchute) for the manager
  and M5 work in [#49](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/49) and [#46](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/46).

## v4.7 (2026-12-06)

Adds live **Display Sync (Force VSync)**, **Auto VRR (ProMotion / FreeSync)**
& precision **FPS Limiter**, **Force 16x Anisotropic Filtering**, and **ANR**
smoothness & live helper GPU speedups.
[Release notes](docs/releases/v4.7.md).

- **Display Sync & Pacing hook (`hook/fsr4_display_hook.mm`, `FSR4 Panel`)**:
  live `VSync` override (`Game | Force On | Force Off` on `CAMetalLayer`),
  hybrid precision `FPS limit` (`Off | Auto VRR | 60 | 90 | 120` + custom) with
  Reflex/VRR auto-target (`116` at 120 Hz ProMotion, `138` at 144 Hz FreeSync,
  `58` at 60 Hz) that works across 1x, 2x, and 3x FG, and safe **Force 16x
  anisotropic filtering** for 3D mipmapped samplers.
- **ANR smoothness & helper speedups**: fixed 3x EMA pacing feedback loop with
  9-frame trimmed median + `0.90x` headroom + closed-loop `nextDrawable` stall
  detection; expanded in-flight ring from 4 to 8 slots; moved `fg-status.conf`
  I/O off the render thread; cached 3x Metal 4 present residency/descriptors;
  fused `anr_ui_history_convert`, skipped `ui` reads on non-HUD pixels in
  `anr_export`, and added direct-to-output `anr_cut_copy` (`-0.12..-0.18 ms` on
  1080p HUD/3x live M5 ABBA).

## v4.6 (2026-12-06)

Upgrades **Reduced-Grid Lossy** (**Fast Beta mode**) to **Cyboman FSR 4 Beta 3**
(`7f6b851`) and refreshes internal project documentation.
[Release notes](docs/releases/v4.6.md).

- **Reduced-Grid Beta 3**: fixes dark screen-edge lines during camera pans
  (`EDGEH` edge-clamped history); supports **any upscale ratio** (`ANYR`,
  including `1.0x..1.5x` and Native AA on both Lite and Full, with or without
  frame skip); supports **display-resolution motion vectors** (`fsr41x_rg_motion_display`
  + `DMVF_A` output-pixel lookup) and **jittered motion vectors** (Death Stranding 2);
  expands manual grid divisors to **`2.25..5.0`** with a one-click **Beta grid**
  selector (`Quality (/2.5) | Auto | Fast (/3.5) | Max (/5)`) in **FSR4 Panel**.
- **Internal docs**: refreshed `docs/STATE.md`, `docs/CROSSOVER.md`,
  `docs/ANR_RESEARCH.md`, `docs/FSR412_LOSSY.md`, `docs/FSR412_NEW_LOOK.md`,
  and `tools/crossover/INSTALL.md` to reflect the v4.5/v4.6 architecture.

## v4.5 (2026-12-04)

Upgrades **Reduced-Grid Lossy** to **Beta 2** (opt-in **Fast Beta mode** in the
redesigned **FSR4 Panel**), restores full-grid **Nov 22 Lossy** with
**Preserve fine details** (`new-look`) as the default quality path for Lossy modes,
and brings **ANR FG-V.B20** live fidelity, HDR HUD, and gather accuracy fixes.
[Release notes](docs/releases/v4.5.md).

- **Reduced-Grid Beta 2 (`b4523bd`) & Lossy defaults**: 10-bit `RGB10A2Unorm`
  FastHistory default (-50% history VRAM), upgraded `U1 + G1/G1H + SMP + UFF`
  skipped-frame anti-ghosting and bright-spark cleanup with Apple Silicon
  register/early-out optimizations (`Auto / Full / Light` skip rules), non-linear
  SDR (`colorspace=1`), Lite Ultra Performance, Native AA Lite with frame skip,
  and automatic grid coarsening up to 5K (`5760x3240`). Full-grid Nov 22 Lossy
  is restored as the quality-first default (with `new-look` default-on for Lite
  Lossy and Nov 22 spark/depth-edge rules for Full `lossy2`), and `compile_fsr412.py`
  fixes `signed_square()` on sRGB/PQ transfer exponents.
- **Simplified FSR4 Panel**: plain labels (**Fast Beta mode**, **Preserve fine
  details**, **Lower VRAM (10-bit)**), one-click segmented buttons for
  **Frame skip** (`Off | 1 of 4 | 1 of 3 | 1 of 2`) and **Skip quality**
  (`Auto | High | Fast`), progressive disclosure hiding irrelevant controls, and
  plain one-line mode hints.
- **ANR FG-V.B20 live fidelity & gather accuracy**: subrect offsets, `_sRGB` view
  handling, infinite far planes, previous camera plane tracking, GPU scene-cut
  detection, `anr_hudless_match` transfer matching, `RGBA16Float` HDR
  `ui_noise_floor` fix (25/25 UI tests on Metal 3 and Metal 4), `opt_gather.py`
  accuracy fix + strict-math compilation + `trust_half` hoisting, and new pure
  SPIR-V GPU oracle `tools/anr/verify_oracle.py` (6/6 PASS, **85.9-89.8 dB**,
  max **2/1023** on Portable and MPP NAX).

## v4.4 (2026-12-03)

Introduces **Reduced-Grid Lossy** as the default path for **FSR 4.1.2 Lite Lossy**
and **FSR 4.1.1 Lossy** (`lossy2`), plus **ANR FG-V.B20** Metal 4 NAX kernel
optimizations and **FSR 4.1.x** runtime/POST speedups. No external GPL weights
are required for default Lossy modes (set `FSR4_LOSSY_GRID=0` to restore legacy
full-grid Lossy).
[Release notes](docs/releases/v4.4.md).

- **Reduced-Grid Lossy (clean MIT Metal)**: runs stock base AMD Lite/Full networks
  every frame on a smaller virtual grid (auto div 2.75 for Lite <=1080p, 3.0
  otherwise) with a full-res Metal final pass (`H5` 5-tap Catmull-Rom cross, `D5`
  5-tap depth, 1-tap zero-MV fast path, anti-ghosting clamp, optional `1/4..1/2`
  frame skip, automatic full-grid fallback on Native AA / Lite UP / >4K /
  non-linear / output-res MV). Measured on Apple M5 (interleaved A/B, Quality 1.5x):
  **1080p** Lite **1.75 ms** (Skip 1/4 **1.61 ms**) / Full **2.19 ms** (Skip 1/4 **1.97 ms**),
  **1440p** Lite **2.75 ms** (Skip 1/4 **2.57 ms**, scratch **95.3 -> 23.9 MiB / -71.4 MiB**)
  / Full **3.78 ms** (Skip 1/4 **3.33 ms**, scratch **79.4 -> 19.9 MiB / -59.5 MiB**),
  **4K** Lite **6.01 ms** (Skip 1/4 **5.65 ms**) / Full **8.23 ms** (Skip 1/4 **7.40 ms**).
  Pre-M5 SIMD proxy: up to **1.61x-1.83x** faster than base and **-19%..-27%**
  faster than legacy Lossy with Skip 1/4. Analytic 9-scene RGB PSNR improves by
  **+1.03 dB** (Lite) and **+1.78 dB** (Full) over legacy Lossy.
- **ANR FG-V.B20 & FSR 4.1.x runtime/POST**: Metal 4 MPP NAX `conv_fuse_packed_m1`
  (-62%..-70%), `occl_flags` (-15%..-16%), `conv_packed_m1` (-10%), `reverse_gather`
  (-8%), reaching **2.82 ms** in 2x (**-31%** vs V.B14) and **4.22 ms** in 3x on M5;
  lazy depth/motion import and render-sized `anr_import_dm`; dead `pad*` elision,
  coalesced barriers, neutral exposure skip, and POST exposure load deduplication.

## v4.3 (2026-12-01)

Further kernel and runtime optimizations across **ANR FG-V.B20** and **FSR 4.1.2**
(Lite & Lite Lossy). No upscaler model or weight changes; FSR 4.1.2 cache keys
advance to `v5` / `lossy6`, and local ANR V.B20 runtimes should be re-prepared
via `tools/anr/prepare.py --addon` to pick up the new kernels.
[Release notes](docs/releases/v4.3.md).

- **ANR FG-V.B20 shaders & runtime**: `simplify_portable_math()` replaces emulated
  ULP division loops and 64-bit `spvFindUMSB` ratio loops with `precise::divide`
  (0 bit mismatches across 4M pairs) and `floor+fmod` with `rint`; `TRUST_TAIL`
  collapses 4 global `atomic_fetch_max_explicit` calls to 1 via `simd_max`
  (cutting 1440p `trust_half` **2.483 -> 0.719 ms**, 3.45x faster, and total
  1440p 2x **6.985 -> 4.931 ms / -29.40%**); `phase_fast_batch` /
  `reverse_fast_batch` share the middle-row traversal across 6 bins (-25%
  linked-list walks, bit-exact); `phase_write_mip_stats` moves to
  `simd_shuffle_xor` (14 KB -> 3.5 KB TG, drops 2nd barrier);
  `CONV_PACKED_M1_MPP_MSL` adds a `Cin == 16u` fast path and branch-free epilogue;
  `anr_runtime.mm` allocates untracked static weights and splits Metal 3
  `useResources:` RW sets; `anr_live.mm` caches `runtime_path()` with a 2s TTL.
  Measured on M5 ABBA: **1080p 2x -4.71%**, **1080p 3x -4.34%**,
  **1440p 2x -29.40%**, realistic scene PSNR **83.71 dB** (max 2 RGB10 codes).
- **FSR 4.1.2 & hook**: qualifies `device const uchar *weights` across 22 kernels
  in `fsr411_mpp.metal`; packs half4 decode helpers and deduplicates
  `Fsr412LossyReadMotion` in `lossy_shaders.py`; uses 12-byte `__builtin_memcpy`
  and 6 scalar `rint`s in `pre_opt.py`; caches `supportsApple10_`, skips the
  second `fsr4_input_prepare`, and narrows Metal 4 intra-encoder barriers to
  `MTLStageDispatch` in `fsr411_runtime.h`; validates kernel binding names in
  `fsr412_session.inc` (`v5` / `lossy6`); caches `SEL depthReversedSel` in
  `hook/fsr4_metalfx.m`. Measured on M5 ABBA: 720p -> 1080p `lite full` **-3.2%**,
  `lite-lossy reused` **-5.7%**, `lite-lossy-tiled partial` **-1.7%**;
  1440p -> 2160p `lite-lossy reused` **-1.9%** (byte-exact).

## v4.2 (2026-11-25)

Deep GPU kernel and Metal runtime optimizations across **ANR FG-V.B20** and
**FSR 4.1.2** (Lite & Lite Lossy). No upscaler model or weight changes; FSR 4.1.2
cache keys bump to `v4` / `lossy5` and existing local ANR V.B20 runtimes should
be re-prepared via `tools/anr/prepare.py --addon` to pick up the new kernels.
[Release notes](docs/releases/v4.2.md).

- **ANR FG-V.B20 hot kernels**: 18x6 threadgroup motion/trust staging +
  `simd_ballot` hole masks in `final_trust_image_fill_*` (-13.8% on PQ10),
  single-atomic linked-list cell binning in `phase_gather_sil_pd` (-17.3%) and
  `reverse_gather` (-10.9%), native SIMD 4x2 `trust_phase_neither` (-4.2%),
  SIMD32 reductions in `trust_half_image_pick_*` (14.3 KB -> 1.1 KB TG, -6.4%)
  and `pair_inputs_*` (22.8 KB -> 4.3 KB TG), plus static `const device`
  qualification across all 33 kernels (325 -> 129 writable / 205 read-only).
- **ANR runtime & live bridge**: fuses the full live frame (`import + pair +
  phase + export + retire`) into **1 compute encoder** (down from 5/7 on Metal 4
  and 4/6 on Metal 3; `FSR4_ANR_FUSE_GROUPS=0` opt-out), packs scratch buffers
  from **94 -> 49** saving **19.6 / 34.8 / 77.9 MB** at 1080p / 1440p / 4K
  (`FSR4_ANR_SCRATCH_ALIAS=0` opt-out), sets exact PSO threadgroup limits, and
  caches static argument buffers. Measured on M5 (`lowpowermode 0`, continuous
  GPU `p10`): **3.42 -> 3.18 ms (-7.1%)** in 2x and **5.07 -> 4.69 ms (-7.5%)**
  in 3x while passing `verify.py` at 73.10 / 72.30 dB.
- **FSR 4.1.2 PRE/POST & Metal 4 host**: compacts `post_reuse_tile` threadgroup
  memory from **25,888 -> 9,408 B (-63.7%)** and `post_tile`/`post_full_tile`
  from **12,544 -> 9,408 B (-25.0%)** while staying byte-exact across Lite,
  Lossy, and new-look; adds guarded 16x16 `pre_tile`/`pre_reuse_tile` staging
  (`FSR4_LITE_PRE_TILE=0/1`), reuses dilated depth winner in register, skips
  unchanged MuLaw exposure round-trips in Lossy, and caches Metal 4
  `MTLResidencySet` bindings (0 redundant commits per steady frame). Measured on
  M5 (`lowpowermode 0`, 720p -> 1080p): Lite Lossy reused frames **1.136 ->
  1.080 ms (`p10`, -4.9%)** / **1.193 -> 1.158 ms (`p50`, -3.0%)**.

## v4.1 (2026-11-25)

Upgrade experimental ANR frame generation to **FG-V.B20** (dynamic resolution
`640x360..7680x4320`, native `srgb8`/`pq10`/`scrgb16`), add experimental **3x
frame generation** (`MetalFX | ANR 2x | ANR 3x`), and optimize the Metal
runtime and shaders for Apple M5 (Metal 4 MPP NAX `conv_packed_m1`, `optnone`
stripping, plain threadgroup gather access, DAG barrier elision, and zero-conversion
live bridge). No FSR 4.1.2 upscaler model or weight changes.
[Release notes](docs/releases/v4.1.md).

- **FG-V.B20 dynamic runtime (`fsr4_anr_runtime_v2`)**: `tools/anr/prepare.py --addon`
  builds a single ~1.5 MB runtime from upstream `anr-fg-V.B20-addon.zip` using
  `spirv-cross` and Xcode's Metal compiler (no Metal Shader Converter SDK needed).
  Supports any resolution from `640x360` to `7680x4320` natively in `srgb8`,
  `pq10`, or `scrgb16`; legacy `FG-V.B14` runtimes remain supported for 2x.
- **Experimental 3x frame generation (`anr3x`)**: encodes `t=1/3` and `t=2/3`
  from a single pair pass on V.B20; a lazy presentation hook (`CAMetalDrawable`,
  `MTL4CommandQueue`, `MTLCommandBuffer`) inserts `t=2/3` with EMA 1/3 pacing
  only when `ANR 3x` is active (zero overhead in `MetalFX` and `ANR 2x`). Live
  `2x <-> 3x` switching in `FSR4 Panel.app` keeps pipelines warm.
- **M5 Metal 4 MPP NAX & shader optimizations**: `conv_packed_m1` runs on native
  Metal 4 `mpp::tensor_ops::matmul2d` (`kernels_mpp.metallib` on Apple10 / M5+,
  clean fallback on M1-M4, `FSR4_ANR_MPP=0` toggle). Interleaved 1080p A/B on M5:
  **+17.6% to +21.1% faster** than unoptimized V.B20 in 2x, **+14.4% to +19.6%**
  in 3x, and **+11.7% faster** than legacy V.B14 `packed` in 2x (~3.85 ms boost
  clock). Passes `verify.py` PSNR gates (`73.10 dB` at `t=0.5`, `72.30 dB` at `t=0.75`).
- **Live bridge & verification**: zero-conversion direct color import/export,
  cached per-slot `MTLResidencySet`s, `anr_import_dm` depth/motion fast path,
  and full Metal 3/4 + Rosetta x86_64 live tests (1080p PQ10/HDR, `1710x1073`
  native SDR, `CAMetalLayer` 3x insertion, and 2x/3x motion-position checks).
  ANR weights and compiled shaders stay local under `build/` and are not packaged.

## v4.0 (2026-11-25)

Faster Lite Lossy reuse, wider exact Winograd, probe-verified MPP fast paths,
and a subsystem-folder restructure that drops about a quarter of the codebase.
No model, weight or hook-ABI changes. [Release notes](docs/releases/v4.0.md).

- Lite Lossy compacts its reuse cache from 32 to 16 bytes per pixel, splits
  POST into specialized full/reuse kernels, deduplicates the temporal-filter
  colour taps and routes the PRE 2x2 quad with three shuffles (4 channels per
  lane instead of 16). Measured M5 frame time: -21.7% at 1080p, -34.8% at
  1440p, -40.0% at 4K; 4K Lite Lossy is now faster than ordinary Lite.
- Exact Winograd F(2x2,3x3) extends to CT32 and the NF64/CT64 banks on the
  SIMD backend: Exact-Fast is 13-14% faster, Lite 9-10% faster there.
- MPP gains probe-verified `*_coop_fast_*` kernels without per-tile checks or
  barriers plus two wider chain shapes: 6-9% faster across Lite, Exact and
  Lossy2 on M5.
- src/, tools/ and tests/ reorganize into subsystem folders; legacy research
  probes, orphaned benchmarks and the upstream-oracle cluster are removed.
- Cache revisions reject stale bundles (`lossy3` -> `lossy4`); shaders rebuild
  on first launch per resolution. External weight commands are unchanged.

## v3.3 (2026-11-22)

Refresh both optional Lossy weight imports to the November 22 upstream release. Fix the macOS 27 depth getter in the CrossOver hook. The original-shader oracle keeps its separate November 1 weights. [Release notes](docs/releases/v3.3.md).

## v3.2 (2026-11-14)

ANR hook startup fix and an optional new look for Lite Lossy.
Full notes: [docs/releases/v3.2.md](docs/releases/v3.2.md).

- Fix the ANR-at-startup crash from the live-switch implementation: lazy,
  process-lifetime state avoids accessing C++ containers before their
  translation unit is initialized. Installer smoke/dlopen checks now use
  the requested FG mode. New no-model startup tests cover ANR and MetalFX,
  environment/file overrides and the background controller.
- Default-off **Experimental new-look** checkbox for whole-frame Lite Lossy:
  particle arrival/band guard, per-channel spark test, line-preserving speck
  cap, depth-gated fleck bounds, persistent-change notes and slow fades.
  Independently implemented from cyboman's issue #20 explanation.
- Separate shader/history identity; toggling resets history. Old Lite Lossy,
  ordinary Lite, Exact and ANR remain unchanged. No new model weights.
- Real Metal 3/4 scalar-rule and MPP/scalar/SIMD tests, plus AppKit/settings
  checks. Synthetic quality gains and a moving-object regression are recorded
  in [docs/FSR412_NEW_LOOK.md](docs/FSR412_NEW_LOOK.md).

## v3.1 (2026-11-13)

Experimental ANR frame generation on top of v3.0.
Full notes: [docs/releases/v3.1.md](docs/releases/v3.1.md).

- New experimental **ANR** engine replaces the MetalFX frame interpolator that
  D3DMetal uses for DLSS FG (2x). Panel switch **MetalFX / ANR** with a warning
  and live FG status; switching applies in-game without touching SR settings.
- Adaptive HUD recomposition; unsafe UI keeps the original MetalFX.
- MetalFX mode is a native passthrough (no ANR GPU work); `FSR4_REPLACE=0`
  no longer swizzles SR methods.
- ANR assets are prepared locally and not distributed. Netal SR is hidden.
- No FSR model, weight or default-profile changes from v3.0.

## v3.0 (2026-11-02)

A quality/performance panel and fresh, heat-aware 1080p/1440p model timings.
Full notes: [docs/releases/v3.0.md](docs/releases/v3.0.md).

- Replace the mode segments with a discrete **Quality -> Performance** slider.
  Apply a mode once on release, not every stop crossed while dragging.
- English guidance: this selects FSR processing modes, not resolution presets;
  switching can stutter/pause. Try different modes to find the best quality/speed balance.
- Remove Lite Lossy Tiled from the panel choices. Keep its CLI profile and saved
  ID readable; unrelated sharpness/RCAS edits never silently replace a saved mode.
- Fresh whole-frame M5 **MPP and forced SIMD** timings for all models at
  1920x1080 and 2560x1440: sustained warmups, serial per-frame interleaving,
  ABBA resolution order, round ranges and thermal-pressure telemetry.
  Both backends on the main README; not claimed as physical M1-M4 timings.
- Native AppKit click/layout tests and CPU benchmark-report validation.
- No neural model, weight, default-profile or hook-ABI changes from v2.6.

## v2.6 (2026-11-02)

FSR 4.1.2 Lite Lossy, the opt-in original-graph route, and macOS 27 /
CrossOver fixes. Full notes: [docs/releases/v2.6.md](docs/releases/v2.6.md).

- `int8-lite-lossy` and experimental `int8-lite-lossy-tiled`: pinned upstream
  trained weights (external fetch), whole-frame and half-tile reuse, panel
  IDs 7/8 and installer validation.
- `int8-lite-lossy-original` (opt-in): the release's original PRE/BORDER/POST
  shaders plus exact native INT8 neural stages. Production encode matches the
  original-shader oracle byte for byte (output, history, recurrent, scratch)
  on MPP/SIMD/scalar, classic Metal and Metal 4. Run-frame POST reads
  native-precomputed CNB (4K full frame 36.0 -> 14.9 ms).
- Corrections found on the way: Metal `-O3` miscompiles the original P2
  (reference uses `-O0`), auto-exposure permutation selection was inverted,
  and neural halos are class-sized. Conditional POST first-tap and per-subpixel
  CT biases, plus cache revisions that reject stale bundles.
- macOS 27 SDK build (issue #19), CrossOver 26 `lib64` D3DMetal (issue #15),
  version display (issue #14), external-drive bottles (#11), and Xcode macro
  plugins for the Swift installer.

### Additional v2.6 implementation notes (2026-11-01)

- Optional FSR 4.1.2 Lite Lossy: statically decoded, pinned trained weights;
  native/scalar/SIMD integer backends, whole-frame reuse and panel/installer integration.
- Experimental spatial cadence updates half the 128..2048-pixel tiles with a
  neural halo, explicit ping-pong ownership and separate partial accounting.
- Opt-in Lite POST shared color tiles; noinline read fixes an M5 fast-math
  feedback difference. Default Lite and Exact remain unchanged.
- Optional legacy Lossy fine motion, persistent-change/fade repairs and fast
  Wave32 notes. Conservative history improves selected synthetic scenes but
  costs GPU time; experimental paths are not enabled by default.
- Correct per-subpixel Lite CT biases, data/receipt pins, ABI checks and stale
  cache revision rejection. GPL-trained data is an explicit external fetch.
- CPU suites and classic/Metal 4 native/scalar/SIMD state parity pass.
  Exact replay remains byte-identical to the original HEAD binary.
- Opt-in `int8-lite-lossy-original`: the release's original PRE/BORDER/POST
  shaders (external, statically translated) with exact native INT8 neural
  stages. Production encode matches the original-shader oracle byte for byte
  (output, history, recurrent, scratch) on MPP/SIMD/scalar, classic and Metal 4.
  Run-frame POST reads native-precomputed CNB for the proven 2160/normal/AE
  permutation (4K full frame 36.0 -> 14.9 ms); other permutations and reused
  frames keep the original POST. Still slower than `int8-lite-lossy`; not a default.

See docs/FSR412_LOSSY.md for actual measurements and remaining limitations.

## v2.5 (2026-10-31)

M5 INT8 tuning and the pre-M5 SIMD/Winograd updates in one release.

- M5: register-only CNB/FNB/CT/DS32 chains, per-library GPU layout probes,
  exact cache-contract checks and actual-thread-count pipeline limits.
  Unknown layouts retain the old kernels; FSR4_MPP_OPTIMIZE=0 opts out.
- Isolated FNB64 passes are about 25-26% faster; a complete working-branch
  M5 replay improves about 1.7% Lite, 1.4% Exact and 2.6% on Lossy inference
  frames. These are GPU times, not game FPS or a guaranteed improvement.
- The combined public-release replay, with v2.4 MPP source and the same
  tiled POST on both sides, confirms byte-identical output and the timing
  results in docs/reports/fsr-m5-register-chains-2026-10-31.json.
- Includes the earlier SIMD optimization: vector integer epilogues,
  compact convolved/bypass windows and actual 128-thread pipeline limits.
- Includes exact, bound-checked Winograd F(2x2,3x3) for SIMD CNB16/FNB32,
  with GPU verification and the direct-kernel fallback. Forced-SIMD M5
  replay showed about 14-16% reduction in inference-frame GPU time;
  physical M1-M4 performance has not been measured.
- Synchronizes the pinned dll-2026-10-29 retrained Lossy weights and
  depth-edge speck handling, while retaining the internal lossy2 name.
- The working branch's optional Lite hair filter is represented by the
  public release's existing adjustable pixelization fix; it is separate
  from the exact-safe neural optimizations and off by default.
- The public release retains v2.4's CrossOver 26 support, reversible
  in-place framework patch, installer improvements and tiled POST path.
- Validation includes 744 MPP fast/fallback CPU-oracle cases, full-frame
  classic Metal/Metal 4 byte identity, SIMD/Winograd checks and host tests.
  Slower or non-identical experiments are not included in production.

See docs/FSR_M5_INT8_OPTIMIZATION.md and docs/FSR_PRE_M5_OPTIMIZATION.md
for the methods, scope, safeguards and reproducible commands.

## v2.4 (2026-10-30)

CrossOver 26 support (contributed by @d45h71, #13; fixes #15). FSR 4.1.2
modes, profiles and the panel are unchanged from v2.3.

- CrossOver 26 moved GPTK 3 to `lib64/apple_gptk/external` (and
  `lib64/apple_gptk3/external`). The installer searches those first and keeps
  the `lib/` paths for CrossOver 24/25.
- CrossOver 26's `libd3dshared.dylib` no longer reads
  `D3DMETAL_FRAMEWORK_PATH`: it loads `@rpath/D3DMetal.framework/D3DMetal`
  with `LC_RPATH @loader_path`. The installer therefore patches CrossOver's
  own `Versions/A/D3DMetal` in place, keeps the original next to it as
  `D3DMetal.fsr4-original`, and copies `libfsr4hook.dylib` beside it. Those
  two files are the only changes inside the app; the framework is not
  re-signed, so restoring the original bytes makes it verify again.
- `FSR4_FRAMEWORK` records the patched binary for `restore`. Restore leaves
  the framework patched while another bottle still uses it, removes stale
  backup/hook files when CrossOver was updated in the meantime, and never
  overwrites a framework CrossOver replaced.
- The hook returns before swizzling when `FSR4_ROOT` is unset, so the
  app-wide patch stays inert in bottles that are not FSR 4.
- Install checks write access to `CrossOver.app` before the long build and
  explains the macOS App Management permission.
- CrossOver 24/25 keep the copied-framework redirect (`D3DMETAL_FRAMEWORK_PATH`)
  unchanged.
- FSR4 Installer app: finds `lib64`, recognizes `FSR4_FRAMEWORK` bottles, and
  its step text no longer says "a copy of D3DMetal".
- Tests: lib64 discovery and precedence, mode detection, in-place
  install/restore/update paths, the multi-bottle restore guard, and the
  installer app. Docs updated.

## v2.3 (2026-10-30)

FSR 4.1.2 Lossy with retrained weights and a speck clamp from upstream
`dll-2026-10-29`; Lite and Lossy POST about 10% faster, same picture.

- **Speed** (M5, synthetic 24-frame 1000x648 -> 1712x1112 scene, 6
  interleaved rounds against the v2.2 release with its own weights):
  FSR 4.1.2 Lite 2.56 -> 2.32 ms median, 2.90 -> 2.60 ms mean, P95 5.32 ->
  4.66 ms. FSR 4.1.2 Lossy mean 2.94 -> 2.65 ms, reuse frames 1.41 -> 1.22
  ms, neural frames 3.74 -> 3.60 ms, P95 5.39 -> 4.27 ms. A recorded game
  frame pair (`tc_game_balanced`) agrees: Lite 2.56 -> 2.32 ms, Lossy reuse
  1.42 -> 1.23 ms.

- **FSR 4.1.2 Lossy** (profile `lossy2`, panel label was "FSR 4.1 Lossy").
  New weights for passes 1, 2, 4, 5, 10 and 12, and the upstream rule for
  dark specks in foliage: on frames that reuse inference, POST probes depth
  1-3 cells along each axis; where it jumps by more than 2% and the picture
  moves, the result is clamped to 0.9x-1.5x of history. Upstream counts about
  460 dark specks per frame instead of 3,824 in a recorded Black Myth: Wukong
  clip. Synthetic scenes: +0.3 to +1.4 dB on thin lines, particles and
  moving objects, -1 dB on heavy grain. Brightening is slower: about 3.7
  frames behind against 1.5 before.
- `make lossy2-weights` now downloads the pinned upstream archive (about
  9 MB), extracts the lossy DLL with `bsdtar` and decodes the 18 pinned DXIL
  containers with the vendored `dxc` (`tools/fsr411/lossy412_weights.py`).
  Upstream does not publish these weights as a file. Every step is pinned by
  SHA-256; the DLL is not executed and the weights stay out of this MIT
  repository. The decoder reproduces the published 2026-10-19 weights byte
  for byte from the older DLL. The CrossOver installer refreshes weights left
  by an older release.
- Panel and installer labels: **FSR 4.1.2 Exact** (`exact-fast`) and
  **FSR 4.1.2 Lossy** (`lossy2`). Profile names and saved settings are
  unchanged.
- Faster Lossy and Exact POST, same picture. The CT2D weights are widened
  to half once per threadgroup in threadgroup memory instead of in every
  lane; INT8 values and the half-to-float widening are exact, so every
  float product and sum is unchanged. The Lossy classify and depth-edge
  probes now issue their loads together.
- Faster Lite POST, same picture. Its INT8 CT2D products are float dots
  against a table widened at compile time (every term and partial sum is
  an exact integer below 2^24). A second POST pipeline, `post_tile`, reads
  the nine colour taps from a 28x28 threadgroup tile; the host uses it when
  `ceil(32 * inv_scale) + 6 <= 28` on both axes (render/output up to
  0.6875, Quality and below) and keeps the original POST above that (DLAA).
  The tile is a separate pipeline because a branch between tile and
  texture changed how the compiler contracted the weighted sum.
- Output is byte-identical to v2.2's code for lossy2 (same weights), lossy,
  exact, exact-fast, int8-lite, the pixelization fix and Ultra Performance,
  on i8mpp and simd; the Metal 4 DLL parity test runs the tiled POST.
- Lossy against Lite, both new: mean 2.65 against 2.60 ms; Lite runs an
  even 2.3 ms, Lossy alternates 3.6 ms neural and 1.2 ms reuse frames. On
  the nine synthetic diagnostic scenes Lite scores higher on eight (by 0.6
  to 4.2 dB; thin lines in a pan 29.94 against 25.74 dB); Lossy wins only
  the bar over a moving background (33.60 against 32.85 dB). These scenes
  have no foliage against distant depth, where the speck clamp works.
- The plain `lossy` profile compiles to the same shaders as before.
- Checks: `make test`, `make test-fsr411-gpu` (the CLI suite now pins
  FSR 4.1.1 explicitly; it still assumed the pre-v2.0 default),
  `make test-fsr412-optimization` (classic Metal and Metal 4),
  `make test-fsr411-lossy`, `make test-fsr411-cadence`,
  `tools/fsr411/test_fsr412_ct2d.py` (exact float dot, tile coverage up to
  the host limit),
  the new `tools/fsr411/test_lossy412.py` (decoder round trip on synthetic
  DXIL, reproducible npz, speck rule only in the `lossy2` POST) and
  `test_lossy2.py` with the new weights.

## v2.2 (2026-10-26)

Adjustable FSR 4.1.2 Lite pixelization fix.

- Pixelization fix strength slider next to the checkbox (panel.conf
  `pixelization_strength`, CLI `--pixelization-strength 0..1`). The filter
  floor is `1 - 0.8 * strength`: 0.5 is the v2.1 behavior bit for bit, 0
  selects plain Lite, 1 widens the filter up to about 2.2x. POST reads the
  floor from the unused `pad` frame constant, so moving the slider needs no
  shader rebuild or history reset (cache suffix `_px2`).
- The hook keeps `pixelization_fix` and the strength when it rewrites
  panel.conf.
- Checks: `make test`, `make test-fsr412-optimization` (classic Metal and
  Metal 4); strength 0 equals plain Lite and 0.5 equals v2.1 on all 8
  recorded frames with `i8mpp` and `simd`.

## v2.1 (2026-10-26)

FSR 4.1.2 Lite: pixelization fix and faster M1–M4 path.

- **Pixelization fix** checkbox in the panel, shown when FSR 4.1.2 Lite is
  selected (profile `int8-lite-pixfix`, CLI `--pixelization-fix`). Where the
  network rejects history (moving hair, thin detail) Lite narrows POST's
  current-frame filter so much that half-resolution 2×2 blocks show. The fix
  multiplies the filter's precision by `mix(0.6, 1, history weight)`: up to
  29% wider where history is rejected, unchanged where it is used. Weights,
  network and history are untouched; off by default; no measurable cost.
- **M1–M4 (`simd`) Lite is faster:** its 3×3 convolutions (pass1, pass2,
  pass3, POST CNB) now use the exact integer Winograd kernels FSR 4.1 already
  used. M5 measured with `--simd`: 4.62 → 3.98 ms on the recorded sequence.
  Output stays byte-identical to `--scalar` (recorded, Ultra Performance and
  odd sizes). M1–M4 were not measured on real hardware.
- AMD's driver has no lighter model for GPUs without INT8 matrices: its
  RDNA 2 provider (`ffxProvider_FSR4_Int8_Navi2`) runs the same FSR 4.1 model
  with `dp4a`, which Apple GPUs lack. Lite on `simd` remains the fastest path
  for M1–M4.
- FSR 4.1.2 PRE: translated SPIR-V `powr` exponents are squared correctly;
  `tools/diagnostics/capture_to_testcase.py` converts panel recordings for
  offline replay.
- Checks: `make test`, `make test-fsr411-simd`, `make test-fsr412-optimization`
  (classic Metal and Metal 4).

## v2.0 (2026-10-25)

Added the FSR 4.1.2 INT8 Lite path from the supplied AMD driver libraries.

- The default `int8-lite` profile uses the three-pass Lite graph and a separate
  `fsr412_` shader/native cache. Legacy 4.1.1 profiles remain selectable.
- The panel removes the old Lite mode and names former Lite 2 **FSR 4.1 Lossy**.
  Installation updates the saved panel profile while preserving RCAS and sharpness.
- Static import validates the provider DLL hashes and both 27,392-byte Lite
  initializers without executing the Windows DLL.
- A float32 input-color cache removes repeated PRE/POST transformations.
  Metal pipeline descriptors use the actual threadgroup size. AE/RCAS
  helper selection now matches color space and auto exposure.
- In an interleaved 480-frame M5 replay (864×560 → 1712×1112, RCAS off),
  4.1.2 measured mean 2.70 ms, P99 3.87 ms and maximum 4.93 ms; Lossy 2
  measured mean 2.78 ms and maximum 5.56 ms. These are sampled GPU times,
  not a guaranteed per-frame ceiling. See `docs/FSR412_STABILITY.md`.
- The optimized path is byte-identical to AMD's Lite shaders translated to
  Metal on recorded and synthetic cases, including RCAS and Ultra
  Performance. This fixed wrong Ultra Performance POST quantizer shifts in
  the native model. The Windows DLL itself was not executed; see
  `docs/FSR412_DLL_PARITY.md`.
- Release ZIP/DMG payloads include verified portable Lite data and its
  provenance receipts. The Windows driver DLLs are not included.
- `make test-settings`, input/math/layout checks, CLI and Metal compilation
  pass on the updated tree.

## v1.9 (2026-10-21)

CrossOver release of the FSR 4.1.1 stack with the Lite 2 profile.

- Modes in the panel: FSR 4.1 (Exact), FSR 4.1 Exact Fast, FSR 4.1 Lite
  (`lossy`, default), FSR 4.1 Lite 2 (`lossy2`), and FSR 4 for comparison.
- Lite 2 uses the six trained integer layers from upstream
  `dll-2026-10-19`. Its weights are GPL-2.0-or-later upstream data and are not
  vendored into this MIT tree: `make lossy2-weights` fetches one pinned file
  into `build/fsr411_lossy2/` and checks its SHA-256. The panel shows the mode
  once those weights exist.
- No code changes since v1.8, which introduced Lite 2; this is a fresh
  release build of the same source.

Checked with `make test` (input, settings, math, layout and cache suites),
`make test-settings` including `environment-lossy2`, and a Lite 2 run on the
recorded sequence: 6.1 ms for a full frame, 2.0 ms when inference is reused,
4.2 ms mean over the run.

## Older releases

`crossover-v1.0` through `crossover-v1.8` are tagged in this repository. v1.8
added the Lite 2 profile; v1.1 to v1.7 were the FSR 4.1 port, its panel and
CrossOver packaging fixes; v1.0 was the first FSR 4.1-only package.

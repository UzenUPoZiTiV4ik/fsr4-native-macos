# FSR 4.1.2 Lite on Apple M5

The tables measure GPU time for upscaling one frame. A game also spends
time rendering the input, presenting frames and doing CPU work. FPS depends
on which of those limits the frame rate.

## Wide Direct Color through Native AA

Full-grid Lite can now avoid the RGBA32Float colour cache above 68.75%
on Apple GPU family 10 and newer. PRE loads 20×20 texels with 256 lanes
and POST loads up to 38×38. Both keep the original FP32 transform.

| Input | Output | Scale | Previous Lite (ms) | Wide (ms) | Time saved |
| --- | --- | --- | ---: | ---: | ---: |
| Gameplay 1280×720 | 1707×960 | 75% | 2.244 | 1.930 | 14.0% |
| Gameplay 1280×720 | 1542×867 | 83% | 1.961 | 1.614 | 17.7% |
| Gameplay 1280×720 | 1280×720 | Native AA | 1.515 | 1.163 | 23.2% |
| Synthetic 1920×1080 | 1920×1080 | Native AA | 3.174 | 2.142 | 32.5% |
| Synthetic 2560×1440 | 2560×1440 | Native AA | 5.697 | 3.996 | 29.9% |
| Synthetic 3840×2160 | 3840×2160 | Native AA | 12.766 | 8.751 | 31.5% |

On an M5 running macOS 27.0.1, the native INT8 MPP runtime compiled MSL
on device. We compared against the shader bundle from `0f0abd4`. Each
path had its own history. Classic Metal GPU timestamps exclude readback
and compilation. The order alternated after 16 warmup frames per path.
Values are medians of six run medians.

* The same eight gameplay recordings (eight frames each) ran at three
  output sizes with auto exposure and RCAS 0.395. At the original 1080p
  output both versions kept the smaller tiles (2.281 vs 2.297 ms).
* Synthetic runs used `bench_gpu.h`, seed `0x2451`, varying jitter, neutral
  exposure and no sharpening. Each run measured 96, 64 or 40 frames in
  increasing order of output size. At 4K Native AA the removed texture
  held 126.56 MiB of texels and Metal reported 128.5 MiB allocated.
* Across classic Metal and Metal 4, all 1,192 frame comparisons matched
  byte for byte, including PRE reprojection, output, history, recurrent
  state and exposure. 872 exercised wide tiles. The rest covered smaller
  tiles and fallback. Inputs included gameplay, six small landscape
  photos, synthetic scenes through 4K and boundary cases.

The runtime checks both axes against the output rounded up to eight.
It requires absolute jitter at most one pixel per axis. The cache remains
available for larger inputs, potential in-place POST writes and unavailable
wide pipelines. Older v5 bundles keep their existing paths. Regenerate
the shader bundle once to enable the new kernels.

Set `FSR4_LITE_WIDE_COLOR=0` before launch to disable just this extension.
Disabling `FSR4_LITE_DIRECT_COLOR`, `FSR4_LITE_PRE_TILE` or
`FSR4_LITE_POST_TILE` with `0` also disables wide tiles. For a local
comparison, run the CLI with the same input and compare `gpu_mean_ms`.

```sh
tools/bin/gen_testcase out/wide-input quality 1440 810 1920 1080 8
FSR4_LITE_WIDE_COLOR=0 tools/bin/fsr4mac out/wide-input out/previous --fsr-version 4.1.2 --profile int8-lite --bench 10
FSR4_LITE_WIDE_COLOR=1 tools/bin/fsr4mac out/wide-input out/wide --fsr-version 4.1.2 --profile int8-lite --bench 10
```

## Original Direct Color and Fast Beta

| Mode | Render to output | Before (ms) | After (ms) | Time saved | Temporary textures saved (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Lite | 1280x720 to 1920x1080 | 2.632 | 2.416 | 8.2% | 14.06 |
| Lite | 1706x960 to 2560x1440 | 4.701 | 4.274 | 9.1% | 24.99 |
| Lite | 2560x1440 to 3840x2160 | 10.531 | 9.590 | 8.9% | 56.25 |
| Fast Beta | 1192x776 to 2048x1328 | 2.954 | 2.893 | 2.1% | 23.35 |
| Fast Beta | 1024x640 to 2048x1280 | 2.754 | 2.644 | 4.0% | 18.90 |
| Fast Beta | 864x560 to 1712x1112 | 2.139 | 2.093 | 2.2% | 15.08 |
| Fast Beta | 1000x648 to 1712x1112 | 2.234 | 2.119 | 5.2% | 17.58 |

### What changed

* **Lite** applies the same FP32 colour transform while loading the PRE
  and POST tiles. Both footprints must fit. With the original 16×16 and 28×28 tiles,
  the ratio of render to aligned output size must be at most 0.6875 on
  both axes and absolute jitter must be at most one pixel per axis.
* **Fast Beta** uses the Lite network with a reduced grid. When its final
  pass has a separate RGBA16F colour texture, PRE can read the original
  input directly. It also skips writing a virtual-resolution history copy
  that the final pass never reads. Reused frames keep the same processing.
* Both paths use the existing weights, filter, precision and frame cadence.
  Texture savings count 16 bytes per render pixel plus 8 bytes per virtual
  grid pixel in Fast Beta, before allocation alignment.

Selection is automatic for optimized linear input on Apple GPU family 10
and newer. Full-grid Lite Lossy and earlier GPU families keep their existing
paths. Bundles without direct kernels work with `--no-compile` and use the cache.
Allow compilation once per variant to generate the optional kernels.

### Measurement and validation

Apple M5, macOS 27.0.1, Apple Metal compiler 32023.922, native INT8 MPP,
classic Metal GPU timestamps. The paths ran interleaved with independent history and
the same input from `tools/bench/bench_gpu.h` (seed `0x2451`, varying jitter).
The baseline used the cached shader bundles saved before the change.
Each run used 16 warmup frames per path, then 128, 96 or 48 measured frames
for Lite in increasing output size, or 144 frames for Fast Beta. No stage
counters or readbacks ran inside the timer.

The table shows the median of three run medians. Lite used individual frames
with neutral exposure and sharpening off. Fast Beta used the mean time per
frame in each consecutive group of four to include three neural passes and
one reuse. Grid selection was automatic, with reversed depth, auto exposure,
10-bit history, automatic skip rules and RCAS at 0.303.

In a separate check, eight local gameplay recordings of eight frames each
were replayed at 1280x720 to 1920x1080. Inputs were converted to the CLI
formats (RGBA16F colour, RG16F motion, R32F depth). Each sequence started
with a reset. Lite used the recorded 0.395 sharpness and Fast Beta used
0.303. All 64 RGBA16F outputs per mode matched the original CLI and cached
shaders from before the change, byte for byte. The recordings stay local.

## Compare on another machine

With the model imported and Metal Toolchain available, run the GPU tests
for output, temporal state, frame reuse and transitions back to the cache
on classic Metal and Metal 4. For a quick timing comparison on a different
fixture, run the two CLI commands below and compare `gpu_mean_ms` in the
two `run.json` files.

```sh
make test-fsr412-optimization test-fsr41x-rg-gpu
tools/bin/gen_testcase out/direct-input quality 1280 720 1920 1080 8
FSR4_LITE_DIRECT_COLOR=0 tools/bin/fsr4mac out/direct-input out/cached --fsr-version 4.1.2 --profile int8-lite --bench 10
FSR4_LITE_DIRECT_COLOR=1 tools/bin/fsr4mac out/direct-input out/direct --fsr-version 4.1.2 --profile int8-lite --bench 10
```

For Fast Beta, use `--profile int8-lite-lossy --reduced-grid --frame-skip 4 --rg-fast-history`
in both commands. Run without `--bench` to compare each pair of `fNN_out.bin` files.

## Native Lite CNB and DS16 fusion

This additional optimization is independent of the Direct Color results above.
The standard INT8 Lite MPP path on Apple GPU family 10 checks the 32×2 CNB
and 16×1 DS16 layouts at startup. The probe sends unique IDs through the
same lane shuffles as the fused kernel and verifies every 2×2 tap. On a
matching graph the kernel keeps the rounded CNB output for CT and forwards
those same bytes to DS16, saving one dispatch and a scratch read. Both
encoder APIs bind the original DS16 parameters at buffer 3.

Set `FSR4_LITE_FUSE_DS16=0` before creating the session to compare against
separate passes. Disabling MPP tuning also disables fusion. Unsupported
layouts, Ultra Performance, Lossy and failed fused pipeline creation keep
the separate passes. The log prints `FSR Lite MPP: fused CNB + DS16` when
the runtime selects this path.

On M5, 596 frames per API matched e3b5d22 bit for bit, including temporal
state. For 64 recorded 1280×720 inputs with auto exposure and RCAS 0.395,
12 series per output gave median GPU time savings of 0.69% at 1280×720,
2.38% at 1542×867, 0.99% at 1707×960 and 1.84% at 1920×1080.
Each series compares median times after 16 warmup frames with alternating
execution order. Fusion won 34 of 48 series. These small differences vary
with GPU load.

## Row products and the Lite POST projection

Two more changes use the neural accelerators on Apple GPU family 10:

- Interior tiles of CNB and FNB, in Lite and Full, compute the 3×3
  convolution as three accumulating 48-wide matrix products. Edge tiles
  keep `convolution2d`.
- Lite POST multiplies 32 cells per SIMD group by the final projection in
  one operation, then routes the products with two shuffles. The generated
  `post_direct_mpp` and `post_wide_mpp` stages write the original filter's
  FMA placement out by hand to keep its rounding.

The startup probe checks both layouts. Without the POST layout the runtime
keeps `post_direct` and `post_wide`. Set `FSR4_LITE_POST_MPP=0` before
creating the session to compare. HDR colour spaces and the pixelization fix
keep the existing POST and gain only from the network change. Regenerated
Lite graphs contain the new stages, so rebuild the host together with them.

Output, history, reprojected colour, recurrent state and exposure matched
7c477e8 byte for byte on M5: eight recordings of eight 1280×720 frames, Lite
and Full, Metal 3 and Metal 4. One recording also matched at four output
sizes in Lite, and in Ultra Performance, colour spaces 1-3 and Reduced Grid
in Lite and Full.

On one recording, 21 paired series gave these median GPU time savings:

| Profile | Output | Saving | Series won |
|---|---|---:|---:|
| Lite | 1280×720 | 6.6% | 21/21 |
| Lite | 1920×1080 | 6.7% | 19/21 |
| Full | 1920×1080 | 4.8% | 15/21 |

These numbers cover the upscaler only, vary with GPU load and were not
measured in a running game.

# M5 results for the FSR4Mac 4.8.0 preview

The preview combines the [earlier Lite and Fast Beta changes](lite-direct-color-m5.md)
with selected optimizations from [#46](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/46)
(`35b751b`) and the manager from [#49](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/49)
(`a0a12fb`). The comparison starts at `8e154a3`, before **both** sets of optimizations.

## What survived integration

- Lite reads colour directly in PRE and POST when both tiles fit. Fast Beta
  skips the extra FP32 colour cache and the unused virtual history copy when
  eligible. The packaged `pre_direct`, `post_direct` and `pre_rg_direct` shaders
  matched the earlier Lite sources byte for byte on the 1080p variants tested.
- Full uses tiled depth reads and optimized POST, including an MPP projection
  when supported. Only Full may use `post_direct` to write a sub-rectangle.
  The Lite shader of the same name has different input and output semantics.
- The M5 path uses bounded rounding and packing, plus INT8 MPP heads for
  eligible reduced grids. The standard paths remain available for fallback.
- Sharpening from history (#30) and the Lite integer history shortcut (#39)
  lost their A/B comparisons. Tensor PRE (#40), wider passes and the alternate
  RG resolve (#43-45) were left out after experimental combinations changed
  output or temporal state. A combined test cannot attribute a mismatch to
  each individual patch.

## GPU time per upscaled frame

Apple M5, macOS 27.0.1, on battery. Times are in milliseconds. Lower is better.
The middle column shows the saved local version with direct colour, just before
PR integration. Savings compare the **original** and **preview** medians.
Wins count runs where the preview beat the original. Game FPS was not measured.

| Mode | Render to output | Original | After direct colour | Preview | Time saved | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full | 1280x720 to 1920x1080 | 4.6540 | 5.0037 | 3.9525 | 15.1% | 3/3 |
| Lite | 1280x720 to 1920x1080 | 3.0957 | 2.9456 | 2.8810 | 6.9% | 3/3 |
| Full RG | 1280x720 to 1920x1080 | 3.2041 | 2.6340 | 3.0256 | 5.6% | 3/3 |
| Lite RG | 1280x720 to 1920x1080 | 2.9425 | 2.7436 | 2.4473 | 16.8% | 3/3 |
| Fast Beta | 1024x640 to 2048x1280 | 3.1775 | 3.0152 | 2.9758 | 6.3% | 2/3 |
| Fast Beta | 1192x776 to 2048x1328 | 3.4114 | 3.3093 | 3.0415 | 10.8% | 2/3 |
| Lite | 1706x960 to 2560x1440 | 5.4771 | 4.6876 | 4.4496 | 18.8% | 3/3 |
| Lite | 2560x1440 to 3840x2160 | 13.4477 | 13.0660 | 11.7597 | 12.6% | 3/3 |

The laptop was in use. Even the two builds with identical Full rendering code
show appreciable variation. The preview beat the original in all three runs
for each Full and Lite case. Both Fast Beta cases lost one run. For Full RG
the preview was slower than the intermediate build in two runs. That intermediate
build and the original use the same Full RG code. The data do not establish a
consistent improvement over the intermediate build in that mode.

<details>
<summary>Raw run medians in ms, ordered as original / direct colour / preview</summary>

| Mode | Render to output | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- |
| Full | 1280x720 to 1920x1080 | 6.0279 / 5.0382 / 4.6829 | 4.6540 / 4.4228 / 3.9525 | 4.3548 / 5.0037 / 3.8105 |
| Lite | 1280x720 to 1920x1080 | 3.1750 / 2.9284 / 2.9754 | 3.0709 / 2.9456 / 2.1893 | 3.0957 / 2.9973 / 2.8810 |
| Full RG | 1280x720 to 1920x1080 | 3.3018 / 3.3320 / 3.0256 | 3.0795 / 2.6340 / 3.0321 | 3.2041 / 2.5204 / 3.0111 |
| Lite RG | 1280x720 to 1920x1080 | 2.8949 / 2.7436 / 2.4473 | 2.9425 / 2.7628 / 2.5163 | 2.9803 / 2.5152 / 2.2017 |
| Fast Beta | 1024x640 to 2048x1280 | 3.2160 / 2.8570 / 3.0202 | 2.5295 / 3.0152 / 2.9758 | 3.1775 / 3.6804 / 2.4296 |
| Fast Beta | 1192x776 to 2048x1328 | 3.0844 / 3.3173 / 3.1187 | 3.4654 / 3.3093 / 2.9220 | 3.4114 / 3.2788 / 3.0415 |
| Lite | 1706x960 to 2560x1440 | 5.4771 / 4.6876 / 5.0550 | 5.6272 / 4.8871 / 4.0700 | 5.0572 / 4.4689 / 4.4496 |
| Lite | 2560x1440 to 3840x2160 | 13.7243 / 13.0660 / 12.2818 | 12.5562 / 11.5572 / 11.0299 | 13.4477 / 13.1077 / 11.7597 |

</details>

Each build ran its own renderer with independent history on a shared classic Metal
queue. The preview read shaders and models from the app's `NativeRuntime`.
The input came from [bench_gpu.h](../../tools/bench/bench_gpu.h), seed `0x2451`,
with varying jitter, reversed depth and render-resolution motion. The test
interleaved the three builds, rotated their starting order between runs and
used 16 warmup frames followed by 72 measured frames per build. Each run took
the median of 18 four-frame averages. The table uses the median of three runs.
The GPU timer excluded readbacks and stage counters. On the first eight frames
and the final frame, output, history, recurrent state and auto exposure matched
byte for byte in all eight cases.

The 1080p RG timing rows use **16-bit history and no skips**. Full, Lite and these
RG rows use neutral exposure with sharpening off. Fast Beta uses Lite RG with
10-bit history, auto exposure, RCAS 0.303 and one skipped inference in four.
The capture checks below cover the manager's 10-bit RG defaults separately.

## Image and cadence checks

The original CLI from `8e154a3` with its own shader cache and the current CLI
with the preview's packaged shaders replayed eight local recordings. Each
sequence started with a reset and contained eight 1280x720 inputs upscaled
to 1920x1080. All **320 RGBA16F outputs matched byte for byte**. Backend,
reset decisions, grid dimensions and per-frame inference reuse matched too.

| Mode | RCAS | History for RG | Reused frames | Matched |
| --- | ---: | --- | ---: | ---: |
| Full | 0.395 | n/a | 0 | 64/64 |
| Lite | 0.395 | n/a | 0 | 64/64 |
| Full RG | 0.395 | 10-bit | 0 | 64/64 |
| Lite RG | 0.395 | 10-bit | 0 | 64/64 |
| Fast Beta | 0.303 | 10-bit | 16 | 64/64 |

A separate stage trace of one recording verified that `prepare_color` went
from eight calls to zero for Lite, and six to zero for Fast Beta, in both
the earlier and packaged builds. Fast Beta kept the distinct `rg_prepare_color`
stage on all eight frames. The preview ran `rg_heads_mpp` on six neural frames
and `rg_warp_features` on the other two. Full ran `post_mpp` on all eight.
These checks cover the recorded inputs and the tested GPU. They do not establish
pixel identity in every game or on other devices.

## Repeat the checks

Use a separate saved baseline tree with its original CLI, imported models and
matching compiled shader cache. Build the current CLI and [manager preview](../NATIVE_RUNTIME.md#manager-build).
The [replay tool](../../tools/diagnostics/compare_capture_replays.py) accepts linear
Quality recordings with fixed dimensions and sharpening. It converts FP32
colour and motion to the CLI's half-float textures and keeps depth in FP32.
The captures remain local. No game or bottle setup is required for replay.

```sh
make tools/bin/fsr4mac
python3 tools/diagnostics/compare_capture_replays.py /path/to/baseline \
  dist/preview/FSR4Mac.app dist/crossover/captures/*/
make test-fsr412-optimization test-fsr41x-rg-gpu
make test-fsr411-mpp-fast test-fsr411-mpp-runtime
codesign --verify --strict --deep dist/preview/FSR4Mac.app
bash tests/installer/mfxswitch/test.sh dist/preview/FSR4Mac.app
bash tests/installer/mfxswitch/live_modes.sh dist/preview/FSR4Mac.app
```

Both MPP suites passed 372 optimized and 372 forced fallback cases each.
With Metal 32023.922 on macOS 27, targeting macOS 26 for the offline test
returned a layout mask of `0x00` even on the original code. Targeting the host
major version restored `0xff`, matching the on-device compiler. The two local
test libraries now use the host target. The app still targets macOS 26.

# v4.2 optimization A/B on Apple M5

Baseline: `9700006`, rebuilt in a separate tree with the same model and shader inputs. Candidate: the working tree. macOS 27.0.1 (26A434), Low Power Mode off. These are timings of the upscaler, frame generator or host encode, not FPS in a game. [Per-run medians, fixture hashes and quality measurements](v42-anr-fsr412-m5.json).

| Workload | Scope | Before (ms) | After (ms) | Time change |
| --- | --- | ---: | ---: | ---: |
| ANR 2x, Rosetta x86_64 | CPU encode | 0.374 | 0.047 | -87.3% |
| ANR 2x, native arm64 | CPU encode | 0.261 | 0.045 | -82.9% |
| ANR 2x, PQ10 1080p, MPP | GPU | 2.960 | 2.927 | -1.1% |
| ANR 3x, PQ10 1080p, MPP, both outputs | GPU | 4.379 | 4.321 | -1.3% |
| ANR 2x, PQ10 1080p, MPP off | GPU | 3.284 | 3.250 | -1.0% |
| FSR 4.1.2 Lite, 720p to 1080p | GPU | 2.201 | 2.209 | +0.4% |
| Lite Lossy, full / reuse, 720p to 1080p | GPU | 2.285 / 1.100 | 2.218 / 1.039 | -3.0% / -5.6% |
| Lite, 1440p to 2160p | GPU | 8.243 | 8.237 | -0.1% |
| Lite Lossy, full / reuse, 1440p to 2160p | GPU | 9.083 / 4.226 | 8.708 / 4.038 | -4.1% / -4.5% |

## Scope and reproduction

Alternate whole builds in `A B B A A B B A` order, with no competing GPU benchmark. Aggregate the four run medians for each build by median. Both the ANR binary and the prepared runtime must come from the respective revision. Full and reused FSR frames are separate populations; the median of a 50:50 mix can fall between the two modes and is not a useful estimate of either cost.

- CPU: `build/anr_tools/anr_live_test "$PWD" "$RUNTIME" classic --bench-cpu`, same benchmark source compiled against each implementation. 8 warmups and 96 measured calls to the actual MetalFX interpolator, checked for fallback. Queue submit and GPU wait are **outside** the timer. Build with `-arch x86_64` and run with `arch -x86_64` for Rosetta.
- ANR GPU: `ANR_FRAME=1 build/anr_tools/anr_replay "$RUNTIME" "$INPUTS" "$NEW_OUT" 96 0.5 '' 1 1920 1080`, 8 warmups, fixed pre-primed pair. Set `ANR_3X=1` for two generated outputs, `FSR4_ANR_MPP=0` for the portable path. This harness does not run the game-facing manifest lookup.
- FSR GPU: `build/tests/fsr412_modes_ab "$PWD" --bench 32 --size 1280 720 1920 1080 --report "$OUT"`. For 4K use `--bench 12 --size 2560 1440 3840 2160`. Two warmup cycles, eight frames per cycle, modes interleaved, no diagnostic readbacks or per-stage counters.

## Quality and selection

- `testcase_quality_720to1080`: both RGBA16F output frames in ordinary Lite matched the baseline byte-for-byte on native MPP and forced SIMD. Lite Lossy uses an RGBA16F prepared-color cache instead of RGBA32F: RGB PSNR at unit peak was 49.01 / 49.31 dB on the full / reused frame. The largest absolute channel differences were 0.095 / 0.112 in linear RGB. This is not a claim of lossless or perceptually identical output. The cache saves 8 bytes per render pixel (7.03 MiB at 1280x720; 28.13 MiB at 2560x1440).
- ANR gather retains FP32 bilinear fractions. Both pipelines reported 16,144 bytes of static threadgroup memory (was 22,544). Against the first reference run, across four candidate runs the largest 2x difference was 1/1023 in two of 6,220,800 RGB channels; both 3x outputs matched on this fixture. Atomic accumulation order need not be identical on other inputs.
- The 16x16 single-pixel POST was slower and its untiled variant failed strict parity. The shipped 32x32 POST passes tiled/untiled comparison for Lite, Lossy and new-look. The alternative SIMD Winograd staging/store/chunk changes were not shipped: the full candidate was 42.2% slower in the paired forced-SIMD Exact benchmark. No physical M1-M4 measurements were made. ANR also keeps its original non-MPP convolution.

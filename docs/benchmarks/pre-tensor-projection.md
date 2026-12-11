# Single-multiply PRE projection

The experimental Metal 4 shader replaces the 32-term FP16 scalar projection with one 8 × 16 × 32 tensor multiply and FP32 output on Apple GPU family 10. It preserves the bias, INT8 conversion, and scratch address formulas. Complete 16 × 16 workgroups use the tensor path. Partial workgroups keep the scalar path. Full Reduced Grid uses the Full shader and initializer at the internal grid size. Lite uses the same tensor helper with its own weights and tiled PRE shader.

The shader is enabled by explicitly staging a separate cache. The stock compiler and application defaults continue to use scalar PRE.

## M5 results from the v4.4 experiments

Timing used synthetic mixed motion at 1280 × 720 to 1920 × 1080 and 1706 × 960 to 2560 × 1440. PRE savings are median paired stage deltas from 14 non-reset pairs. Full-frame changes are medians of three paired block-mean changes. Timing ran without stage profiling or per-frame readback, with stage samples collected separately.

| Mode | PRE savings at 1080p | PRE savings at 1440p | Full-frame change at 1080p | Full-frame change at 1440p |
| --- | ---: | ---: | ---: | ---: |
| Full | 58.1 µs | 119.2 µs | −2.41% | −2.46% |
| Lite | 109.1 µs | 151.1 µs | −4.09%, inconclusive | −2.52% |
| Full Reduced Grid | 29.1 µs | 29.4 µs | −0.30%, inconclusive | +1.96% |

Final state differed in the benchmark blocks. Full Reduced Grid saved PRE time at both resolutions while total frame time increased at 1440p.

The [Full operation-level results](fsr411-m5-pre-tensor-accuracy-v44.json) compare both GPU paths against exact sums using the model's FP16 weights. For synthetic PRE-like inputs, the tensor result was closer on 32,455 of 32,768 sums, versus 121 for scalar, with 192 ties. Mean absolute error fell from 1.70e−5 to 3.33e−8. Worst-case absolute error fell from 1.22e−4 to 4.36e−7. Both paths passed all 512 basis tests. The tensor path reached exact zero in all 256 cancellation cases, versus 230 for scalar.

The accuracy probe supplies identical packed FP16 features to both paths and measures the sums before bias and INT8 quantization. Results describe projection arithmetic on the supplied fixtures. Temporal image quality and accuracy on Lite weights require separate measurements. The v4.7 port compiled for both tested tiers and models. Its GPU results are pending.

## Reproduce on v4.7

First import the standard Lite model and shader sources into the checkout's build directory. Prepare stock caches, then stage the candidate.

```sh
for tier in 1080 2160; do
    python3 tools/fsr411/compile_fsr411.py --root . --builddir build --res "$tier" \
        --depth-inverted 1 --low-res-mv 1 --auto-exposure 0 --optimize 1 \
        --profile exact-fast --external-post-cnb 1 --post-cnb-alias 1
    python3 tools/fsr412/compile_fsr412.py --root . --builddir build --res "$tier" \
        --depth-inverted 1 --low-res-mv 1 --auto-exposure 0 --optimize 1 --external-post-cnb 1
    python3 tools/fsr411/gen_fsr411_native.py --tier "$tier" --preset normal --profile exact \
        --outdir "build/fsr411_native_$tier"
    python3 tools/fsr412/native_model.py --root . --tier "$tier" --preset normal --profile int8-lite \
        --outdir "build/fsr412_native_$tier"
    full="fsr411_\${tier}_di1_lm1_jm0_cs0_ae0_o1_fast_pc1_ca1"
    lite="fsr412_\${tier}_di1_lm1_jm0_cs0_ae0_o1_up0_pc1_v5"
    python3 tools/bench/stage_pre_projection.py "build/$full" "build/pre-tensor-candidate/$full" \
        third_party/fsr411/initializers.bin
    python3 tools/bench/stage_pre_projection.py "build/$lite" "build/pre-tensor-candidate/$lite" \
        build/fsr412_model/initializers-lite.bin
    ln -s "../fsr411_native_$tier" "../fsr412_native_$tier" build/pre-tensor-candidate/
done
python3 tools/fsr412/rg_heads_weights.py --root . --model full --preset normal \
    --output build/rg_heads_full_normal.bin
ln -s ../rg_heads_full_normal.bin build/pre-tensor-candidate/
```

Run the arithmetic probes, interleaved timing, and classic and Metal 4 finite-state checks. The timing fixture uses the v4.7 benchmark's deterministic motion input. Each timing block uses four measured cycles with five seconds idle between blocks. Validation checks output and history for finite values and records whether byte parity holds. Full Reduced Grid must stay active at identical grid dimensions in both arms.

```sh
bash tools/bench/check_pre_projection.sh
```

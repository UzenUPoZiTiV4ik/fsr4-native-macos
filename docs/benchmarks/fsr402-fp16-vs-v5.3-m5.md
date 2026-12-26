# From FSR 4.0.2 FP16 to v5.3 on M5

The September port of FSR 4.0.2 and the v5.3 models, measured on 26 December 2026 in one
session with the same input. [Raw round means](fsr402-fp16-vs-v5.3-m5.json) ·
[Poster](../images/optimization.png)

GPU time per upscaled frame, 1280x720 to 1920x1080. Lower is better.

| Model | Median | Run 1 / run 2 | Range of rounds | Against FP16 |
| --- | ---: | ---: | ---: | ---: |
| FSR 4.0.2, FP16 shaders | 16.29 ms | 15.44 / 17.74 | 15.40-18.26 | 1× |
| FSR 4.0.2, native INT8 | 6.39 ms | 6.35 / 6.58 | 6.04-7.45 | 2.6× |
| Full (FSR 4.1.1) | 3.93 ms | 3.88 / 4.14 | 3.75-4.41 | 4.1× |
| Full RG | 2.76 ms | 2.72 / 2.82 | 2.55-3.26 | 5.9× |
| Lite (FSR 4.1.2) | 2.50 ms | 2.41 / 2.66 | 2.34-2.88 | 6.5× |
| Lite RG | 2.32 ms | 2.24 / 2.38 | 1.96-2.49 | 7.0× |

## What the numbers mean

- The 7× combines better kernels with newer models. Only the first step, from 16.29 to
  6.39 ms, keeps the same FSR 4.0.2 model. Lite is a smaller AMD network, and Reduced Grid
  runs it on fewer pixels, which costs some fine detail.
- They cover upscaling only. Game FPS depends on the rest of the frame.
- They apply to M5. The FP16 row uses general GPU shaders, and the others use the
  M5's INT8 matrix hardware. M1-M4 run different kernels.
- Absolute times change with GPU clocks and input. A September session measured 12.7 ms for
  FP16 and 5.57 ms for INT8. Compare only rows from the same session.
- FP16 is not the slowest route we had. The first INT8 build emulated integer math
  and took 47.5 ms in a [September test](../STATE.md).

## Method

Fanless MacBook Air M5 (Mac17,4), macOS 27, charging at 7-9% battery, Low Power Mode off.
The code is commit `f7213ec`, the source of v5.3, which still contains the old models.
Auto exposure on, sharpening off, no skipped frames, 10-bit history for Reduced Grid.

The FP16 model needs its own process, so the runs alternated: FP16, INT8, INT8, FP16. The
INT8 process interleaved its five models frame by frame. Every run warmed up for 25 seconds and
measured six rounds of 64 frames per model. The table shows the median of the 12 round means.
The first pair ran cool and the second under mild thermal pressure. Lite RG was 6.9 and 7.4 times faster
than FP16 in the two pairs.

A third pair was interrupted partway and is not included. By then the Mac was hot, and all
models ran slower.

```sh
make build/tests/fsr_modes_thermal
build/tests/fsr_modes_thermal "$PWD" --legacy --simd --only fsr4-legacy --warmup-seconds 25 --report build/fp16.json
build/tests/fsr_modes_thermal "$PWD" --legacy --only fsr4-legacy,exact-fast,full-rg,int8-lite,lite-rg --warmup-seconds 25 --report build/int8.json
```

`--legacy` needs the FSR 4.0.2 weights. Redraw the poster from the JSON with
`swift docs/posters/optimization/poster.swift`.

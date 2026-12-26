# FSR4Mac

**AMD FSR 4 for Mac games, even when they only offer MetalFX or DLSS.**
Set up a game once, then switch upscalers while you play.

**[Download for Mac](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/download/crossover-v5.3/FSR4-Installer-v5.3.dmg)** · [Set up a game](docs/PLAY.md) · [What's new in v5.3](docs/releases/v5.3.md) · [Инструкция на русском](docs/GUIDE.md)

![FSR 4 upscaling on a Mac now runs 7 times faster. GPU time per frame on M5: FSR 4.0.2 FP16 16.3 ms, native INT8 6.4 ms, Full 3.9 ms, Lite with Reduced Grid 2.3 ms.](docs/images/optimization.png)

At 60 FPS a game has 16.7 ms for each frame. The FP16 version we started with in September
needs almost all of it on an M5. The fastest mode in v5.3 needs 2.3 ms. [How we measured](docs/benchmarks/fsr402-fp16-vs-v5.3-m5.md)

## Get started

1. **[Download FSR4Mac](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/download/crossover-v5.3/FSR4-Installer-v5.3.dmg)** and move it to **Applications**.
2. Open it and click **Setup** next to your game, or **Install** next to a CrossOver bottle.
3. In the game's graphics settings, choose the upscaler from this table.

| Where you play | Choose in the game |
| --- | --- |
| Native Mac games, including Steam | **MetalFX Temporal** |
| Windows games through NotProton or CrossOver | **DLSS Super Resolution** |

You need **Apple Silicon** and **macOS 26 or later**. From v5.3 on, the app [updates itself](docs/PLAY.md#updates).

The game must allow external libraries, and Windows games need a compatibility tool that
translates DLSS to MetalFX. We tested v5.3 with synthetic GPU tests but not in real games yet.
If something breaks, [tell us](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/issues).

![The FSR4Mac launcher with a list of Steam games next to the small panel that shows FPS, upscaler, frame generation and sharpness.](docs/images/app.png)

*The launcher sets up your games. In CrossOver, the panel changes settings while you play. The games and FPS here are examples.*

## Pick a model

GPU time per frame on an M5, 720p to 1080p. Lower is better.

| Model | Time | Best for |
| --- | ---: | --- |
| **Full** | 3.9 ms | Image quality |
| **Full RG** | 2.8 ms | Most of Full's look for less GPU time |
| **Lite** | 2.5 ms | Speed |
| **Lite RG** | 2.3 ms | The lowest GPU time |

RG means Reduced Grid. The network works on fewer pixels, so fine detail can look a little
softer. These times cover upscaling only, not game FPS. [Hardware and backends](docs/HARDWARE.md)

You can also switch to the system MetalFX in the same scene to compare. Experimental
[ANR frame generation](tools/anr/README.md) adds 2× and 3× modes and needs a separate build.

## For developers

[Add FSR 4 to a launcher, recompiled game or emulator](docs/INTEGRATION.md). On macOS your
renderer can keep using MetalFX. For iOS, the app bundle includes a static library, headers
and upscaler resources.

[Build and benchmark](docs/DEVELOPMENT.md) · [CrossOver source install](tools/crossover/INSTALL.md) · [MFXSwitch](docs/MFXSWITCH.md) · [Benchmark methods](BENCHMARK.md) · [M5 image checks](docs/benchmarks/m5-pr-integration.md) · [Lite parity](docs/FSR412_DLL_PARITY.md) · [Release history](CHANGELOG.md)

## Credits

Thanks to [pikandchute](https://github.com/pikandchute) for the
[manager](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/49)
and [M5 optimizations](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/46)
adapted for v5.0.

The Lossy network follows the numerical policy of the
[FSR 4 performance project](https://github.com/zgauthier2000/fsr4-shader-performance-overrides)
(`dll-2026-10-07`), implemented independently from MIT sources.
[Model sources](third_party/fsr411/README.md) · [Quality improvements](docs/FSR411_QUALITY_UPDATE.md)

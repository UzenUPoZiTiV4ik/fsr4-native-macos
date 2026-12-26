# FSR4Mac

Use AMD FSR 4 on your Mac even when the game only offers MetalFX or DLSS.
Choose **Full** for image quality or **Lite** for speed. Set up each game
once and keep launching it from Steam or CrossOver.

**[Download v5.3 for Mac](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/download/crossover-v5.3/FSR4-Installer-v5.3.dmg)** · [All downloads](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/tag/crossover-v5.3) · [Game setup](docs/PLAY.md) · [Upgrade guide](docs/releases/v5.3.md#upgrading)

Move **FSR4Mac** into Applications before setting up games. From v5.3 on, the app
[updates itself](docs/PLAY.md#updates). If you used the v4.7 CrossOver installer,
reinstall the integration in each configured bottle.

**Apple Silicon · macOS 26 or later.** The built app includes both models.
Running it requires neither developer tools nor Python.

## Which games work?

| Where you play | What to look for in the game |
| --- | --- |
| Native Mac games, including Steam | **MetalFX Temporal** upscaling |
| Windows games through NotProton or CrossOver | **DLSS Super Resolution** |

The game must allow external libraries. Windows games also need a
compatibility tool that translates DLSS to MetalFX.

## What you can do

- **Compare upscalers in the same scene.** Switch between FSR 4, Reduced Grid variants and the system default without restarting the game.
- **Measure the difference.** Compare input and output resolution, FPS and the GPU time spent upscaling each frame.
- **Try experimental frame generation.** [ANR](tools/anr/README.md) offers 2× and 3× modes in games that use MetalFX frame interpolation. It requires a separate build.

## Performance

[M5 comparisons and image checks](docs/benchmarks/m5-pr-integration.md) · [Lite direct color](docs/benchmarks/lite-direct-color-m5.md) · [Benchmark methods](BENCHMARK.md)

[CrossOver guide in Russian](docs/GUIDE.md) · [CrossOver source install](tools/crossover/INSTALL.md) · [Lite parity](docs/FSR412_DLL_PARITY.md)

## For developers

[Integrate FSR 4 into a launcher, recompiled game or emulator](docs/INTEGRATION.md).
On macOS, your renderer can keep using MetalFX. For iOS, the app bundle
includes a static library, headers and upscaler resources for IPA builds.

[Hardware and performance](docs/HARDWARE.md) · [Build and benchmark](docs/DEVELOPMENT.md) · [MFXSwitch specification](docs/MFXSWITCH.md) · [Release history](CHANGELOG.md)

## Credits

Thanks to [pikandchute](https://github.com/pikandchute) for the
[manager](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/49)
and [M5 optimizations](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/pull/46)
adapted for v5.0.

The Lossy network follows the numerical policy of the
[FSR 4 performance project](https://github.com/zgauthier2000/fsr4-shader-performance-overrides)
(`dll-2026-10-07`), implemented independently from MIT sources.
[Model sources](third_party/fsr411/README.md) · [Quality improvements](docs/FSR411_QUALITY_UPDATE.md)

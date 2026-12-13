# FSR4Mac

Use AMD FSR 4 on your Mac even when the game only offers MetalFX or DLSS.
Choose **Full** for image quality or **Lite** for speed. Set up each game
once and keep launching it from Steam or CrossOver.

**[Download FSR4Mac v4.8 (fork build)](https://github.com/pikandchute/fsr4-native-macos/releases/tag/crossover-v4.8)** · [Set up a game](docs/PLAY.md) · [Upgrade from an earlier version](docs/releases/unreleased.md#upgrading)

**Apple Silicon · macOS 26 or later.** Both models are included. No Xcode,
Python or Metal Toolchain required.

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

## For developers

[Integrate FSR 4 into a launcher, recompiled game or emulator](docs/INTEGRATION.md).
On macOS, your renderer can keep using MetalFX. For iOS, the download
includes a static library, headers and upscaler resources for IPA builds.

[Hardware and performance](docs/HARDWARE.md) · [Build and benchmark](docs/DEVELOPMENT.md) · [MFXSwitch specification](docs/MFXSWITCH.md) · [Release history](CHANGELOG.md)

## Credits

The Lossy network follows the numerical policy of the
[FSR 4 performance project](https://github.com/zgauthier2000/fsr4-shader-performance-overrides)
(`dll-2026-10-07`), implemented independently from MIT sources.
[Model sources](third_party/fsr411/README.md) · [Quality improvements](docs/FSR411_QUALITY_UPDATE.md)

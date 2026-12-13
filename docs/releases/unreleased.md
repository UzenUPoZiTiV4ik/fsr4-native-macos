# FSR4Mac manager

FSR4Mac manages upscaling and frame generation across native Mac games,
Steam, NotProton and CrossOver. Change the upscaler while playing from the
manager or the CrossOver panel. Compatible launchers can use the selected
provider through [MFXSwitch](../MFXSWITCH.md).

## Choose a download

| Package | Contents |
| --- | --- |
| Manager DMG or Mac ZIP | FSR4Mac, universal Mac hook, Steam helper, bottle panel and iOS SDK |
| CrossOver ZIP | Standalone `CrossOver/fsr4-bottle` command, prebuilt Mac runtime, panel and optional source workflow |
| SHA256SUMS | SHA-256 checksums for all three downloads |

Use Apple Silicon and macOS 26 or later. The prebuilt installers work without
Xcode, Python or the Metal Toolchain. The app is ad hoc signed. Building optional
ANR models or compiling from source requires developer tools.

## Upgrading

1. Quit games and put FSR4Mac in its permanent location. Open the app to refresh
   its registration with [MFXSwitch](../MFXSWITCH.md). An existing MFXSwitch default stays selected.
   Compatible hosts check the user registry before the machine registry
   and use the selected provider’s `manifest.json` and `lib/libMFXSwitch.dylib`.
2. For native Steam games, use **Setup** to copy the launch option if the app
   moved. Save any existing Steam options before editing them.
3. For NotProton, click **Update Plugin** if prompted. In Steam, scroll to the
   bottom of **Properties → Compatibility** and enable **FSR 4** under **FSR4Mac**.
4. For standalone CrossOver, close all bottles sharing the app. Use **Setup**
   to reinstall the hook in each previously configured bottle. CrossOver 26
   modifies the app’s D3DMetal framework and backs up the original. Remove the
   integration from all affected bottles before deleting FSR4Mac.
5. Start the game and select **MetalFX Temporal** on Mac or **DLSS Super Resolution**
   on Windows. The compatibility tool must route DLSS through MetalFX.

## What to try

- Switch between Full, Lite, Reduced Grid and the system default. FSR4Mac
  also checks which experimental MetalFX implementations the device can create.
- Check the activity row for input and output resolution, upscaling FPS and GPU
  time. The menu bar icon distinguishes loaded, active and recently
  active games. Generated frames are excluded from the FPS count.
- [Prepare ANR](../../tools/anr/README.md) separately and import the finished
  folder through **FSR4Mac → Set Up ANR…**. Restart the game and enable
  frame generation. Check the frame generation line for the active implementation.
  ANR 3× is experimental.
- For iOS integrations, use the [static library and upscaler model API](../NATIVE_RUNTIME.md#selecting-an-upscaler-model)
  shipped under the provider’s `iOS` directory.

See [game setup and limitations](../../README.md#02--play-with-fsr-4) and the
[CrossOver Terminal guide](../../tools/crossover/INSTALL.md).

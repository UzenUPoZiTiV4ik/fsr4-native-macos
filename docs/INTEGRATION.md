# Integrate FSR 4 into a launcher or game

A launcher starts the game with a library. A recompiled game or emulator can
load it directly. Choose the path that reaches the process creating the scaler.

| What you build | Where to integrate |
| --- | --- |
| Mac launcher that starts a game directly | [Pass the library to the game process](#mac-launchers) before launch. |
| Recompiled game, emulator or engine with its own renderer | [Load the library in the renderer](#mac-renderers) before creating a scaler. |
| Launcher that hands off to Steam or a compatibility tool | [Use the launch option or plugin](#steam-and-compatibility-tools) that reaches the game. |
| IPA builder | [Link the iOS SDK](#ios-ipa-builders) at build time and submit frames from the renderer. |

On macOS, keep using **MetalFX Temporal**. Supply the usual color, depth,
motion vectors, jitter, exposure and reset state. FSR4Mac intercepts the
scaler and falls back to MetalFX when it declines a frame. Spatial scaling
alone or a final image without motion data is insufficient.

## Find the macOS provider

[MFXSwitch](MFXSWITCH.md) lets a host follow the user's choice of provider.
FSR4Mac registers its provider when opened. For a direct FSR4Mac integration,
see [app bundle discovery](NATIVE_RUNTIME.md#direct-fsr-4-discovery).

Remember opt-outs per game. If enabled, resolve the provider at each launch.
Use the normal renderer if discovery fails. Check the user registry first.
Only an absent entry allows a machine-wide default to take effect.

The Swift example below resolves the default for temporal upscaling.
It accepts a library inside the provider folder or the same app's
`Contents/Frameworks/`. Check the rendering process's architecture and
library validation policy before loading. For processes with extra privileges,
pass an `authorize` callback following the [dylib trust guidance](MFXSWITCH.md#dylib-trust).

<details>
<summary>Swift example for resolving the default provider</summary>

```swift
import Foundation
import Darwin

func defaultMFXSwitchLibrary(authorize: (URL) -> Bool = { _ in true }) -> URL? {
    let user = URL.applicationSupportDirectory.appendingPathComponent("MFXSwitch/default")
    let machine = URL(fileURLWithPath: "/Library/Application Support/MFXSwitch/default")
    var info = stat()
    let entry: URL
    if lstat(user.path, &info) == 0 {
        entry = user
    } else {
        guard errno == ENOENT else { return nil }
        entry = machine
    }
    guard let key = try? FileManager.default.destinationOfSymbolicLink(atPath: entry.path),
          key.hasPrefix("providers/"), key.split(separator: "/").count == 2 else { return nil }
    let folder = entry.resolvingSymlinksInPath()
    struct Manifest: Decodable {
        let id: String
        let schemaVersion: Int
        let overrides: [String]
    }
    guard let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
          let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
          manifest.schemaVersion == 1, key == "providers/" + manifest.id,
          manifest.overrides.contains("temporal-upscaling"),
          ![".", ".."].contains(manifest.id) else { return nil }
    let library = folder.appendingPathComponent("lib/libMFXSwitch.dylib").resolvingSymlinksInPath()
    let resources = folder.deletingLastPathComponent()
    let contents = resources.deletingLastPathComponent()
    let embedded = resources.lastPathComponent == "Resources" && contents.lastPathComponent == "Contents" &&
        contents.deletingLastPathComponent().pathExtension == "app" &&
        library.path.hasPrefix(contents.appendingPathComponent("Frameworks").path + "/")
    guard embedded || library.path.hasPrefix(folder.path + "/"), !library.path.contains(":"),
          FileManager.default.isReadableFile(atPath: library.path),
          authorize(library) else { return nil }
    return library
}
```

</details>

## Mac launchers

Call `configureGame` with the resolved URL before `try game.run()`. Preserve
other libraries such as the Steam overlay. Only use this path for games that
allow external libraries. Offer a normal launch if preloading prevents startup.

```swift
func configureGame(_ game: Process, library: URL) {
    var env = game.environment ?? ProcessInfo.processInfo.environment
    let existing = (env["DYLD_INSERT_LIBRARIES"] ?? "").split(separator: ":").map(String.init)
    env["DYLD_INSERT_LIBRARIES"] = ([library.path] + existing.filter { $0 != library.path })
        .joined(separator: ":")
    game.environment = env
}

func launch(_ game: Process, enabled: Bool) throws {
    if enabled, let library = defaultMFXSwitchLibrary() {
        configureGame(game, library: library)
    }
    try game.run()
}
```

## Mac renderers

Pass the URL from `defaultMFXSwitchLibrary()` to `loadMFXSwitchLibrary`
once in the rendering process before creating the first scaler.
Keep the library loaded for the process lifetime. If loading fails, continue
using MetalFX.

```swift
func loadMFXSwitchLibrary(_ library: URL) -> UnsafeMutableRawPointer? {
    if let handle = dlopen(library.path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST) { return handle }
    if let error = dlerror() { NSLog("MFXSwitch: %@", String(cString: error)) }
    return nil
}
```

**Model selection is optional.** For a picker, use the returned handle to
[probe the C API at runtime](MFXSWITCH.md#optional-macos-upscaler-model-selection).
Always offer **Follow provider**. Pass the selected model's `identifier` to
`selectUpscalerModel`. Use `NULL` for the identifier to resume following the
provider, or `"system"` for system MetalFX. Mac games submit frames through
MetalFX regardless of selection.

## Steam and compatibility tools

If another tool creates the game process, use that tool's integration.
For [native Steam games](PLAY.md#mac-game-on-steam), use the game's launch
option. For Windows games, use the [NotProton plugin](PLAY.md#windows-game-on-steam-with-notproton)
or [CrossOver bottle](PLAY.md#windows-game-in-crossover). The compatibility
layer must translate DLSS Super Resolution to MetalFX Temporal.

## Verify a Mac integration

With FSR 4 selected, check the renderer's stderr for `[fsr4] loaded pid=` in
the game process. During gameplay, `4.1.1 encoded owner=` (Full) or
`4.1.2 encoded owner=` (Lite) confirms that the provider encoded a frame.
Test with the integration disabled and with no provider registered. Both
cases should use system MetalFX.

## iOS IPA builders

1. Resolve the chosen provider once per build and check the [iOS SDK metadata](MFXSWITCH.md#optional-ios-static-libraries).
   Use `ios.upscalerModels` for an iOS preview. The Mac catalog can differ.
2. Link `iOS/lib/libMFXSwitch.a` with Foundation, Metal, libc++ and zlib.
   Include `mfxswitch.h` from `iOS/include`. Copy `iOS/Resources/` intact
   into the app bundle.
3. At startup, [query the linked upscalers](NATIVE_RUNTIME.md#querying-upscaler-models).
   Pass the absolute path of the bundled resources and the selected ID to
   `selectUpscalerModel` before rendering. For system MetalFX, skip configuration.
4. [Submit frames](MFXSWITCH.md#submitting-frames-on-ios) with `api->encode`.
   If the provider declines a frame, invalidate its history and use MetalFX
   with the original inputs. Release owner state when retiring the scaler.

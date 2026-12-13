# fsr4-mac

`FSR4-MAC  /  NATIVE METAL  /  APPLE SILICON  /  v4.7`

Use **FSR 4.1.1 Full** or **FSR 4.1.2 INT8 Lite** in games that use MetalFX
Temporal on Apple Silicon. The project also includes a standalone benchmark
and experimental ANR frame generation.

[Play with FSR 4](#02--play-with-fsr-4) · [Integrate with a launcher or recompiled game](#integrate-with-a-launcher-or-recompiled-game)

![FSR 4 and ANR FG optimization timeline on Apple M5](docs/images/optimization-timeline.jpg)

`12.7 → 1.75 ms  ·  7.3× faster upscaling  ·  −31% frame generation  ·  GPU time on a fanless M5, not game FPS`

Full numbers: [v4.7](docs/releases/v4.7.md) · [v4.6](docs/releases/v4.6.md) · [v4.5](docs/releases/v4.5.md) · [v4.4](docs/releases/v4.4.md) · [v4.3](docs/releases/v4.3.md) · [v4.2](docs/releases/v4.2.md) · [v4.0](docs/releases/v4.0.md) · [v3.0 model timings](docs/FSR_V3_BENCHMARKS.md) · [method](BENCHMARK.md)

---

## 01 / Requirements

| | |
| --- | --- |
| **Mac** | Apple Silicon. Fastest on M5; M1-M4 use the `simd` backend, not benchmarked on those chips yet ([hardware](docs/HARDWARE.md)) |
| **macOS** | 26 or newer |

FSR4Mac and the prebuilt CrossOver installer use the [shared Mac runtime](docs/NATIVE_RUNTIME.md).
They include the hook, panel and generated shaders. macOS builds GPU pipelines on the device.
Only developers rebuilding these components need Xcode and Python.

---

## 02 / Play with FSR 4

**FSR4Mac** is a macOS manager for upscaling and frame generation. Choose
your settings once and keep starting games through Steam, CrossOver or any
launcher that supports [MFXSwitch](docs/MFXSWITCH.md). For native games
without an integration, you can also start the game directly from FSR4Mac.

**Games and bottles** lists Mac games, Steam games and CrossOver bottles.
Use the button on each row. **Add** lets you choose a game, scan a game folder or
add a bottle. **Refresh List** rescans those locations. Choose **All** to include
games where FSR4Mac could not detect a supported upscaler.

These instructions cover the [upcoming FSR4Mac release](docs/releases/unreleased.md).
Published v4.7 builds predate the unified list. For testing, use a
[current manager build](docs/NATIVE_RUNTIME.md#manager-build).

| Where you play | First use | In-game setting |
| --- | --- | --- |
| Mac app | Click **Launch**. If you see **Setup**, review the signing requirements. | MetalFX Temporal |
| Native Mac game on Steam | Click **Setup** and copy the launch option into Steam. | MetalFX Temporal |
| Windows game through NotProton | Click **Setup**, install the plugin and enable it in Steam for that game. | DLSS Super Resolution |
| Windows game in a CrossOver bottle | Click **Install** on the bottle, then start the game in CrossOver. | DLSS Super Resolution |

Windows games need a compatibility tool that routes DLSS through MetalFX. A
**No upscaler detected** warning still allows setup, but the game must offer DLSS.

The header menu switches the global upscaler during play. Choose
**FSR 4 Lite**, **FSR 4 Full** (default), or **Use system default** to let macOS
select its own scaler. The menu also offers Reduced Grid (RG) and experimental
MetalFX variants. Performance tiers use [M5 reference timings](docs/NATIVE_RUNTIME.md#mode-selection).
Quality tiers give a general guide and can vary by game. Set the render resolution or quality preset in the game.

Native games, compatible hosts, the NotProton plugin and configured CrossOver bottles
apply a change when they next upscale a frame. Restart games using a previous
hook once after updating the manager. Older plugins and bottle hooks need a one-time
update for this behavior. Use **Update Plugin** or reinstall into the bottle.
The optional CrossOver panel and FSR4Mac share the same upscaler and frame
generation choices. You can adjust sharpening in the panel without changing the model.

### Check activity and frame generation

A yellow dot means the library is loaded. Green means the game has recently
upscaled or interpolated a frame. Check the individual activity lines to see
which feature is running. A green ring marks a brief pause. Resolution, FPS
and GPU timings remain visible for up to a minute. FPS counts upscales and
excludes generated frames. [How activity is measured](docs/NATIVE_RUNTIME.md#live-activity)

For optional ANR frame generation, [build the runtime](tools/anr/README.md)
and choose **FSR4Mac → Set Up ANR… → Import Runtime Folder…**.
Select the folder containing `manifest.json`. Choose **ANR 2×** or experimental
**ANR 3×**, restart the game and enable frame generation in its settings.
The game or compatibility layer must request MetalFX frame interpolation.
**Use system default** in the Frame Generation menu returns to Apple's implementation.

### Share FSR 4 with other launchers and games

Move the manager to its permanent location before opening it. On each launch
it registers the bundled runtime and makes FSR 4 the default if the default
path is empty. Only apps that implement [MFXSwitch](docs/MFXSWITCH.md)
use this preference.

Choose **FSR4Mac → MFXSwitch → Make Default** to switch to this copy.
If it’s already selected, the menu shows **FSR4Mac Is the Default**.
**Unregister from MFXSwitch** removes this copy’s registration. If it
was the default, the most recently registered valid alternative takes its
place, or apps use system MetalFX if none remains. Unregister before moving
or deleting the app. Launching it again registers it and claims an empty default.

### Mac games

FSR4Mac stays in the menu bar when you close its window. Click the icon to
reopen the manager, or choose **FSR4Mac → Quit FSR4Mac** to exit completely.
Enable **FSR4Mac → Launch at Login** to start in the menu bar without opening
a window when you sign in.

1. Open the manager. FSR4Mac checks Applications, your user Applications
   folder and installed Steam library manifests. It looks for MetalFX Temporal
   references in Apple Silicon games and their renderer libraries.
2. Use **All** for uncertain matches or **Add → Add Game…** to select another
   Mac app. **Add → Add Game Folder…** scans a folder and up to two levels of
   subfolders on each refresh. **Add → Stop Scanning Folder** forgets that location.
   Detection is a hint. The game must allow the hook and use a supported
   temporal scaler while playing.
3. Choose a mode, press **Launch** and enable MetalFX Temporal in
   the game. A normal launch outside this app keeps the game's original settings.
   FSR4Mac does not change or re-sign the game.

A yellow **Hardened Runtime** or **Library Validation** warning means the executable's signing policy blocks the separately
signed hook. Select **Setup** to see the missing exceptions and copy
instructions for a developer working on an authorized test build. Hardened
games that already allow both exceptions can still launch. **Signing unknown**
means the signature could not be inspected. A successful check does not confirm
that the game will actually use MetalFX Temporal.

### Native Steam games (experimental)

Put the manager in its final location. Click **Setup** next to a native Steam
game and choose **Copy Launch Option**. In Steam, right-click the game, open
**Properties → General** and save any existing launch options before pasting
the command into **Launch Options**. Close Properties and click **Launch** in
FSR4Mac or **Play** in Steam. Select **MetalFX Temporal** in the game.

FSR4Mac skips the instructions once it sees the hook load for this Steam game.
The row then changes to **Launch**. Right-click the game and choose
**Steam Launch Options…** to reopen setup. If you move FSR4Mac, use
**FSR4Mac → Copy Steam Launch Option** and replace the old command in Steam.
Restore the previous options to undo setup or before switching to a Windows
compatibility tool. Games assigned to NotProton use the plugin workflow.

Steam must expand `%command%` to the native game's app or executable. The helper
keeps Steam's arguments and overlay libraries and replaces its own process with
the game. Titles using another launcher or blocking external code may not work.
The app never edits Steam configuration files. Windows games in Steam inside
a CrossOver bottle use the bottle workflow below.

### NotProton plugin (experimental)

With [NotProton 1.3 or newer](https://github.com/NotProtonNot/NotProton/releases),
click **Setup** next to the game and choose **Install Plugin**. FSR4Mac shows
**Update Plugin** when the installed plugin needs an update. All enabled games
follow the shared mode during play. Choose **FSR4Mac → Uninstall NotProton Plugin…**
to remove the managed files.

In Steam, open the game's **Properties → Compatibility** and scroll all the way
to the bottom. Under **FSR4Mac**, turn on **FSR 4**.
The row shows **Setup** until FSR4Mac detects the plugin loaded for that game. Right-click the game and choose **Steam Compatibility Settings…**
to review the steps again. Turn the switch off in Steam to opt out. For
D3DMetal, enable the DLSS bridge and select DLSS Super Resolution in the game.
Only a renderer using MetalFX Temporal will benefit. Start the game in Steam
or use **Launch** for games explicitly mapped to NotProton. This
launches via Steam and preserves its compatibility tool selection. If prompted
to install, enable the switch before launching. Do not add the native Steam
launch option for these games.

### CrossOver bottles

1. Open the current FSR4Mac build and find the **CrossOver bottle** row in **Games and bottles**.
   Use **Add → Choose bottle folder…** for other locations.
2. Close all games and bottles sharing the CrossOver app. Choose **Install** or use **Setup** to reinstall an older bottle.
   FSR4Mac checks for CrossOver 24+ with D3DMetal. If Rosetta is installed, it also runs an Intel load test.
3. Enable the optional panel for in-game controls. The panel and manager share upscaling and frame generation.
   Import ANR separately in FSR4Mac to enable ANR choices.
4. Launch the game through CrossOver and select **DLSS**.

The CrossOver release ZIP also includes a [prebuilt Terminal installer](tools/crossover/INSTALL.md).

> **What gets changed.** Files live in `~/Library/Application Support/fsr4-native-macos`.
> CrossOver 24/25: `CrossOver.app` is never touched, the bottle points at a patched copy of D3DMetal.
> CrossOver 26: the app patches `D3DMetal.framework/Versions/A/D3DMetal` in place, keeps the original as
> `D3DMetal.fsr4-original` and may ask for **App Management**. **Remove…** restores the original after the last bottle using that copy is removed.

Step-by-step: [GUIDE.md](docs/GUIDE.md) (Russian) · [INSTALL.md](tools/crossover/INSTALL.md) (English)

---

## Integrate with a launcher or recompiled game

Use [MFXSwitch v1](docs/MFXSWITCH.md) to support any registered
provider. For direct integration with a specific FSR 4 installation, see the
[app bundle manifest](docs/NATIVE_RUNTIME.md#discovery-for-other-launchers).

**For iOS IPA builders**, read the optional [iOS static library metadata](docs/MFXSWITCH.md#optional-ios-static-libraries)
from the registered provider. The [upscaler model selection API](docs/NATIVE_RUNTIME.md#selecting-an-upscaler-model)
lets the host choose Lite, Full or either reduced-grid variant before rendering.

**On macOS, keep using Apple's MetalFX Temporal API.** Load the selected
MFXSwitch provider’s `libMFXSwitch.dylib` once in the
process that creates the scaler, before the first scaler is created. The hook
intercepts both `newTemporalScalerWithDevice:` and the `compiler:` variant.
Your renderer keeps supplying the usual color, depth, motion vectors, jitter,
exposure and reset state. If FSR 4 declines a frame, the original MetalFX
encoder handles it. Spatial-only scaling and a plain final image are insufficient.

| Where does rendering happen? | Integration |
| --- | --- |
| A Mac game started by your launcher | Set the child process environment before launch. |
| Your recompile, emulator or game engine | Load the hook during renderer startup with `dlopen`. |
| Steam or a compatibility tool starts a separate renderer | Use its launch option or plugin. Loading the hook in a launcher UI has no effect on another process. |

Offer **Use FSR 4** in the game's settings. Remember explicit opt-outs by
game ID. Check availability again on each launch and keep the original path
when disabled or unavailable. Apply changes on the next launch.

### 1. Resolve the user's MFXSwitch default

Check `~/Library/Application Support/MFXSwitch/` first. Only a missing user entry inherits the choice in `/Library/Application Support/MFXSwitch/`. The following Swift snippets go together.
For ordinary game privileges, call `defaultMFXSwitchLibrary()`. For a process
with additional privileges, pass an `authorize` callback that remembers the
user's decision per resolved path or verifies a trusted publisher. See
[MFXSwitch dylib trust](docs/MFXSWITCH.md#dylib-trust).
For a per-game selection, replace `default` with `providers/<id>` using a
registered provider ID. If the user disables overrides, skip loading entirely.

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
    struct Manifest: Decodable { let id: String, schemaVersion: Int }
    guard let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
          let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
          manifest.schemaVersion == 1, key == "providers/" + manifest.id,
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

Hosts that offer a provider picker can read each provider's `manifest.json`
without loading executable code. Match the architecture of the rendering
process and check its signing policy. The FSR 4 provider includes arm64 and
x86_64 slices. The provider manages its own settings. The C extensions are primarily for iOS.
On macOS, [per-process upscaler model selection](docs/MFXSWITCH.md#optional-macos-upscaler-model-selection)
is optional for both sides. Games that offer a picker should probe the loaded
library at runtime and always include **Follow provider**.

### 2A. Launcher that starts the game

Pass the exact resolved URL returned by `defaultMFXSwitchLibrary` to this function before
`try game.run()`. Only use it with a game that allows external libraries.
A failed preload can stop startup before MetalFX runs. Keep a normal launch
option available.

```swift
func configureGame(_ game: Process, library: URL) {
    var env = game.environment ?? ProcessInfo.processInfo.environment
    let existing = (env["DYLD_INSERT_LIBRARIES"] ?? "").split(separator: ":").map(String.init)
    env["DYLD_INSERT_LIBRARIES"] = ([library.path] + existing.filter { $0 != library.path })
        .joined(separator: ":")
    game.environment = env
}
```

### 2B. Recompile or engine that owns the renderer

Call this once before creating the first MetalFX scaler. Keep the library loaded
for the process lifetime. Unloading it could leave MetalFX methods pointing
into unloaded code. Continue with the normal renderer if loading fails.

```swift
func loadMFXSwitchLibrary(_ library: URL) -> Bool {
    if dlopen(library.path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST) != nil { return true }
    if let error = dlerror() { NSLog("MFXSwitch: %@", String(cString: error)) }
    return false
}
```

### 3. Verify the integration

With FSR 4 selected, capture the renderer's stderr. Look for `[fsr4] loaded pid=` in the correct
process, then `swizzled MTLFXTemporalScalerDescriptor`, then `scaler … created`.
Those messages confirm setup. During gameplay, look for `4.1.1 encoded owner=`
(Full) or `4.1.2 encoded owner=` (Lite) with a backend and variant to confirm
that the runtime encoded a frame.
Test once with the override disabled and again with no override registered.
Both runs should use stock MetalFX.

---

## 03 / Install from source

To build the **FSR4Mac manager**, follow the [manager build instructions](docs/NATIVE_RUNTIME.md#manager-build).
The commands below install directly into a **CrossOver bottle**.

```sh
xcodebuild -downloadComponent MetalToolchain
make -B
python3 tools/fsr412/import_model.py --dll /path/to/amdvkffx64.dll --with-shaders
python3 tools/crossover/crossover_fsr4.py install --panel --fsr-version 4.1.2 --profile int8-lite
```

- The model import is only needed for a clean checkout; release ZIP/DMG payloads already contain it.
- The importer validates the DLL and its 27,392-byte Lite initializers **without executing** the Windows binary.
- Output is byte-identical to the DLL's Lite shaders translated to Metal ([parity](docs/FSR412_DLL_PARITY.md)).
- The install prints `D3DMetal: … (redirect)` on CrossOver 24/25 or `(in-place)` on 26.

Undo the bottle change (on 26 this also restores the original D3DMetal):

```sh
python3 tools/crossover/crossover_fsr4.py restore --bottle "/path/to/cxbottle.conf"
```

More: [CrossOver details](docs/CROSSOVER.md)

---

## 04 / The panel

![FSR4 Panel](docs/images/panel-new-look.png)

| Control | What it does |
| --- | --- |
| **Quality → Performance** | Picks a processing mode: Exact, Lossy, **Lite (default)**, Lite Lossy. Applies on release |
| **Pixelization fix** | Separate checkbox and strength slider for Lite |
| **Preserve fine details** | Default-on detail preservation (`new-look`) for thin lines and particles in full-grid Lite Lossy ([limits](docs/FSR412_NEW_LOOK.md)) |
| **Fast Beta mode** | Opt-in Reduced-Grid Beta 3 for Lossy modes: 10-bit **Lower VRAM** default, **Beta grid** (`Quality /2.5 · Auto · Fast /3.5 · Max /5`), **Frame skip** (`Off · 1 of 4 · 1 of 3 · 1 of 2`), **Skip quality** (`Auto · High · Fast`), dark-edge fix, any upscale ratio (including Native AA), display-res & jittered MVs, non-linear SDR, Lite Ultra Performance, and up to 5K |
| **MetalFX · ANR 2x · ANR 3x** | Frame generation engine, switchable live |
| **VSync** (`Game · Force On · Force Off`) | Overrides macOS `CAMetalLayer.displaySyncEnabled` live (useful when DLSS FG disables VSync in-game) |
| **FPS limit** (`Off · Auto VRR · 60 · 90 · 120`) | Precision frame pacer before `nextDrawable`; **Auto VRR** caps just below display refresh (116 on 120 Hz ProMotion, 138 on 144 Hz FreeSync, 58 on 60 Hz) and engages VSync across 1x/2x/3x FG |
| **Force 16x anisotropic filtering** | Boosts 3D mipmapped texture samplers to 16x AF for sharper distant textures |

- This is **not a resolution preset**: render and output resolution stay the same.
- Switching can stutter for a moment while shaders build and history resets.
- Optional modes appear only when their data is installed. Lossy Tiled is CLI-only now.

---

## 05 / ANR frame generation `experimental`

[Build the ANR runtime](tools/anr/README.md) from the FG-V.B20 add-on.
Choose **FSR4Mac → Set Up ANR… → Import Runtime Folder…** and
select the generated `out/anr_runtime_v20` folder. FSR4Mac validates
and copies the files locally. The Frame Generation picker appears after import.

Select **ANR 2×** or **ANR 3×** and restart the game. Enable frame generation
in the game. The game or its compatibility layer must use MetalFX interpolation.
For CrossOver or NotProton, DLSS Frame Generation must reach MetalFX through
the graphics bridge. Update older NotProton plugins or reinstall the hook in older
bottles to pick up the new hook. **Use system default** restores MetalFX.

| | |
| --- | --- |
| **Model** | FG-V.B20 (`fsr4_anr_runtime_v2`); legacy FG-V.B14 still works for 2x |
| **Resolution** | Any size from `640x360` to `7680x4320`, including `1710x1073` |
| **Color** | Native `srgb8`, `pq10`, `scrgb16`, no round-trip conversion |
| **Modes** | `ANR 2x` and `ANR 3x` (`t=1/3` and `t=2/3` from one pair pass) |
| **M5 cost** | **2.82 ms** in 2x, **4.22 ms** in 3x (1080p PQ10, cool ABBA; post-v4.3 kernels: MPP NAX `conv_fuse_packed_m1` −62%..−70%, `occl_flags` −15%..−16%, `conv_packed_m1` −10%, `reverse_gather` −8%) |

ANR weights and compiled shaders stay local under `build/` and are never distributed.
Live ANR now allocates depth/motion scratch lazily, uses render-sized `anr_import_dm` on exact 1:1/2:1 ratios (opt-in `FSR4_ANR_NATIVE_DM=1` for arbitrary ratios, `FSR4_ANR_WAVE_SCHEDULE=1` for opt-in wave reordering), and FSR 4.1.1/4.1.2 elide dead `pad*` dispatches on fully native graphs (`FSR4_SKIP_NATIVE_PAD=0` to disable), coalesce barriers, skip neutral `{1,1}` exposure passes, and deduplicate POST exposure loads.
3x pacing in arbitrary games is still experimental. [Setup, cost and limits](docs/ANR_RESEARCH.md)

---

## 06 / Standalone run

```sh
tools/bin/gen_testcase testcases/quality411 quality 1280 720 1920 1080 8
tools/bin/fsr4mac testcases/quality411 out/lite --fsr-version 4.1.2 --profile int8-lite
tools/bin/fsr4mac testcases/quality411 out/bench --fsr-version 4.1.2 --profile int8-lite --bench 10
```

Output: PNG previews, RGBA16F `.bin` files and `run.json`.

| Profile | Version | Notes |
| --- | --- | --- |
| `int8-lite` | 4.1.2 | Default |
| `int8-lite-lossy` | 4.1.2 | Full-grid Nov 22 + `new-look` by default (`make lite-lossy-weights`, [details](docs/FSR412_LOSSY.md)); opt-in Reduced-Grid Beta 2 (`Fast Beta mode` / `--reduced-grid`) runs on base weights |
| `int8-lite-lossy-tiled` | 4.1.2 | Experimental, CLI-only |
| `lossy2` | 4.1.1 | Full-grid Nov 22 by default (`make lossy2-weights`, [details](docs/FSR411_LOSSY2.md)); opt-in Reduced-Grid Beta 2 (`Fast Beta mode` / `--reduced-grid`) runs on base weights |
| `exact-fast` / `exact` | 4.1.1 | `exact` is the bit-exact reference |

- Optional weights are fetched from pinned upstream releases into `build/`; GPL-trained data is not part of this MIT repository.
- `--temporal-quality 1` enables fine motion and persistent-change repairs for `lossy2`; `2` adds fast Wave32 notes.

---

## 07 / Tests

```sh
make test                   # includes installer tests, requires NumPy
make test-fsr4-panel-ui     # native AppKit clicks/layout, needs a GUI session
make build-fsr411-tests
make test-fsr411-gpu
make test-fsr412-optimization
make test-fsr412-lossy      # normal/partial, native/scalar/SIMD, Metal 3/4
make test-fsr41x-rg-gpu     # reduced-grid MPP/SIMD/Scalar parity, skip, fallback, Metal 3/4
make test-fsr411-mpp-fast   # GPU-probed M5 kernels and forced fallback
make test-fsr-pre-m5        # forced SIMD and exact Winograd
```

See the [test environment and release checks](docs/NATIVE_RUNTIME.md#release-checks).
Build the FSR4Mac manager and DMG with `make installer INSTALLER_VERSION=v4.7`.
For the [verified release package](docs/NATIVE_RUNTIME.md#release-build), including
the iOS SDK, Mac ZIP, DMG, CrossOver ZIP and checksums, run
`make release INSTALLER_VERSION=v4.7` from a clean, prepared checkout.

---

## 08 / Repository map

| Path | Contents |
| --- | --- |
| `src/common/` | Shared device, backend and input helpers |
| `src/live/` | Live-game hook layer and panel |
| `src/fsr41x/` | FSR 4.1.1 / 4.1.2 runtimes and Metal kernels ([runtime](src/fsr41x/fsr411_runtime.h), [session](src/fsr41x/fsr412_session.inc)) |
| `src/fsr402/` | Legacy FSR 4.0.2 runtime |
| `src/anr/` | Experimental ANR frame generation |
| `src/netal/` · `src/cli/` | Netal input layer · standalone CLI binaries |
| `hook/` | MetalFX interception ([fsr4_metalfx.m](hook/fsr4_metalfx.m)) |
| `tools/` | Per-model importers and weight pipelines, CrossOver, manager, bench, diagnostics |
| `tests/` | Mirrors the `src/` split |
| `build/` · `dist/` | Generated: binaries, shader caches, weights · live hook, releases |

---

## 09 / Documentation

| Release notes | |
| --- | --- |
| **v4.6** Reduced-Grid Beta 3 (edge fix, any ratio, display/jittered MV, /5 grid) | [docs/releases/v4.6.md](docs/releases/v4.6.md) |
| **v4.5** Reduced-Grid Beta 2, simplified FSR4 Panel & ANR live/accuracy fixes | [docs/releases/v4.5.md](docs/releases/v4.5.md) |
| **v4.4** Reduced-Grid Lossy (default for Lossy modes), ANR NAX & FSR 4.1.x speedups | [docs/releases/v4.4.md](docs/releases/v4.4.md) |
| **v4.3** ANR FG-V.B20 1440p atomic-max & shader speedups, FSR 4.1.2 optimizations | [docs/releases/v4.3.md](docs/releases/v4.3.md) |
| **v4.2** ANR kernel/runtime and FSR 4.1.2 PRE/POST speedups | [docs/releases/v4.2.md](docs/releases/v4.2.md) |
| **v4.1** ANR FG-V.B20, 3x frame generation, M5 MPP | [docs/releases/v4.1.md](docs/releases/v4.1.md) |
| **v4.0** Faster Lite Lossy, wider Winograd, MPP fast paths | [docs/releases/v4.0.md](docs/releases/v4.0.md) |
| **v3.3** Lossy weights and macOS 27 hook fix | [docs/releases/v3.3.md](docs/releases/v3.3.md) |
| **v3.2** Hook startup fix and experimental new-look | [docs/releases/v3.2.md](docs/releases/v3.2.md) |
| **v3.0** Quality/performance panel | [docs/releases/v3.0.md](docs/releases/v3.0.md) |
| All releases | [CHANGELOG.md](CHANGELOG.md) |

| Performance | |
| --- | --- |
| Heat-aware 1080p/1440p model timings | [FSR_V3_BENCHMARKS.md](docs/FSR_V3_BENCHMARKS.md) |
| M5 INT8 register chains | [FSR_M5_INT8_OPTIMIZATION.md](docs/FSR_M5_INT8_OPTIMIZATION.md) |
| Pre-M5 SIMD and exact Winograd | [FSR_PRE_M5_OPTIMIZATION.md](docs/FSR_PRE_M5_OPTIMIZATION.md) |
| Memory optimization and timing limits | [FSR411_MEMORY_OPTIMIZATION.md](docs/FSR411_MEMORY_OPTIMIZATION.md) |
| Performance and validation | [FSR411_PERFORMANCE.md](docs/FSR411_PERFORMANCE.md) |
| Benchmark method · GPU profiling | [BENCHMARK.md](BENCHMARK.md) · [FSR411_PROFILING.md](docs/FSR411_PROFILING.md) |

| Models and internals | |
| --- | --- |
| Lite image quality update | [FSR411_QUALITY_UPDATE.md](docs/FSR411_QUALITY_UPDATE.md) |
| FSR 4.1.2 Lossy (formerly Lite 2) | [FSR411_LOSSY2.md](docs/FSR411_LOSSY2.md) |
| Lite Lossy, tiled inference, temporal repairs | [FSR412_LOSSY.md](docs/FSR412_LOSSY.md) |
| Experimental new-look | [FSR412_NEW_LOOK.md](docs/FSR412_NEW_LOOK.md) |
| Original-shader oracle, geometry, POST CNB | [FSR412_UPSTREAM_ORACLE.md](docs/FSR412_UPSTREAM_ORACLE.md) |
| ANR FG / MetalFX replacement | [ANR_RESEARCH.md](docs/ANR_RESEARCH.md) |
| Input format · status and limits | [FSR411_INPUT_CONTRACT.md](docs/FSR411_INPUT_CONTRACT.md) · [STATE.md](docs/STATE.md) |
| Model sources | [third_party/fsr411/README.md](third_party/fsr411/README.md) |
| Old FSR 4.0.2 model | [architecture](docs/FSR402_ARCHITECTURE.md) · [guide](docs/GUIDE_FSR402.md) |

---

`CREDITS`

The Lossy network keeps the numerical policy of the
[FSR 4 performance project](https://github.com/zgauthier2000/fsr4-shader-performance-overrides)
(release `dll-2026-10-07`), implemented independently on MIT sources. Temporal fixes through October 14,
the October 15 dark-band guard and the October 29 depth-edge clamp keep thin detail and update effects
without motion vectors; a separate PRE for reused frames removes unused network-input work
([measurements](docs/FSR411_QUALITY_UPDATE.md)).

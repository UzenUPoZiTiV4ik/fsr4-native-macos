# FSR4Mac in CrossOver

Use D3DMetal and select **DLSS Super Resolution** in the game. D3DMetal
routes upscaling through MetalFX, where FSR4Mac applies the selected mode.
[Русская инструкция](../../docs/GUIDE.md)

## Prebuilt installer

In FSR4Mac choose your bottle, enable the optional panel and click **Install**.
Alternatively, unpack a release ZIP containing `CrossOver/fsr4-bottle`. Quit all
bottles sharing the CrossOver app before installing, updating or removing.
Run these commands from the unpacked directory, replacing Steam with the bottle name.

~~~sh
bottle="$HOME/Library/Application Support/CrossOver/Bottles/Steam/cxbottle.conf"
./CrossOver/fsr4-bottle install --bottle "$bottle" --crossover "/Applications/CrossOver.app" --panel
~~~

Launch the game in CrossOver and select DLSS. Omit `--panel` to skip automatic
panel launch. Repeat the install command after updating CrossOver or FSR4Mac.
To remove the integration, run the following command.

~~~sh
./CrossOver/fsr4-bottle restore --bottle "$bottle"
~~~

The installer copies its runtime to `~/Library/Application Support/fsr4-native-macos`.
In the panel, use **Upscaler** to select Full, Lite, either Reduced Grid
mode or the system default. Experimental MetalFX variants depend on the device.
Changes also apply to other games using FSR4Mac. The frame generation controls
become available after you [prepare and import ANR](../../tools/anr/README.md).
Restart the game after importing ANR and enable frame generation in the game.
Sharpness, display and diagnostics controls remain in the panel.

 CrossOver 26 requires
an in-place framework change and may request App Management permission. The last
bottle to uninstall restores the backup. CrossOver 24/25 use a separate copy.

## Requirements

- Apple Silicon Mac, macOS 26 or newer. Tested on M5; M1–M4 use a
  half-matrix (`simd`) path with identical output, not benchmarked on
  those chips yet.
- CrossOver 24+ in /Applications or ~/Applications (any name, e.g. a renamed
  copy; elsewhere: pass `--crossover`)
  with a bottle where the game runs with D3DMetal and DLSS enabled.
  CrossOver 26 is supported: see [CrossOver 26](#crossover-26-in-place-d3dmetal)
  below.

The app installs bottles directly. Both installers verify the signed framework
binary and hook. They test arm64 natively and x86_64 when Rosetta is available.
For a universal D3DMetal, both slices must have room for the hook. Check the
selected app, version and architectures in bottle setup before installing.
If you have multiple copies, use **Choose CrossOver…** or pass the exact
app path to the standalone command. A backup from another build will block
restoration. Keep it and check which CrossOver copy you selected.
CrossOver may still need Rosetta to run the game.

The prebuilt installer needs no Xcode, Metal Toolchain download or Python.

## Optional source build

The following legacy Python workflow builds its own hook and panel with
Xcode 26+, the Metal Toolchain and Python 3. It keeps a separate model selection. Use this path only if you intend to build from source.

```sh
xcode-select --install                       # if Xcode is not set up yet
xcodebuild -downloadComponent MetalToolchain
```

### Install from source

1. Unpack the zip to a permanent place, e.g. `~/fsr4-mac`. The bottle points
   at this folder, so don't move or delete it afterwards.
2. Quit the game and close every process of its bottle.
3. In Terminal:

```sh
cd ~/fsr4-mac
python3 tools/crossover/crossover_fsr4.py install --panel --bottle "Steam"
```

Replace `Steam` with your bottle's name (as shown in CrossOver). With a single
bottle `--bottle` can be omitted; with several the installer lists them and
asks you to pick one. A wrong name prints the list of bottles. The installer:

- builds the hook and the FSR 4 panel app;
- finds D3DMetal in CrossOver and prints the mode it uses,
  `D3DMetal: … (redirect)` for CrossOver 24/25 or `(in-place)` for 26+;
- CrossOver 24/25: copies D3DMetal.framework from CrossOver into
  `dist/crossover/` and patches only that copy (`CrossOver.app` itself is not
  modified);
- CrossOver 26: patches CrossOver's own `D3DMetal.framework`, keeping the
  original binary next to it (the app is changed only while installed; see
  below);
- runs the patched binary on a test sequence and checks the result against
  the CLI;
- adds `D3DMETAL_FRAMEWORK_PATH` (24/25) or `FSR4_FRAMEWORK` (26),
  `D3DM_ENABLE_METALFX=1` (DLSS via MetalFX) and a few `FSR4_*` keys to the
  bottle's `cxbottle.conf`, backing it up to `dist/crossover/backups/` first.

### CrossOver 26: in-place D3DMetal

CrossOver 26 keeps GPTK under `Contents/SharedSupport/CrossOver/lib64/apple_gptk/external/`
(older builds use `lib/`, so both are searched), and its `libd3dshared.dylib`
no longer reads `D3DMETAL_FRAMEWORK_PATH`. It loads
`@rpath/D3DMetal.framework/D3DMetal` with `LC_RPATH @loader_path`, so the
framework inside the app has to carry the hook. Install therefore:

- patches `D3DMetal.framework/Versions/A/D3DMetal` in place and copies
  `D3DMetal.fsr4-original` (the untouched original) next to it;
- copies `libfsr4hook.dylib` into the same `Versions/A/` directory;
- writes `FSR4_FRAMEWORK` (the patched binary) instead of
  `D3DMETAL_FRAMEWORK_PATH` into the bottle.

Only those two files change inside the app. The patched binary and the hook
keep their existing ad-hoc signatures; the installer deliberately does not
re-sign them, so restore can put the original bytes back and the framework
still verifies. While installed, `codesign --verify --deep --strict` on the
app reports the replaced binary — that is expected and goes away on restore.

The framework is shared by every bottle. The hook does nothing unless
`FSR4_ROOT` is set, which only bottles that installed FSR 4 have.

On macOS 26, writing inside `CrossOver.app` can require the App Management
permission. If install stops with `cannot write …/Versions/A`, allow
**Terminal** (or **FSR4Mac**) in **System Settings → Privacy &
Security → App Management**, quit CrossOver, and run install again.

Bottles on an external disk are discovered from CrossOver's `BottlePath`
setting or `CX_BOTTLE_PATH`. In the app, **Choose bottle folder…** also lets
you select any folder containing `cxbottle.conf`. In Terminal, use the full
path if the bottle is not configured in CrossOver's search path:

```sh
python3 tools/crossover/crossover_fsr4.py install --panel --bottle "/Volumes/SSD/Bottles/Steam"
```

The first run takes a few minutes. The first game launch also compiles
shaders for the game's resolution (tens of seconds); later launches use the
cache in `build/`.

### Use the source build

For optional ANR frame generation (2x or experimental 3x with **FG-V.B20**), use
the separate `frame-generation anr|anr3x --anr-runtime /path/to/prepared/runtime --bottle ...`
command. It replaces MetalFX FG used by DLSS FG without changing your saved SR
mode, and supports any resolution from `640x360` to `7680x4320`.
[Required inputs, tests and game limitations](../../docs/ANR_RESEARCH.md).
The upstream ANR addon/kit must first be prepared locally; it is not bundled here.

Start the game and select **DLSS** in its graphics settings. The **FSR 4**
panel opens next to the game. Pick a mode from its **Upscaler** list; it applies
at once. **Render and output resolution stay unchanged.**
Switching may cause stutters or pauses while shaders are prepared and history
resets. Try different modes and choose the best image-quality/performance
balance for your game. All listed FSR 4 modes use the 4.1.2 model.

- **FSR 4 Full** (formerly Exact): the full network every frame, quality-oriented.
- **FSR 4 Lite**: AMD's compact INT8 architecture, evaluated every frame; the default.
- **Pixelization fix** (shown with FSR 4 Lite): a wider current-frame
  filter where the network rejects history, so moving hair and thin detail
  are less blocky. Off by default. Its slider sets the strength (0 = as
  without the fix, 0.5 default, 1 = widest and softest) and applies at once.
- **FSR 4 Lossy**: six retrained layers with Nov 22 spark and depth-edge
  rules, shown once `make lossy2-weights` has fetched its weights (or whenever
  **Fast Beta mode** is enabled).
- **FSR 4 Lite Lossy**: retrained compact INT8 network with inference
  reuse; shown with its pinned weights/receipt after `make lite-lossy-weights`
  (or whenever **Fast Beta mode** is enabled).
- **Preserve fine details** (full-grid Lite Lossy, on by default): particle,
  thin-line, and depth-edge history rules (`new_look=1`). Requires whole-frame
  processing, linear input, and output up to 4K. Uncheck (or set `FSR4_NEW_LOOK=0`)
  to disable. See [limits and measurements](../../docs/FSR412_NEW_LOOK.md).
- **Fast Beta mode** (Lossy and Lite Lossy, opt-in): Reduced-Grid Beta 3 running
  on stock base AMD weights (no external GPL weights required). Uses 10-bit
  **Lower VRAM** history by default (-50% history VRAM), fixes dark screen-edge
  lines, supports any upscale ratio (including Native AA on Lite and Full),
  display-resolution and jittered motion vectors, non-linear SDR, Lite Ultra
  Performance, and up to 5K, and unlocks one-click **Beta grid**
  (`Quality (/2.5) | Auto | Fast (/3.5) | Max (/5)`), **Frame skip**
  (`Off | 1 of 4 | 1 of 3 | 1 of 2`), and **Skip quality** (`Auto | High | Fast`,
  shown when Frame skip is active).
- **MetalFX V4**: Apple's regular upscaler, the fastest mode.
- **MetalFX BBR**: Apple's neural upscaler, with a GPU load close to FSR 4 Full.
  V4 and BBR are private macOS implementations. The panel greys out the ones your
  Mac lacks. If one does not start in a game, system MetalFX keeps running and the
  panel says so.
- **Sharpness** and **RCAS** apply immediately. They are part of FSR, so the panel
  hides them with MetalFX.

**The older FSR 4.0.2 model and Lossy Tiled are not in the panel's list.** Use
`FSR4_PROFILE=fsr4` (needs its separately installed weights) or
`FSR4_PROFILE=int8-lite-lossy-tiled`. An old saved mode is
kept until you explicitly select another one, even if its data is unavailable.
The old Lite mode has been removed. Status "FSR 4.1.2 active" means the
game goes through the new FSR model. If it says
inactive, the reason is shown in the panel and in `dist/crossover/hook.log`.
The panel can be reopened with `open "dist/crossover/FSR4 Panel.app"`.

Without the panel: drop `--panel`. The default is `--fsr-version 4.1.2
--profile int8-lite`. For FSR 4 Full use `--fsr-version 4.1.1 --profile exact-fast`,
or `--fsr-version 4.1.1 --profile lossy2` for FSR 4.1.2 Lossy after `make lossy2-weights`.

### Update or remove the source build

Update: quit the game, unpack the new version into the same folder and run
the install command again. On CrossOver 26 the install refreshes
`D3DMetal.fsr4-original` from the current framework if CrossOver was updated
in the meantime.

Remove from the bottle (the folder can be deleted afterwards):

```sh
python3 tools/crossover/crossover_fsr4.py restore --bottle "Steam"
```

Restore puts CrossOver's original `D3DMetal` back (CrossOver 26), or removes
the redirect keys (24/25), and prints the state. If another bottle still uses
the same patched framework, restore leaves it in place and says which bottles
to restore first — the last restored bottle puts the original back. Restore
before updating CrossOver: if CrossOver was already updated, restore removes
the stale backup and hook without overwriting the new framework.

Keys written into the bottle (`D3DM_ENABLE_METALFX` is left on restore in
case you set it yourself):

| Key | CrossOver | Value |
| --- | --- | --- |
| `D3DMETAL_FRAMEWORK_PATH` | 24/25 | `dist/crossover/D3DMetal.framework/Versions/A/D3DMetal` |
| `FSR4_FRAMEWORK` | 26+ | `<CrossOver.app>/…/D3DMetal.framework/Versions/A/D3DMetal` |
| `FSR4_HOOK_LOG`, `FSR4_ROOT`, `FSR4_REPLACE`, `FSR4_VERSION`, `FSR4_PROFILE`, `FSR4_PANEL` | both | as before |

## Troubleshooting

- `D3DMetal.framework not found`: pass the CrossOver you play with, e.g.
  `--crossover "$HOME/Applications/CrossOver_patched.app"`. In the app: **Choose…**.
- If macOS blocks writes to `D3DMetal.framework/Versions/A`, quit CrossOver.
  In FSR4Mac, click **Open App Management** or open **System Settings →
  Privacy & Security → App Management**. Allow **FSR4Mac** for the manager
  or **Terminal** for the command-line installer. Reopen the app you allowed
  and retry. If it already has permission, check that your account can write
  to the selected CrossOver app.
- Restore says another bottle still uses the D3DMetal: restore that bottle
  first; the framework stays patched until the last bottle is restored.
- For `xcrun: error` or `metal: not found` in a source build, install the Metal Toolchain.
- Panel shows "no data": the game hasn't used DLSS yet, or the bottle wasn't
  restarted after install.
- Problems with ghosting or smearing: press **Record diagnostics** in the
  panel, move the camera, and attach `dist/crossover/captures/<folder>` and
  `hook.log` to a GitHub issue.

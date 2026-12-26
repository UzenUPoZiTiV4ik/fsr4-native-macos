# Native MetalFX runtime

The universal arm64/x86_64 hook can run FSR 4.1.1 Full and FSR 4.1.2 Lite from a
relocatable folder. It requires Apple Silicon and macOS 26 or later.
The game must allow loading the hook. Upscaling requires MetalFX Temporal. Frame generation independently requires MetalFX interpolation.
The CrossOver installer uses the matching arm64 and/or x86_64 slices of the same prebuilt hook.
The app copies generated shader sources and model data to
`~/Library/Application Support/fsr4-native-macos/BottleRuntime`.
The panel, logs and shared settings stay under `dist/crossover` in the support folder.
Metal compiles device-specific pipelines at runtime without external developer tools.

## Manager build

Install Xcode with both the macOS and iPhoneOS SDKs. Follow the
[model import steps](DEVELOPMENT.md#build-from-source) once per checkout.
From the repository root, build a local preview and check it in an isolated test environment.

```sh
GITHUB_REPOSITORY=UzenUPoZiTiV4ik/fsr4-native-macos python3 tools/installer/build_app.py 5.0 --out dist/preview
app="$PWD/dist/preview/FSR4Mac.app"
codesign --verify --strict --deep "$app"
bash tests/installer/mfxswitch/test.sh "$app"
bash tests/installer/mfxswitch/live_modes.sh "$app"
```

The version above labels a local development build. Keep the app in its
final location before configuring a game, since launch options refer to its path.

The app packages the current working tree. It includes Full and Lite for the 1080, 2160 and 4320 tiers, both normal
and Ultra Performance networks and all 16 combinations of the four binary
input flags for linear color. The unified game and bottle list launches Mac games directly and
offers a per-game Steam helper under `Contents/Helpers/FSR4Steam`. The helper
replaces its process with the game and passes through Steam’s arguments. FSR4Mac can be closed
once setup is complete. See [Steam setup](PLAY.md#mac-game-on-steam).

Development builds derive the MFXSwitch ID from `GITHUB_REPOSITORY` or the
GitHub fetch URL of `origin` and append `.local`. Without either, the ID is
derived from the checkout path. Set `MFXSWITCH_PROVIDER_ID` to override the
base ID before the suffix is added.

## Release build

Use a clean Git checkout on Apple Silicon, macOS 26 or later, Xcode with
the macOS and iPhoneOS SDKs, and Python 3. Import the verified Lite inputs
once per checkout. Keep generated data under the ignored `build/` folder.

```sh
python3 tools/fsr412/import_model.py --dll /path/to/amdvkffx64.dll --with-shaders
GH_REPO=OWNER/REPO make release INSTALLER_VERSION=v5.3
python3 tools/installer/release.py v5.3 --check-repo OWNER/REPO
(cd dist/release && shasum -a 256 -c SHA256SUMS)
```

Replace `OWNER/REPO` with the GitHub destination. The release ID is
`io.github.owner.repo` in lowercase. The ZIP check compares both bundled
manifests with the destination before upload.

For a fork, point `origin` at the fork and `upstream` at the original project.
With this layout, omit `GH_REPO` to derive the release ID from the fork.
If the only remote is `origin` and it points to the original project, run

```sh
git remote rename origin upstream
git remote add origin https://github.com/OWNER/REPO.git
```

A single explicit push URL on `origin` also works. To keep the existing
remotes, put the base ID in the gitignored `.env.local` at the checkout root.
Replace `owner.repo` with the lowercase GitHub owner and repository name.

```dotenv
MFXSWITCH_PROVIDER_ID=io.github.owner.repo
```

Development builds append `.local` automatically. An exported
`MFXSWITCH_PROVIDER_ID` takes precedence over the file. GitHub Actions builds
with `GITHUB_REPOSITORY` ignore the file. An explicit `GH_REPO` rejects
conflicting IDs. The ZIP check always uses the destination passed to
`--check-repo`.

The version is an example. The release target runs the installer tests and
builds from the current commit. It validates the extracted app signature,
universal libraries, manifests, Mac override modes, iOS linking and resource
copy, compares the CrossOver ZIP with the embedded payload and verifies the
DMG. It writes `FSR4-Installer-v5.3.dmg`, `FSR4-Mac-v5.3.zip`,
`fsr4-mac-v5.3-crossover.zip`, `SHA256SUMS` and the signed update feed
`FSR4Mac-update.json` under `dist/release/`.
The app in the DMG and Mac ZIP includes the iOS SDK. ANR assets are imported
separately. Signing is ad hoc. The command does not notarize, tag or publish.

### Update feed

Installed copies read `FSR4Mac-update.json` from the latest GitHub release. Upload
it together with the archives and tag the release `crossover-vX.Y`, because the
feed links to that tag. While the latest release has no such file, installed
copies find no updates. They never see prereleases.

The feed contains the version, size and SHA-256 of the Mac ZIP and an Ed25519
signature. The app verifies the signature with the public key from
`tools/installer/update.json`, then checks the archive, bundle ID, version and code
signature before it swaps the two copies in one step. It never installs an
older version.

The private key is in the maintainer's login keychain as
`org.fsr4mac.update-signing`. `python3 tools/installer/updates.py check-key` tells
whether this Mac has it. Keep a backup: without the key nobody can publish
updates, and users would have to download the next version by hand. Never commit it.

Forks and development builds have no feed and never check for updates. To give
a fork its own updates, delete the original settings and run
`python3 tools/installer/updates.py create-key --repository OWNER/REPO`.

## Release checks

Use an isolated Python environment for tests. NumPy exercises the numeric
reference checks. The optional zstandard package enables ANR archive tests.
These dependencies stay on the development Mac.

```sh
python3 -m venv build/test-env
source build/test-env/bin/activate
python3 -m pip install numpy zstandard
make test
make test-fsr4-panel-ui
```

The AppKit test needs a GUI session. For GPU checks on Apple Silicon, run
the following from the repository root. Set `app` to the extracted candidate.
The live test changes modes on a single scaler in an isolated home directory.

```sh
app="$PWD/build/launcher/FSR4Mac.app"
bash tests/installer/mfxswitch/test.sh "$app"
bash tests/installer/mfxswitch/live_modes.sh "$app"
make test-fsr41x-rg-gpu test-fsr411-reset test-fsr411-cache-gpu
```

- `make test-fsr412-optimization` needs the optional Lite Lossy fixtures
  from `make lite-lossy-weights`. For additional source-only tests, run
  `make lossy2-weights` and `make test-fsr412-new-look`. Keep the optional
  weights out of release archives.
- For ANR, set `ANR_RUNTIME` to the [built runtime](../tools/anr/README.md)
  and export it before running `make test` and
  `make test-anr-ui test-anr-live test-anr-motion`. The live test covers SDR and HDR.
- To test installation and removal safely, use the temporary framework copy below.
  This exercises the Swift installer and simulates missing Rosetta. The override
  restricts discovery to the test copy. The example
  uses the CrossOver 26 framework layout. Change `external` for other versions.

```sh
(
  set -eu
  tmp=$(mktemp -d)
  external=Contents/SharedSupport/CrossOver/lib64/apple_gptk/external
  original="/Applications/CrossOver.app/$external"
  copy="$tmp/Test.app/$external"
  ditto "$original" "$copy"
  FSR4_INSTALLER_CROSSOVER="$tmp/Test.app" FSR4_INSTALLER_ROOT="$tmp/support" \
    FSR4_INSTALLER_BOTTLES="$tmp/Bottles" FSR4_E2E="$app/Contents/Resources/CrossOver" \
    build/tests/installer_test
  binary=D3DMetal.framework/Versions/A/D3DMetal
  cmp "$original/$binary" "$copy/$binary"
  echo "Test files are in $tmp"
)
```

Before publishing, check a real native Steam game, a NotProton game and a
standalone CrossOver bottle. Confirm that FSR4Mac shows active upscaling
and that switching models works during play. Verify the optional panel, ANR
selection and removal on the bottle. The iOS packaging test links a device
binary and checks resources. Rendering still needs a physical device.

## Live activity

FSR4Mac shows hosts that loaded the hook above the game library.
The dot reflects the latest activity from **either** upscaling or frame
generation. A solid green dot means activity within the last second. A green
ring covers the next nine seconds. Yellow means the library is loaded and
neither feature has produced a frame in the past ten seconds.

**Upscaling active** covers FSR 4 and MetalFX. A separate frame generation
line identifies MetalFX, ANR 2×, ANR 3× or system fallback and reports GPU
time when available. A paused game can retain its last measurements for
one minute. For Steam games, the manager remembers setup when the library
loads, even before the first upscale.

FSR4Mac stays in the Dock after its window closes. Click the Dock icon to open
the window again.

The active row shows the logical input and output resolutions
and the rate of successful upscales for the most recently used scaler. FPS is
measured over the trailing second after a half-second warmup. It excludes
generated frames and counts encodes, so it can differ from presentation FPS.
A gap longer than 100 ms and five normal frame intervals starts a new window.
A brief transition retains the last stable reading while the window fills.

On supported classic Metal command buffers the hook samples compute passes
inside the upscale at most 20 times per second. The GPU cost is the mean of
completed samples in the same window, excluding unrelated game passes.
It includes any stalls during those passes. The readout omits this number
when timestamps are unavailable, including Metal 4 command buffers.

Each managed hook locks a private per-process record in
`~/Library/Caches/fsr4-native-macos/activity-v1`. The shared record starts with
a 64-bit monotonic timestamp. Updated hooks append the two resolutions, FPS,
a fallback flag, mean upscale time in nanoseconds, Steam metadata and
frame generation activity. Publication is limited
to 10 Hz per scaler. FSR4Mac checks once a second and drops
unlocked records after a crash. Hosts with isolated home directories may not
be visible. Restart games after updating the hook.

## Frame generation

The universal hook includes the ANR frame interpolator. FSR4Mac imports
a [locally built FG-V.B20 runtime folder](../tools/anr/README.md) into `ANR/current` under
`~/Library/Application Support/fsr4-native-macos`. FSR4Mac and CrossOver
panel share `dist/crossover/fg-settings.conf` under the same root. A managed
hook starts without ANR interception if the runtime is absent or inaccessible.
Restart the game after import. Already running games keep their original model
directory when a new version is imported. Legacy V.B14 preparation remains
available through the [command-line workflow](ANR_RESEARCH.md).

## Mode selection

The global preference is `~/Library/Application Support/fsr4-native-macos/override-mode`.
The provider, Steam helper, direct launcher, managed NotProton runtime and new
managed bottle installs read it at startup. A background directory watcher
picks up atomic replacements of the preference file. At the next encode the
hook consumes the in-memory mode, resets temporal history for each scaler
that switches and starts a fresh FPS sample. No per-frame file polling is
needed for this selection. A direct launch passes a fallback
for games that cannot read the file. FSR4Mac runs the Swift bottle installer in process. The standalone CrossOver
ZIP exposes the same installer through the `fsr4-bottle` command. Both stage and sign
a copy of the local framework and verify the binary and hook signatures.
The installer probes the arm64 slice natively and checks the Intel slice under Rosetta when available.
A failed load test blocks installation. Without Rosetta only the Intel probe is skipped.
Managed panels write the same `override-mode` preference as FSR4Mac. Editing
sharpness, pixelization or reduced-grid parameters leaves the upscaler unchanged.
Standalone source installs keep their own panel profiles.

Passthrough uses the original scaler and keeps the hook ready for later switches. An isolated helper requests a
1280×720 → 1920×1080 temporal scaler and reports the class returned by macOS.
A game with a different descriptor may get another implementation. Experimental
V3, V4 and BBR depend on private implementation details. The helper checks the
initializer and encode signatures and attempts creation. BBR also requires a
successful Metal tensor allocation. The game repeats those checks on its own
device. A failed initialization uses the system factory. A Metal 4 scaler gets the
matching Metal 4 implementation when macOS has one. The helper checks only the
classic API. Successful probing
cannot guarantee rendering on every game or OS version.

The performance rating uses Apple M5 patterned-motion GPU medians at 1080p. The FSR figures
come from the earlier combined optimization build (four-mode test), and the
MetalFX figures from the version comparison. These are reference measurements
from separate runs. The final integrated FSR stack was measured on gradient
and mixed motion only.

| Mode | GPU ms |
| --- | ---: |
| FSR 4 Lite | 1.702 |
| FSR 4 Full | 2.724 |
| FSR 4 Lite RG | 1.842 |
| FSR 4 Full RG | 2.060 |
| MetalFX V3 | 0.659 |
| MetalFX V4 | 0.663 |
| MetalFX BBR | 2.712 |

Performance is High below 1 ms, Medium from 1 to under 2.5 ms and Low
from 2.5 ms upward. Hover over the ratings for the reference time. Actual
performance depends on the GPU and game. Quality is a qualitative guide.
Full is High, V3 and V4 are Low, and the remaining measured modes are Medium.
Passthrough inherits both ratings from the detected variant when known.

## Standalone runtime build

Use a checkout with the project's shader translation tools, imported shader
inputs and model data. Python 3, Clang and the macOS SDK are build tools.
The source package build does not invoke the offline Metal compiler.

```sh
python3 tools/native/build_runtime.py build/native-runtime
```

Choose a new output directory for each build. The default creates four
configurations for the settings observed in Resident Evil 4. It pairs
Full (`exact-fast`) and Lite (`int8-lite`) with the 1080 and 2160 tiers.
The latter includes 1440p. Outputs taller than 2160 pixels, such as 3456x2232
on a 16-inch MacBook Pro, need `--tiers 4320`. The manager build includes it,
the iOS resources do not. That tier allocates 332 MB of scratch memory for Full
and 399 MB for Lite, about four times the 2160 tier. Reduced Grid can use a
smaller tier for the same output. The default uses reversed depth, low-resolution
unjittered motion, linear color and no auto exposure.

To include more configurations, pass space-separated lists. The builder
generates the product of the lists. Each variant has five comma-separated
integers in this order.

| Field | Values |
| --- | --- |
| Reversed depth | 0 or 1 |
| Low-resolution motion vectors | 0 or 1 |
| Jittered motion vectors | 0 or 1 |
| Color space | 0 linear, 1 nonlinear, 2 sRGB, 3 PQ |
| Auto exposure | 0 or 1 |

```sh
python3 tools/native/build_runtime.py build/native-extended \
  --profiles exact-fast int8-lite int8-lite-pixfix \
  --tiers 1080 2160 --presets normal ultraperformance \
  --variants 1,1,0,0,0 0,1,1,2,0
```

Use `--help` for all profile choices. Legacy Lossy profiles require their
own imported data. Live Reduced Grid uses the underlying `exact-fast` or
`int8-lite` network, so include that profile and the presets it needs.
Tiled Lossy, experimental new-look and diagnostic reference kernels requiring
offline compiler flags are outside this builder's scope.

## Host integration

Keep the folder together. Load `libfsr4hook.dylib` in the compatible host
with `FSR4_ROOT` pointing at the folder and `FSR4_REPLACE=1`. Use
`FSR4_PANEL=0` and `FSR4_SETTINGS=none` for a standalone session. Select
`FSR4_VERSION=4.1.1` and `FSR4_PROFILE=exact-fast` for Full or
`FSR4_VERSION=4.1.2` and `FSR4_PROFILE=int8-lite` for Lite. Leave
`FSR4_MODEL=auto` for device selection and leave build directory overrides unset.

The package includes generated MSL, bindings, tables, initializers and native
model data. The marker `build/runtime-msl-v1` disables external generation
in the 4.1.x runtime. Metal compiles the selected source on the device when
the runtime first creates a session and retains the pipelines for that session.
This can add first-use latency. An absent configuration causes the live hook
to fall back to the original MetalFX encode. The hook cannot translate a new
HLSL or SPIR-V variant on the player's machine.

## Discovery for other launchers

Prefer [MFXSwitch v1](MFXSWITCH.md) when following the user's
choice. Check `default` under `~/Library/Application Support/MFXSwitch/`,
then under `/Library/Application Support/MFXSwitch/` only if the user entry
is absent. Read `manifest.json` and resolve `lib/libMFXSwitch.dylib` there.
See [optional upscaler model selection](MFXSWITCH.md#optional-macos-upscaler-model-selection)
for per-process control. FSR4Mac registers `Contents/Resources/MFXSwitch`
by default and switches to `Contents/Resources/MFXSwitchANR`
after ANR import. Both variants use the same universal hook as the manager.
Without an explicit `FSR4_ROOT`, the packaged hook finds its assets relative
to the loaded library. It reads `~/Library/Application Support/fsr4-native-macos/override-mode`
at startup, follows changes during play and defaults to Full. The standalone builder omits the registration
manifest. Test a packaged app with
`tests/installer/mfxswitch/test.sh "/path/to/FSR4Mac.app"`.
Run `tests/installer/mfxswitch/live_modes.sh "/path/to/FSR4Mac.app"` on
a Metal-capable Mac to check live transitions on a single classic scaler.

### Direct FSR 4 discovery

Use Launch Services to find the app with bundle identifier
`org.fsr4mac.installer`. Read the `FSR4Runtime` dictionary in its Info.plist.
Resolve `Root` relative to the app bundle and `Library` relative to that root.
Check that both paths stay inside the intended bundle, that the library has the
host architecture, and that `build/runtime-msl-v1` exists under the root.
Follow the [dylib trust policy](MFXSWITCH.md#dylib-trust) for the loading
process. For `DYLD_INSERT_LIBRARIES`, pass the same resolved absolute library
path you checked. The bundle identifier does not authenticate a publisher.

| Key | Value for this build |
| --- | --- |
| SchemaVersion | 1 |
| LiveABI | 2 |
| Profiles | exact-fast, int8-lite |
| Root | Contents/Resources/NativeRuntime |
| Library | libfsr4hook.dylib |

Suggested policy for host integrations is a per-game **Use FSR 4** toggle.
Default it on when a compatible, trusted runtime and a supported rendering
path are present. Store explicit opt-outs independently from installation
detection. Recheck at launch and keep the normal renderer if unavailable.

- **NotProton** uses the [macOS library plugin format](https://github.com/NotProtonNot/NotProton/wiki/04-Get-Your-macOS-Library-Inside-of-the-Process).
  The installer writes `~/Library/Application Support/notproton/plugins/60-fsr4-mac.conf`
  and copies the universal runtime to `~/.local/share/fsr4-mac/notproton`.
  The plugin uses the same runtime settings as the native launcher. NotProton
  controls loading through its per-game switch. No Steam configuration edits or
  persistent bottle changes are needed. The installer lists games with an
  explicit NotProton mapping, then games covered by Steam's default tool. Without
  either, NotProton picks its first runner for Windows-only games and does not
  record that in `config.vdf`. The installer therefore treats an installed
  `compatibilitytools.d/notproton*` runner as the default. For both defaults it
  requires a Windows executable and no Mac app, since a default is ambiguous for
  Mac titles.
- **Recompiles and emulators** such as NxNative can keep their existing
  MetalFX Temporal renderer. Load the hook before the first scaler factory
  call and keep using the normal MetalFX descriptor and encode methods.
  See the [Swift integration examples](INTEGRATION.md)
  for both child-process and in-process loading. No direct encoder adapter
  is required for this path.

### iOS static library

FSR4Mac ships an arm64 iOS 26+ archive for direct temporal upscaling.
An IPA builder such as NxNative can find it through
[MFXSwitch](MFXSWITCH.md#optional-ios-static-libraries).
The SDK contains `iOS/lib/libMFXSwitch.a`, `iOS/include/` and `iOS/Resources/`.
Both Mac registration variants expose the same SDK. Hosts implement their
own model picker and MetalFX fallback.

1. Use the same provider installation for the archive, headers and resources.
   The iOS catalog is `ios.upscalerModels`. FSR4Mac advertises `ios.api` as `mfxswitch-v1`.
   Check for available operations at runtime as shown below.
2. Link `iOS/lib/libMFXSwitch.a` with Foundation, Metal, libc++ and zlib. Add
   `iOS/include` to the header search paths. An adapter that uses Apple's
   scaler types also links MetalFX.
3. Copy `iOS/Resources/` as `FSR4/` in the
   iOS app bundle. Pass the absolute path to this copy as `assetRoot`.
   FSR4Mac specifically uses `Graphs/`, `Models/` and `Shaders/`, including
   `Graphs/runtime-msl-v1`. Keep Metal sources as resources for compilation
   on device. No other provider files go into the IPA.

#### Querying upscaler models

Include `mfxswitch.h` from `iOS/include` in the host or its Swift bridging header. The linked
library exposes the same ordered IDs and display names as `ios.upscalerModels`.
The host can build its picker before it has an asset path or Metal device.

```c
const MFXSwitchAPI *api = mfxswitch_get_api(MFXSWITCH_ABI_V1);
if (!api || api->abiVersion != MFXSWITCH_ABI_V1 ||
    !MFXSWITCH_HAS(api, upscalerModelCount) || !MFXSWITCH_HAS(api, upscalerModelAt) ||
    !MFXSWITCH_HAS(api, selectUpscalerModel) || !MFXSWITCH_HAS(api, encode) ||
    !MFXSWITCH_HAS(api, invalidateOwner) || !MFXSWITCH_HAS(api, releaseOwner))
    return; // Keep system MetalFX.
for (uint32_t i = 0; i < api->upscalerModelCount(); ++i) {
    const MFXSwitchUpscalerModel *model = api->upscalerModelAt(i);
    // Display model->name and save model->identifier for selection.
    // model->derivedFrom is optional metadata for grouping variants.
}
```

The query functions read an immutable catalog. Returned pointers and UTF-8
strings remain valid for the process lifetime. Do not free them. An index
at or beyond the count returns NULL. Save IDs rather than positions.
The catalog describes models built into the library. It does not probe GPU
capabilities or check for missing assets. The host adds system MetalFX.

#### Selecting an upscaler model

Use the validated table from [mfxswitch.h](../src/live/ios/mfxswitch.h).

```c
int accepted = api->selectUpscalerModel(assetRoot, model->identifier);
```

Call once per process after the user chooses a model and before starting
renderer threads or encoding frames. Pass an absolute filesystem path
to the bundled asset directory and the queried UTF-8 identifier. The
selection is process-wide. The host owns persistence and the system option.
For system MetalFX, skip the call and use the native scaler.

Use the [MFXSwitch model ID](MFXSWITCH.md#well-known-ids)
for both the macOS and iOS C APIs. FSR4Mac maps each ID to an internal
profile. CLI arguments and `FSR4_PROFILE` still use the profile column.

| MFXSwitch ID | Display name | Runtime profile |
| --- | --- | --- |
| `mfx.amd.fsr.4.1.2` | FSR 4 Lite | `int8-lite` |
| `mfx.amd.fsr.4.1.1` | FSR 4 Full | `exact-fast` |
| `int8-lite-lossy` | FSR 4 Lite RG | `int8-lite-lossy` |
| `lossy2` | FSR 4 Full RG | `lossy2` |

The two RG entries report their corresponding base ID in `derivedFrom`.
Pass the RG entry's own identifier to select that variant.

The function returns 1 when it accepts the configuration. It sets process
environment variables for the live encoder and disables desktop settings
and offline compilation. It returns 0 for an unknown model, an invalid
root, a missing runtime marker or an environment setup failure. Acceptance
does not guarantee that every shader or frame is supported.

```objc
#import <Foundation/Foundation.h>
#include "mfxswitch.h"

// At launch. Pass nil as modelID for system MetalFX.
static BOOL configureUpscaling(const MFXSwitchAPI *api, NSString *modelID) {
    NSString *root = [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"FSR4"];
    return modelID.length && api->selectUpscalerModel(root.fileSystemRepresentation, modelID.UTF8String);
}
```

Populate [`MFXSwitchFrameV1`](../src/live/ios/mfxswitch.h) for each supported frame.
Zero-initialize the structure, set `structSize = sizeof(frame)` and
`abiVersion = MFXSWITCH_ABI_V1`, and supply a stable scaler owner. Preserve
the MetalFX jitter, motion scales, reset flag and logical dimensions. Each
surface has its own allocation size and pixel offsets. For example, when a
game supplies a reactive mask, preserve it for fallback. The optional
[`ignoresReactiveMask()` query](MFXSWITCH.md#reactive-masks) reports
whether the selected model will ignore it.

```objc
if (mask) {
    frame.reactiveMask = (MFXSwitchSurface){
        (__bridge void *)mask, (uint32_t)mask.width, (uint32_t)mask.height,
        maskOffsetX, maskOffsetY
    };
}
```

Call `api->encode(&frame)` only after configuration succeeds. On 1,
the provider recorded work in the supplied command buffer. On 0, call
`api->invalidateOwner(frame.device, frame.owner)` and encode MetalFX
with the original inputs, including the mask. The host commits the buffer.
Reset history when switching paths and call `api->releaseOwner(device, owner)`
when retiring a scaler. FSR4Mac ignores the mask without forcing fallback.

The FSR-specific `fsr4-live-v2` interface remains available through
`fsr4_ios.h` and `fsr4_live.h`. Add `include` and `include/live` to the header search paths. Keep `include/common`
when copying those headers. Its `Fsr4LiveFrameV2` layout is unchanged.

To build only the archive and headers, run `python3 tools/native/build_ios.py build/ios-sdk`
with a new output directory and the iPhoneOS SDK installed. The build
links a device executable and checks that both encoder implementations
survive dead stripping. For a complete SDK add `--runtime <NativeRuntime>`
pointing to a prepared installer runtime from the same revision.

## GPU parity check

On an M5 with matching offline Full and Lite caches in the checkout's
`build` directory, compare output, history and recurrent state against the
native package. Use both resolution tiers.

```sh
make build/tests/fsr411_mpp_ab
for height in 1080 1440; do
  width=$((height * 16 / 9))
  build/tests/fsr411_mpp_ab "$PWD/build/native-runtime" \
    --before-root "$PWD" --before-build "$PWD/build" --current-baseline \
    --size "$((width / 2))" "$((height / 2))" "$width" "$height" \
    --models lite,exact-fast --rounds 2 --verify-every-frame \
    --report "build/native-parity-$height.json" || exit 1
done
```

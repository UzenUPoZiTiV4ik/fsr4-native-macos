# MFXSwitch v1

MFXSwitch lets compatible apps share a default provider for MetalFX upscaling
and frame generation. Launchers and games can discover the user's choice
without knowing which app installed it. FSR4Mac is one implementation.
See the [launcher and renderer examples](../README.md#integrate-with-a-launcher-or-recompiled-game).

## Discovery

The MFXSwitch registry lives in the current user's Application Support folder.
Each entry in `providers/` is a directory or a symlink to a provider inside an
installed app. Resolve `default` once and read `manifest.json` and the library
from the same directory.

```text
~/Library/Application Support/MFXSwitch/
├── default -> providers/io.github.uzenupozitiv4ik.fsr4-native-macos
└── providers/
    └── io.github.uzenupozitiv4ik.fsr4-native-macos/
        ├── manifest.json
        ├── libMFXSwitch.dylib
        ├── …                            (provider-specific Mac files)
        └── iOS/                         (optional)
            ├── libfsr4.a
            ├── Resources/
            │   ├── Graphs/
            │   ├── Models/
            │   └── Shaders/
            └── include/
                ├── common/fsr4_input.h
                └── live/
                    ├── fsr4_ios.h
                    └── fsr4_live.h
```

The `default` symlink selects one provider for the user. Hosts can follow it,
choose a provider by ID for a particular game, or disable overrides for that
game. Recheck the selection at launch. If the selected provider is missing,
untrusted or incompatible, use system MetalFX. Discovery alone grants no trust.

## Registration and user choice

Providers coordinate through the filesystem. A provider app may register
itself at launch and claim an absent default using exclusive link creation.
FSR4Mac does both on each normal launch, including after an earlier unregister
or clear. Discovery by hosts and background checks leave the registry unchanged.

The release pipeline uses `io.github.uzenupozitiv4ik.fsr4-native-macos` for
FSR4Mac. Local builds from `build_app.py` or `make installer` append `.local`,
even when given a release version. Registering a new copy updates the symlink
for that ID, so both builds can coexist. A selected ID follows its latest
registration.

FSR4Mac advertises `temporal-upscaling` until ANR is installed. Successful import
atomically switches its provider symlink to a second signed bundle directory
that also advertises `frame-generation`. This reports capability regardless of
the selected mode. FSR4Mac rechecks setup on launch and activation.
App updates at the same path automatically supply the new manifest and library
through the link. Switching capabilities leaves `default` alone.

- Register under `providers/<id>`. The directory name or symlink name must
  match the manifest ID. Registration alone leaves the default unchanged.
- Use a relative `default` symlink to `providers/<id>`. When a default already
  exists, a provider **must ask the user before making itself the default**.
  Show the current selection. A dangling link still counts. If the user
  declines or the target changes before confirmation, leave it untouched.
- **Clear Default** keeps the provider registered and selects the most recently
  installed alternative as described below. If none is available, remove the
  default link so hosts use system MetalFX.
- **Unregister** applies the same clearing rule before removing the active
  provider. Removing any other registration leaves the default untouched.
  Never replace a regular file or directory at `default`.
- Any provider may offer a UI to list and manage other registrations and the
  shared default. Identify the affected provider and the effect on the default
  before applying the user's choice. Removing a registration does not authorize
  deleting the app or the resources its link points to.
- Hosts may offer a per-game picker. Save these choices separately from the
  shared default. No central registry service or installer is required.

### Selecting the next default

Exclude the outgoing provider. Consider registrations with a readable v1
manifest matching their ID and a readable `libMFXSwitch.dylib` inside
the resolved provider directory. Skip dangling links and invalid entries.
Rank by creation time of the entry under `providers/` (macOS `lstat` and
`st_birthtimespec`). For a symlink this measures registration time, even if the
target app is older. Break ties by ascending provider ID. Never load candidate
libraries during selection. Each host still checks trust and compatibility
before loading the selected library.

## MFXSwitch manifest

Each MFXSwitch provider supplies a UTF-8 `manifest.json` at its root.
The release ID for [fsr4-native-macos](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos)
uses the lowercase GitHub owner and repository name. Keep the ID stable across
updates, installation moves and repository transfers so saved preferences survive.

```json
{
  "schemaVersion": 1,
  "id": "io.github.uzenupozitiv4ik.fsr4-native-macos",
  "name": "FSR4Mac",
  "version": "4.7",
  "kind": "manager",
  "overrides": ["temporal-upscaling", "frame-generation"],
  "ios": {
    "staticLibrary": "iOS/libfsr4.a",
    "headers": "iOS/include/live",
    "architecture": "arm64",
    "minimumOSVersion": "26.0",
    "overrides": ["temporal-upscaling"],
    "api": "fsr4-live-v2",
    "resources": "iOS/Resources",
    "models": [
      {"id": "int8-lite", "name": "FSR 4 Lite"},
      {"id": "exact-fast", "name": "FSR 4 Full"},
      {"id": "int8-lite-lossy", "name": "FSR 4 Lite RG"},
      {"id": "lossy2", "name": "FSR 4 Full RG"}
    ]
  }
}
```

| Field | Meaning |
| --- | --- |
| `schemaVersion` | Required integer. Version 1 hosts skip unsupported schema versions. |
| `id` | Required stable reverse-DNS identifier matching the provider directory name. |
| `name` | Required display name for selection menus. |
| `version` | Optional provider version string for diagnostics. |
| `kind` | Optional provider type. Use `model` for one mode or model and `manager` for a provider with its own UI for choosing among multiple modes, models or upscalers. |
| `overrides` | Required array of features the provider may replace. Hosts ignore unknown values. |
| `ios` | Optional iOS device SDK. Existing macOS hosts can ignore it. |

A manager remains one loadable provider. For example, FSR4Mac lets users
select Full or Lite in its app. A host can label managers in a picker without
implementing their settings UI. Treat missing or unknown `kind` as unspecified.
The field confers no authority to change other registrations.

| Override | MetalFX feature |
| --- | --- |
| `temporal-upscaling` | Temporal upscaling |
| `spatial-upscaling` | Spatial upscaling |
| `frame-generation` | Frame interpolation |

## Optional iOS static libraries

An IPA builder can resolve `default` or a chosen `providers/<id>` once at
build time and read `manifest.json` there. Use the same resolved provider
for the whole build. Skip the iOS integration when `ios` is absent, its
`api` is unknown, or the target architecture or OS is incompatible.
Only `ios.overrides` describes the static library. The top-level list
describes the Mac dylib, which may also support frame generation.

Resolve `staticLibrary`, `headers` and `resources`
relative to the provider directory. Accept only trusted paths. Reject
absolute paths, parent traversal and links outside the trusted installation.
The two FSR 4 providers can share resources within the same signed app.
Link the archive and use the header search path on the build machine.
Copy only the directory at `ios.resources` into the target, for example
as `FSR4/`. Preserve the directory hierarchy. No Mac runtime files are
needed. The SDK is self-contained under `iOS/`.

`api` identifies the provider's calling convention. For `fsr4-live-v2`,
see [the FSR 4 selection and encode API](NATIVE_RUNTIME.md#ios-static-library).
A host can use `models` to populate its own launcher. Display each `name`
and save its opaque `id` with the provider ID. Include a system MetalFX
choice and use it if a saved ID disappears. On device, the linked FSR 4
library provides [model queries](NATIVE_RUNTIME.md#querying-models) through
`fsr4_ios_model_count()` and `fsr4_ios_model_at(index)`. The host can skip
embedding the manifest. The device has no dependency on the Mac registry.
Changing the Mac default does not change an existing IPA.

## macOS loading and fallback

Load `libMFXSwitch.dylib` once in the rendering process before creating
the first MetalFX object. The library must match the host process architecture.
Keep it loaded for the process lifetime. Version 1 defines a single active
provider per process.

Providers initialize on load, locate their own resources and manage their own
settings. Hosts continue using Apple's MetalFX API. Providers must pass all
undeclared features through to system MetalFX and use the system implementation
when disabled or unable to handle a particular request. For example, a temporal
override must preserve spatial upscaling and fall back to MetalFX Temporal for
unsupported input configurations.

# MFXSwitch v1

MFXSwitch lets compatible apps share a default provider for MetalFX upscaling
and frame generation. Launchers and games can discover the user's choice
without knowing which app installed it. FSR4Mac is one implementation.
See the [launcher and renderer examples](../README.md#integrate-with-a-launcher-or-recompiled-game).

## Discovery

Registry entries point to installations. A package manager, a standalone app
or an installer can supply a provider anywhere the host trusts.

| Scope | Registry |
| --- | --- |
| Current user | `~/Library/Application Support/MFXSwitch/` |
| Machine | `/Library/Application Support/MFXSwitch/` |

For a default, look for `default` in the user registry first. Only if it is
absent, check the machine registry. Follow the link in its original scope.
For an explicit provider ID, look up `providers/<id>` in the same order.
A user entry shadows the machine entry with the same ID. A dangling or invalid
entry counts as present. Fall back to system MetalFX on validation failure.

```text
MFXSwitch/
├── default -> providers/<id>
└── providers/
    └── <id> -> installed provider directory
```

Resolve the selected directory once per launch or IPA build. Read its
`manifest.json`. Paths below are fixed relative to the provider directory.
Use symlinks for installation-specific layouts. The manifest contains no path fields. The registration
name must match the manifest ID. The installation folder can have any name.

```text
MFXSwitch/                         (FSR4Mac provider example)
├── manifest.json
├── lib/libMFXSwitch.dylib
├── include/mfxswitch.h            (optional for macOS)
└── iOS/                           (optional)
    ├── include/mfxswitch.h
    ├── lib/libMFXSwitch.a
    └── Resources/                 (provider-defined contents)
```

FSR4Mac places the signed universal library in `Contents/Frameworks/`.
`Contents/Resources/MFXSwitch` and `Contents/Resources/MFXSwitchANR`
each link `lib/libMFXSwitch.dylib` to `../../../Frameworks/libMFXSwitch.dylib`.
The second variant shares the first variant's headers and iOS SDK. The Mac hook
finds its private models and shaders in `Contents/Resources/NativeRuntime`.

Accept a resolved library inside the provider directory or in the same app's
`Contents/Frameworks/`. Apply the [dylib trust policy](#dylib-trust) before loading.

## Dylib trust

Choose a policy based on the privileges available to the process that will
load the library. If a launcher only starts a game, consider the privileges
the game will have. If the launcher also loads the library itself, evaluate
the launcher separately.

For games and other hosts with ordinary game privileges, we recommend
loading the selected provider without an extra confirmation prompt or
publisher check. Keep the path checks above and respect macOS library
validation in all cases.

For hosts with additional access such as Full Disk Access or App Management,
we recommend one of these policies before loading a provider.

- **User confirmation.** Show the resolved library path and ask at most once
  per resolved path. Remember the decision, including a refusal. Let the user
  change it in settings. A different resolved path requires a new decision.
  Approval covers the path and cannot detect a replacement at the same path.
- **Trusted publisher.** On each launch, verify that the resolved dylib has
  a valid signature satisfying a signing requirement for a provider the host
  trusts. See [Apple's code signing requirements](https://developer.apple.com/library/archive/technotes/tn2206/_index.html).
  A manifest ID alone cannot authenticate a publisher. Current FSR4Mac builds
  use ad hoc signing and have no publisher identity for this check.

If the user declines or a required check fails, skip the provider and keep
system MetalFX.

### Launchers using `DYLD_INSERT_LIBRARIES`

For every launch, including launches with a remembered decision, follow
these steps in order.

1. Resolve the registry entry and all symlinks in `lib/libMFXSwitch.dylib`.
   Validate the final absolute path. Reject paths containing `:` because it
   separates library entries.
2. Apply the chosen policy to that exact path. Verify the signature only
   under the trusted publisher policy.
3. Put the same resolved absolute path in the child's `DYLD_INSERT_LIBRARIES`.
   Preserve unrelated entries. Never pass the registry link or the provider's
   symlink, and avoid resolving the selection again after checking it.

## Registration and user choice

FSR4Mac registers in the user registry on each normal launch, even after an
earlier unregister. If neither scope has a default, it creates one in the user
registry using exclusive link creation. Otherwise it respects the existing
choice. Clearing a user default restores any machine default. FSR4Mac never
writes to the machine registry. Host discovery leaves both registries unchanged.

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
- **Clear Default** keeps the provider registered. Without a machine default,
  select the most recently registered user alternative as described below. If none is available, remove the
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

Exclude the outgoing provider. Consider user registrations with a readable v1
manifest matching their ID and a valid `lib/libMFXSwitch.dylib`. Skip dangling links and invalid entries.
Rank by creation time of the entry under `providers/` (macOS `lstat` and
`st_birthtimespec`). For a symlink this measures registration time, even if the
target app is older. Break ties by ascending provider ID. Never load candidate
libraries during selection. Each host applies its loading policy and checks compatibility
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
  "overrides": [
    "temporal-upscaling",
    "frame-generation"
  ],
  "api": "mfxswitch-v1",
  "upscalerModels": [
    {
      "id": "mfx.amd.fsr.4.1.2",
      "name": "FSR 4 Lite"
    },
    {
      "id": "mfx.amd.fsr.4.1.1",
      "name": "FSR 4 Full"
    },
    {
      "id": "int8-lite-lossy",
      "name": "FSR 4 Lite RG",
      "derivedFrom": "mfx.amd.fsr.4.1.2"
    },
    {
      "id": "lossy2",
      "name": "FSR 4 Full RG",
      "derivedFrom": "mfx.amd.fsr.4.1.1"
    }
  ],
  "ios": {
    "minimumOSVersion": "26.0",
    "overrides": [
      "temporal-upscaling"
    ],
    "api": "mfxswitch-v1",
    "upscalerModels": [
      {
        "id": "mfx.amd.fsr.4.1.2",
        "name": "FSR 4 Lite"
      },
      {
        "id": "mfx.amd.fsr.4.1.1",
        "name": "FSR 4 Full"
      },
      {
        "id": "int8-lite-lossy",
        "name": "FSR 4 Lite RG",
        "derivedFrom": "mfx.amd.fsr.4.1.2"
      },
      {
        "id": "lossy2",
        "name": "FSR 4 Full RG",
        "derivedFrom": "mfx.amd.fsr.4.1.1"
      }
    ]
  }
}
```

| Field | Meaning |
| --- | --- |
| `schemaVersion` | Required integer. Version 1 hosts skip unsupported schema versions. |
| `id` | Required stable reverse-DNS identifier matching the registry entry name. The manager also reads this ID before registration. |
| `name` | Required display name for selection menus. |
| `version` | Optional provider version string for diagnostics. |
| `kind` | Optional provider type. Use `model` for one mode or model and `manager` for a provider with its own UI for choosing among multiple modes, models or upscalers. |
| `overrides` | Required array of features the provider may replace. Hosts ignore unknown values. |
| `api` | Optional macOS C extension identifier. Omit it for a provider without an extended API. |
| `upscalerModels` | Optional macOS catalog of opaque model IDs and display names. |
| `ios` | Optional static SDK metadata, independent of macOS. |
| `ios.minimumOSVersion` | Minimum supported iOS version. |
| `ios.overrides` | Features of the static library. |
| `ios.api` | Optional iOS C extension identifier. Omission indicates no extended API on iOS. |
| `ios.upscalerModels` | Optional iOS upscaler model catalog. Never infer it from the Mac catalog. |

`mfxswitch-v1` names the first version of the C extensions. The manifest
describes what the provider advertises. Check the actual runtime table and
its operations before using an extension. An upscaler model catalog can populate a
preview, but the running provider determines which models are available.

A manager remains one loadable provider. For example, FSR4Mac lets users
select Full or Lite in its app. A host can label managers in a picker without
implementing their settings UI. Treat missing or unknown `kind` as unspecified.
The field confers no authority to change other registrations.

| Override | MetalFX feature |
| --- | --- |
| `temporal-upscaling` | Temporal upscaling |
| `spatial-upscaling` | Spatial upscaling |
| `frame-generation` | Frame interpolation |

## Well-known upscaler model IDs

Each entry in `upscalerModels` or `ios.upscalerModels` has a stable `id`
and a UTF-8 display `name`. The corresponding C API returns these as
`MFXSwitchUpscalerModel.identifier` and `.name` from `upscalerModelAt(index)`.
Pass the identifier unchanged to `selectUpscalerModel`. Names may vary by
provider or language. IDs are case-sensitive and unique within each catalog.

MFXSwitch reserves `mfx.` for models that hosts can recognize across
providers. This specification assigns IDs for widely recognized upscalers
from GPU and console makers. Open-source models with comparable adoption
are also eligible. The ID describes the original model, independent of who
ported it or which hardware runs it.

| Assigned ID | Model | FSR4Mac display name |
| --- | --- | --- |
| `mfx.amd.fsr.4.1.1` | AMD FSR 4.1.1 | FSR 4 Full |
| `mfx.amd.fsr.4.1.2` | AMD FSR 4.1.2 | FSR 4 Lite |

### Assigning IDs

- Propose new entries in this table using `mfx.<origin>.<family>.<revision>`.
  Use lowercase ASCII letters, digits and hyphens within components. A
  revision can contain several dot-separated components. Document the
  original model and the revision or variant that distinguishes it.
- Use an assigned ID only for a port of that model. Preserve the ID across
  backend optimizations. A materially different variant needs a distinct ID.
  Never reassign a published ID or use a moving alias such as `latest`.
- All other IDs are provider-specific. Choose a stable ID outside `mfx.`
  for custom variants. FSR4Mac uses `int8-lite-lossy` and `lossy2` for
  Reduced Grid. The macOS selection command `system` is reserved and cannot
  appear as a model ID.

### Derived models

A modified model keeps its own `id` and can identify its well-known base
with the optional `derivedFrom` string. Use the same value for
`MFXSwitchUpscalerModel.derivedFrom` in the C API. Omit the JSON field and
return `NULL` in C when there is no applicable well-known base.

For example, FSR4Mac's reduced-grid Full variant advertises this entry.

```json
{
  "id": "lossy2",
  "name": "FSR 4 Full RG",
  "derivedFrom": "mfx.amd.fsr.4.1.1"
}
```

When present, `derivedFrom` **must be an exact ID from the well-known
upscaler model table above**. Provider-specific IDs, unassigned `mfx.` IDs,
self-references and explicit JSON `null` are invalid. The base need not be
available from the same provider. Hosts may display the
relationship or group variants under a base model. Always select and save
the variant by its own ID. Never use `derivedFrom` as a fallback, an alias
or a promise of equivalent behavior. Ignore unfamiliar base IDs while
keeping the variant selectable.

### Matching models in a host

Compare complete IDs. A host can recognize a listed ID across providers,
but should keep the user's chosen provider and model together. Treat unknown
IDs as opaque, display the supplied name and allow selection. A future
catalog entry should work without a host update. Only infer a cross-provider
match for an ID the host recognizes as well-known. An ID makes no claim
about publisher identity, performance or bit-for-bit output.

## Reactive mask usage

Both platforms offer an optional `ignoresReactiveMask()` query for the
currently selected upscaler. A return value of `1` guarantees that this
model will not read the reactive mask. A return value of `0` or an absent
callback means the host should continue supplying the mask as usual.

```c
int ignoresMask = MFXSWITCH_HAS(api, ignoresReactiveMask) &&
                  api->ignoresReactiveMask() == 1;
```

The answer is a snapshot. Query again when the selection changes, or before
each frame when following a live provider preference. The query does not
select a model, encode a frame or report whether an individual frame succeeded.

FSR4Mac returns `1` for all four FSR upscalers. It returns `0` before iOS
configuration and for system or experimental MetalFX modes on macOS. A
fallback renderer can still need the mask. Preserve it when falling back to
MetalFX or when another pass uses it. A host that generates a mask solely
for a fixed upscaler can avoid that work when the query returns `1` and
its fallback path can operate without it.

## Optional iOS static libraries

The C extensions are recommended primarily for iOS, where a host can submit
frames directly to a statically linked provider. An IPA builder resolves the
provider once per build. Use the same installation for all three fixed paths.

| Path | Use |
| --- | --- |
| `iOS/lib/libMFXSwitch.a` | Link one provider into the app. |
| `iOS/include/mfxswitch.h` | Add `iOS/include` to the header search paths. |
| `iOS/Resources/` | Copy this directory intact into the app bundle. |

Resolve links within the trusted installation. Use the
[iOS header](../src/live/ios/mfxswitch.h) for the static library. Its table
includes frame submission and history management. The macOS header has
the same filename and exposes upscaler discovery, selection and mask usage.
Treat the contents of `Resources/`
as opaque. Providers choose their own files and subdirectories. Pass the
absolute path of the bundled copy to `selectUpscalerModel`.

### Static provider API

A static client must link an archive that supplies the entry point. A missing
symbol on iOS is a link error. At runtime call `mfxswitch_get_api(MFXSWITCH_ABI_V1)`,
check the returned version and use `MFXSWITCH_HAS` for every required operation.
If any operation is unavailable, keep system MetalFX. [Query upscaler models](NATIVE_RUNTIME.md#querying-upscaler-models)
on device and store a selection by provider ID and model ID. A later Mac
registration change has no effect on an existing IPA.

### Submitting frames on iOS

MFXSwitch defines its own C interface for temporal upscaling. The public
[`mfxswitch.h`](../src/live/ios/mfxswitch.h) defines the binary layout of
`MFXSwitchFrameV1` and the `MFXSwitchAPI.encode` callback. Hosts translate
their MetalFX inputs into this structure. Providers implement the callback
with their own encoder.

1. Zero-initialize the frame, set `structSize` and `abiVersion`, and supply
   the Metal device, command buffer and a stable owner identity per scaler.
2. Supply color, depth, motion and output textures with allocation sizes and
   offsets. Set logical dimensions, jitter, motion scales, pre-exposure,
   descriptor flags and reset state. Exposure and the render-resolution
   reactive mask are optional. Use a null texture for an absent mask.
3. Call `api->encode(&frame)`. A return value of 1 means the provider encoded
   the frame. On 0, invalidate the owner's history with `api->invalidateOwner`
   and encode system MetalFX with the original inputs, including the mask.
4. The host retains resources through execution and commits the command
   buffer once. Reset history after switching paths. Call `api->releaseOwner`
   when retiring the scaler.

FSR4Mac adapts the frame to its existing `Fsr4LiveFrameV2` encoder and ignores
the mask. Other providers can consume it. See the [host example](NATIVE_RUNTIME.md#selecting-an-upscaler-model).

## macOS loading and fallback

Load `lib/libMFXSwitch.dylib` once in the rendering process before creating
the first MetalFX object. The library must match the host process architecture.
Keep it loaded for the process lifetime. Version 1 defines a single active
provider per process.

Providers initialize on load, locate their own resources and manage their own
settings. Hosts continue using Apple's MetalFX API. Providers must pass all
undeclared features through to system MetalFX and use the system implementation
when disabled or unable to handle a particular request. For example, a temporal
override must preserve spatial upscaling and fall back to MetalFX Temporal for
unsupported input configurations.


### Optional macOS upscaler model selection

**The C extensions are optional for both macOS providers and consumers.**
A provider can implement interception alone and omit `api`, `include/` and
the exported function. A game can use MetalFX normally without implementing
a picker, compiling against a provider header or querying any C functions.

A game that offers upscaler model selection must always offer **Follow provider**
so users can return to the provider's selected model and receive live changes.
Use this as the default. Keep it distinct from system MetalFX.

For a picker, compile against the [macOS header](../src/live/mfxswitch.h) and probe the loaded library
at runtime. Avoid deciding availability at compile time or during registry
resolution. Cache the result for the lifetime of the library.

```c
#include <dlfcn.h>
#include "mfxswitch.h"

const MFXSwitchAPI *upscalerAPI(void *handle) {
    if (!handle) return NULL;
    MFXSwitchGetAPI getAPI = (MFXSwitchGetAPI)dlsym(handle, "mfxswitch_get_api");
    const MFXSwitchAPI *api = getAPI ? getAPI(MFXSWITCH_ABI_V1) : NULL;
    if (!api || api->abiVersion != MFXSWITCH_ABI_V1 ||
        !MFXSWITCH_HAS(api, upscalerModelCount) || !MFXSWITCH_HAS(api, upscalerModelAt) ||
        !MFXSWITCH_HAS(api, selectUpscalerModel)) return NULL;
    return api;
}
```

Use `RTLD_FIRST` with `RTLD_LOCAL | RTLD_NOW` to limit symbol lookup to
the loaded image. A missing entry point or unsupported version leaves normal
interception active. Keep the library loaded while using the table.

| macOS selection | Call |
| --- | --- |
| Follow provider, including live changes | `api->selectUpscalerModel(NULL, NULL)` or omit the call on startup |
| Use system MetalFX upscaling | `api->selectUpscalerModel(NULL, "system")` |
| Pin a model for this process | `api->selectUpscalerModel(NULL, model->identifier)` |

The identifier `system` is reserved. Successful changes apply at the next
encode and leave the manager's preferences untouched. Unknown identifiers
return zero and leave the current selection unchanged. On macOS, games submit
frames through MetalFX. The macOS MFXSwitch interface has no frame types,
encode callback or owner lifecycle callbacks.

# MFXSwitch v1

MFXSwitch lets users choose a system-wide provider for MetalFX upscaling and frame generation.
Games, launchers and recomps can support any provider through one standard.

Games and launchers can enable ported models even when their creators lack permission to
redistribute the required weights through package managers like Homebrew or Swift Package
Manager.

## Discovery on macOS

A **provider** supplies a library that replaces one or more MetalFX features. A **host** is a
game, recompiled game or launcher that uses the library. At launch, hosts look for a default
provider in these registries, in order.

| Scope | Registry |
| --- | --- |
| Current user | `~/Library/Application Support/MFXSwitch/` |
| Machine | `/Library/Application Support/MFXSwitch/` |

The `default` symlink points to a registered provider. The current user’s default takes
precedence over the machine default.

A host can load `default/lib/libMFXSwitch.dylib` directly without reading a manifest.

The rendering process loads one provider before creating its first MetalFX object. The game
submits frames through MetalFX as usual.

The `providers/` directory lists registered providers. A host can scan their manifests to
offer a picker, find a particular feature or model, or suggest a provider when no default
exists. When looking up `providers/<id>`, the user registration takes precedence over a
machine registration with the same ID.

```text
MFXSwitch/
├── default -> providers/com.example.upscaler
└── providers/
    └── com.example.upscaler -> /Applications/Example.app/Contents/Resources/MFXSwitch
```

### Provider directory

```text
providers/com.example.upscaler/
├── manifest.json
├── lib/libMFXSwitch.dylib
└── include/mfxswitch.h       (optional)
```

## Dylib trust

The provider’s library runs with the permissions of the process that loads it. When a launcher
starts a game with the library, the library runs with the game’s permissions.

Standard and recompiled games without additional system privileges should load the selected
provider without an extra prompt or publisher check.

For a process with sensitive privileges such as Input Monitoring, Full Disk Access or App
Management, consider either of these checks before loading the library.

- **Ask the user.** Show the resolved library path. Ask at most once per path and remember the
  decision until the user changes it.
- **Verify the publisher.** On each launch, verify the library’s signature against a
  [signing requirement](https://developer.apple.com/library/archive/technotes/tn2206/_index.html)
  for a trusted publisher.

If the user declines or a required check fails, use system MetalFX.

### Launchers using `DYLD_INSERT_LIBRARIES`

On every launch, the launcher must pass the resolved library path to the game.

1. Resolve all symlinks in the library path to obtain the absolute path of
   `libMFXSwitch.dylib`. Reject paths containing `:` because it separates library entries.
2. If the launcher uses publisher verification, check the signature of that file.
3. Add the resolved path to the game’s `DYLD_INSERT_LIBRARIES`, preserving unrelated entries.

## Registering a provider

Providers should register system-wide in `/Library/Application Support/MFXSwitch/` unless the
user chooses per-user registration or a constraint such as a user-only installation requires
it.

To register, create a symlink at `providers/<id>` pointing to the directory that contains
`manifest.json`. Use a stable reverse-domain ID such as `com.example.upscaler` or a
repository-based ID such as `io.github.owner.project`.

Builds should derive the provider ID from the source repository so forks receive distinct IDs
automatically. Development builds should append `.local`. To preserve an ID after a rename or
transfer, set the override in the build environment. Keep it out of source control so forks do
not inherit it.

When the provider moves or updates, replace the symlink for that ID. Keep the ID stable across
updates and repository transfers so existing selections continue to work.

### Registering a default

- If neither registry has a default, the provider should make itself the default when
  registering. Create `default` as a relative symlink to `providers/<id>` only if the entry is
  still absent.
- If a default already exists, replacing it requires user consent. A broken `default` symlink
  still counts. If the entry changes during confirmation, leave it alone.

A provider may offer controls for managing other registrations. Changes to those registrations
require an explicit request from the user.

## Unregistering a provider

If the provider is the default, select a replacement before removing its registration.
Otherwise leave the default unchanged. Remove only the registration symlink and keep the
installed files intact.

To replace the default, consider the remaining registrations in the same registry. Skip broken
links and entries without a readable v1 manifest, a matching provider ID or a valid
`lib/libMFXSwitch.dylib`.

Prefer providers whose libraries have a valid publisher signature. Among those, choose the
oldest registration. If none has a publisher signature, choose the oldest eligible
registration. Use the creation time of the registration symlink and break ties by ascending
provider ID.

If no replacement is available, remove the outgoing `default` symlink. Removing the user
default restores the machine default, if present.

## Provider manifest

Each provider supplies a UTF-8 `manifest.json`. This example registers a provider that can
replace temporal upscaling and frame generation.

```json
{
  "schemaVersion": 1,
  "id": "com.example.upscaler",
  "name": "Example Upscaler",
  "overrides": [
    "temporal-upscaling",
    "frame-generation"
  ]
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `schemaVersion` | Yes | Integer `1`. Skip providers with an unsupported schema. |
| `id` | Yes | Stable string matching `<id>` in `providers/<id>`. |
| `name` | Yes | Display name for the provider picker. |
| `overrides` | Yes | Array of features the provider can replace. Ignore unknown values. |
| `version` | No | Provider version string for diagnostics. |
| `kind` | No | `model` for a single model or mode, `manager` for a provider with its own selection UI. Treat missing or unknown values as unspecified. |
| `api` | No | `mfxswitch-v1` for the v1 C extensions. Omit when no extended API is available. |
| `upscalerModels` | No | Array of upscaler models the provider offers on macOS. |

### MetalFX features

List every feature the provider can replace, even when the user has turned a feature off. A
host can use `overrides` to find providers that support a particular feature.

| Override | MetalFX feature |
| --- | --- |
| `temporal-upscaling` | Temporal upscaling |
| `spatial-upscaling` | Spatial upscaling |
| `frame-generation` | Frame interpolation |

## Upscaler models

Each entry in `upscalerModels` has a stable, case-sensitive `id` and a UTF-8 display `name`.
IDs must be unique within the catalog. Save the provider ID and model ID together. Display
names can change or be translated.

### Well-known IDs

The `mfx.` prefix is reserved for models that hosts can recognize across providers. A port of
the same model keeps its assigned ID across hardware and backend optimizations.

| Well-known ID | Original model |
| --- | --- |
| `mfx.amd.fsr.4.1.1` | AMD FSR 4.1.1 |
| `mfx.amd.fsr.4.1.2` | AMD FSR 4.1.2 |

### Choosing a model ID

- Use an assigned ID only for the model it identifies. Never reassign a published ID or use a
  moving alias such as `latest`.
- For a custom model or a modified version of a known model, choose a stable ID outside
  `mfx.`. The identifier `system` is reserved for selecting system MetalFX.
- New well-known IDs may be proposed for widely adopted GPU, console or open-source models.
  Use `mfx.<origin>.<family>.<revision>` with lowercase ASCII letters, digits and hyphens in
  each component. A revision may span multiple components. Specify the original model and
  revision.

### Derived models

A variant can use `derivedFrom` to identify the well-known model it modifies. For example, a
host should select the following variant by passing `reduced-grid`, even if it recognizes the
base model.

```json
{
  "id": "reduced-grid",
  "name": "Reduced Grid",
  "derivedFrom": "mfx.amd.fsr.4.1.1"
}
```

`derivedFrom` must exactly match an assigned well-known ID. The provider need not offer the
base model. Omit the field if no well-known base applies. Provider-specific IDs, unassigned
IDs, self-references and JSON `null` are invalid.

### Matching models in a host

Only match models across providers by a complete, recognized well-known ID. Keep unfamiliar
models selectable by their supplied name and ID. If the host does not recognize `derivedFrom`,
ignore that field.

Hosts may group variants by base model. Never substitute the base when a variant is
unavailable. A shared ID does not guarantee identical output or performance.

## MFXSwitch C extensions

The C API lets hosts query and select upscaler models and check reactive mask usage.
`mfxswitch_get_api` returns a versioned table of callbacks.

### ABI compatibility

Within an ABI version, existing functions retain their signatures and documented behavior. New
functions may be appended to the table without changing the version. Existing fields must keep
their types and offsets. Breaking changes require a new ABI version.

Hosts request a supported ABI version and verify that the returned table is non-null and its
`abiVersion` matches the request. Because functions can be added without a version change,
hosts must check each function at runtime. `MFXSWITCH_HAS` verifies that the field fits within
`structSize` and the function pointer is non-null.

### Querying the model catalog

Use the manifest for a preview and the running provider for selection. `upscalerModelCount()`
returns the number of models. `upscalerModelAt(index)` returns the entry at a zero-based index
or `NULL` past the end.

`MFXSwitchUpscalerModel` exposes `identifier`, `name` and `derivedFrom`. Pass `identifier`
unchanged to `selectUpscalerModel`. The C field `derivedFrom` matches the catalog value or is
`NULL` when omitted.

### Reactive masks

The optional `ignoresReactiveMask()` callback returns `1` when the selected upscaler
guarantees it will ignore the mask. In that case, the host can skip generating it. A return
value of `0` or a missing callback leaves normal mask handling unchanged.

```c
int ignoresMask = MFXSWITCH_HAS(api, ignoresReactiveMask) &&
                  api->ignoresReactiveMask() == 1;
```

The user can change the provider’s default model while a game is running. Hosts that follow
this setting should recheck mask usage periodically. Hosts that select a model directly can
recheck when the selection changes.

### Optional macOS upscaler model selection

**On macOS, the C extensions are optional for both providers and hosts.** A provider that only
intercepts MetalFX can omit `api`, `include/` and `mfxswitch_get_api`. A game that follows the
provider’s settings is not required to use the C API.

A game with a model picker must offer **Follow provider** as the default. This follows the
user’s selection, including live changes. **Use system MetalFX** bypasses the provider’s
upscaler.

To build a picker, use the [macOS header](../src/live/mfxswitch.h). Check for
`mfxswitch_get_api` in the loaded library at runtime. The manifest alone cannot tell you which
callbacks are available.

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

For direct loading, use `RTLD_FIRST | RTLD_LOCAL | RTLD_NOW` to restrict lookup to the
selected library. If the helper returns `NULL`, omit the picker and continue using MetalFX
with the provider’s settings.

| macOS selection | Call |
| --- | --- |
| Follow provider, including live changes | `api->selectUpscalerModel(NULL, NULL)` or omit the call on startup |
| Use system MetalFX upscaling | `api->selectUpscalerModel(NULL, "system")` |
| Pin a model for this process | `api->selectUpscalerModel(NULL, model->identifier)` |

A successful selection takes effect on the next encode and applies only to this process. An
unknown ID returns `0` and leaves the current selection unchanged.

## Optional iOS static libraries

An IPA builder links one provider into the app. Later changes to the Mac registry do not
affect an installed app.

### iOS manifest fields

A provider that ships a static library describes it in an optional `ios` object in
`manifest.json`. Read the iOS capabilities and models independently of the macOS fields.

| Field | Meaning |
| --- | --- |
| `ios.minimumOSVersion` | Minimum supported iOS version, for example `"26.0"`. |
| `ios.overrides` | Features the static library can replace. |
| `ios.api` | Required for direct frame submission. Use `mfxswitch-v1` for v1. |
| `ios.upscalerModels` | Optional catalog of upscaler models available on iOS. |

### Building the app

Resolve the provider once per build. If the default lacks iOS support, the builder may select
another registered provider that supports iOS. Use all three paths from the same installation.

| Path | Use |
| --- | --- |
| `iOS/lib/libMFXSwitch.a` | Link one provider into the app. |
| `iOS/include/mfxswitch.h` | Add `iOS/include` to the header search paths. |
| `iOS/Resources/` | Copy this directory intact into the app bundle. |

Compile against the [iOS header](../src/live/ios/mfxswitch.h). Preserve the provider’s
directory structure inside `Resources/`.

### API compatibility

Direct frame submission on iOS requires the MFXSwitch C API. Providers implementing newer API
versions must continue to expose a v1 frame submission interface through
`mfxswitch_get_api(MFXSWITCH_ABI_V1)`.

At startup, request the v1 table. Check that it is non-null, that `abiVersion` matches the
request and that `MFXSWITCH_HAS` confirms `encode`, `invalidateOwner` and `releaseOwner`. If
any check fails, use system MetalFX.

### Submitting frames on iOS

The host fills in `MFXSwitchFrameV1` for each temporal upscaling request and retains ownership
of the command buffer.

1. Zero-initialize the frame. Set `structSize` to `sizeof(MFXSwitchFrameV1)` and `abiVersion`
   to `MFXSWITCH_ABI_V1`. Supply the device, command buffer and a stable `owner` for each
   scaler.
2. Supply color, depth, motion and output textures with their allocation sizes and offsets.
   Set active dimensions, jitter, motion scales, pre-exposure, depth direction, descriptor
   flags and reset state. Exposure and the render-resolution reactive mask are optional. Set
   `reactiveMask.texture` to `NULL` when absent.
3. Call `api->encode(&frame)`. A return value of `1` means the provider encoded the frame. On
   `0`, call `api->invalidateOwner(device, owner)` and use system MetalFX with the original
   inputs, including any reactive mask.
4. Commit the command buffer once and retain the resources until execution completes.
   Invalidate history after gaps and reset it when switching rendering paths. Call
   `api->releaseOwner(device, owner)` when retiring the scaler.

### Model selection on iOS

Check `upscalerModelCount`, `upscalerModelAt` and `selectUpscalerModel` with `MFXSWITCH_HAS`.
If all three are available, the host can query models on the device. Before renderer startup,
pass the absolute path to the bundled resources and the chosen model ID to
`selectUpscalerModel`. A return value of `1` confirms selection.

If any of these callbacks is unavailable, skip the model picker. The provider must accept v1
frames using its default model without requiring a selection call.

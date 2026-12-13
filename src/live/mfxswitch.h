// MFXSwitch temporal upscaling ABI for macOS Metal providers.
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MFXSWITCH_ABI_V1 1u

typedef struct MFXSwitchUpscalerModel {
    // Stable selection ID. The mfx. prefix is reserved for well-known upscaler models.
    const char *identifier;
    const char *name;  // UTF-8 display name
    const char *derivedFrom;  // Optional well-known base ID, NULL if absent. Never a selection alias.
} MFXSwitchUpscalerModel;

// Immutable process-lifetime table. Check structSize before reading an appended
// field, and check each function for NULL. The first two fields are mandatory.
// Model strings live for the process lifetime. upscalerModelAt returns NULL past the end.
typedef struct MFXSwitchAPI {
    uint32_t structSize, abiVersion;
    uint32_t (*upscalerModelCount)(void);
    const MFXSwitchUpscalerModel *(*upscalerModelAt)(uint32_t index);
    // macOS: NULL root, NULL ID follows manager, "system" bypasses upscaling.
    // Returns 1 on acceptance. An unknown ID leaves the selection alone.
    int (*selectUpscalerModel)(const char *assetRoot, const char *identifier);
    // Optional. 1 guarantees the selected upscaler will not read the mask. Otherwise return 0.
    // Recheck after selection changes. Preserve masks needed for MetalFX fallback.
    int (*ignoresReactiveMask)(void);
} MFXSwitchAPI;

#define MFXSWITCH_HAS(api, field) ((api) && (api)->structSize >= \
    offsetof(MFXSwitchAPI, field) + sizeof((api)->field) && (api)->field)

typedef const MFXSwitchAPI *(*MFXSwitchGetAPI)(uint32_t version);
// Optional dlsym on macOS. NULL means unsupported version.
const MFXSwitchAPI *mfxswitch_get_api(uint32_t version);

#ifdef __cplusplus
}
#endif

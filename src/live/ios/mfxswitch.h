// MFXSwitch temporal upscaling ABI for iOS Metal providers.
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

typedef struct MFXSwitchSurface {
    void *texture;                 // borrowed id<MTLTexture>
    uint32_t width, height;        // texture allocation in pixels
    uint32_t offsetX, offsetY;     // active region origin in pixels
} MFXSwitchSurface;

typedef struct MFXSwitchFrameV1 {
    uint32_t structSize, abiVersion;  // sizeof(MFXSwitchFrameV1), MFXSWITCH_ABI_V1
    void *device, *commandBuffer, *owner;  // stable owner identity per scaler
    MFXSwitchSurface color, depth, motion, output;
    void *exposure;                // optional 1x1 Metal texture
    // Optional render-resolution mask, with its own allocation and origin.
    // 0 = normal history, 1 = favor current color. NULL texture means absent.
    MFXSwitchSurface reactiveMask;
    uint32_t inputWidth, inputHeight, outputWidth, outputHeight; // active sizes
    uint32_t maxInputWidth, maxInputHeight; // both zero if unknown
    float jitterX, jitterY;         // input pixels
    float mvScaleX, mvScaleY;       // raw motion to previous minus current in pixels
    float preExposure;
    int32_t reset, depthReversed;
    // MetalFX descriptor flags, -1 if unknown.
    int32_t jitteredMV, outputResMV, autoExposure, inputContentProperties;
} MFXSwitchFrameV1;

// Immutable process-lifetime table. Check structSize before reading an appended
// field, and check each function for NULL. The first two fields are mandatory.
// Model strings live for the process lifetime. upscalerModelAt returns NULL past the end.
typedef struct MFXSwitchAPI {
    uint32_t structSize, abiVersion;
    uint32_t (*upscalerModelCount)(void);
    const MFXSwitchUpscalerModel *(*upscalerModelAt)(uint32_t index);
    // iOS: absolute resources root and catalog ID, once before renderer startup.
    // Returns 1 on acceptance. An unknown ID leaves the selection alone.
    int (*selectUpscalerModel)(const char *assetRoot, const char *identifier);
    // Optional direct rendering. 1 = encoded, 0 = host uses original MetalFX inputs.
    // Host retains resources and commits. Invalidate after gaps, release at teardown.
    int (*encode)(const MFXSwitchFrameV1 *frame);
    void (*invalidateOwner)(void *device, void *owner);
    void (*releaseOwner)(void *device, void *owner);
    // Optional. 1 guarantees the selected upscaler will not read the mask. Otherwise return 0.
    // Recheck after selection changes. Preserve masks needed for MetalFX fallback.
    int (*ignoresReactiveMask)(void);
} MFXSwitchAPI;

#define MFXSWITCH_HAS(api, field) ((api) && (api)->structSize >= \
    offsetof(MFXSwitchAPI, field) + sizeof((api)->field) && (api)->field)

typedef const MFXSwitchAPI *(*MFXSwitchGetAPI)(uint32_t version);
// Link directly on iOS. NULL means unsupported version.
const MFXSwitchAPI *mfxswitch_get_api(uint32_t version);

#ifdef __cplusplus
}
#endif

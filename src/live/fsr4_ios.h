#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Fsr4IosModel {
    const char *identifier;
    const char *name;
} Fsr4IosModel;

// Safe before initialization. No GPU or asset access. Results and UTF-8 strings
// are immutable and valid for the process lifetime. Out-of-range returns NULL.
uint32_t fsr4_ios_model_count(void);
const Fsr4IosModel *fsr4_ios_model_at(uint32_t index);

// Call once before starting the renderer. Pass a queried model's identifier.
// assetRoot is the absolute directory containing Graphs/, Models/ and Shaders/.
// Returns 1 when configured, 0 on error. Keep MetalFX on failure and whenever
// fsr4_encode_live_frame_v2 declines a frame. The host owns the system option.
int fsr4_ios_select_model(const char *assetRoot, const char *model);

#ifdef __cplusplus
}
#endif

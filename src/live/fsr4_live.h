#pragma once
#include <stdint.h>
#include "../common/fsr4_input.h"

// One FSR frame encoded into the caller's command buffer. The encoder
// does not commit. Textures are retained by the caller for the life of the
// buffer. Returns 1 if FSR4 consumed the encode, 0 to keep the original scaler.
#ifdef __cplusplus
extern "C" {
#endif

typedef struct Fsr4LiveFrame {
    void *device;
    void *commandBuffer;
    // Identity of the MetalFX scaler object. History, recurrent state and
    // per-frame bookkeeping live per owner: D3DMetal encodes more than one
    // scaler per game frame and they must not share a history buffer.
    void *owner;
    void *color, *depth, *motion, *output, *exposure;
    uint32_t rw, rh, uw, uh;
    float jitterX, jitterY;
    float mvScaleX, mvScaleY;
    float preExposure;
    int reset;
    int depthReversed;
    // Descriptor flags as D3DMetal configured the scaler (-1 = unknown).
    int jitteredMV;      // motion vectors include the jitter pattern
    int outputResMV;     // motion texture is at output resolution
    int autoExposure;    // scaler computes exposure itself (no exposure texture)
    uint32_t mvOffX, mvOffY;   // motionContentOffset (subrect origin), 0 normally
} Fsr4LiveFrame;

int fsr4_encode_live_frame(const Fsr4LiveFrame *frame);

// V1 above remains byte-for-byte unchanged. V2 makes subrects/allocation
// extents explicit without reading beyond an old caller's Fsr4LiveFrame.
#define FSR4_LIVE_FRAME_ABI_V2 2u
typedef struct Fsr4LiveFrameV2 {
    uint32_t structSize;
    uint32_t abiVersion;
    Fsr4LiveFrame frame;
    Fsr4InputGeometry geometry;
    int inputContentProperties;  // descriptor's dynamic-resolution flag; -1 unavailable
    uint32_t reserved;
} Fsr4LiveFrameV2;

int fsr4_encode_live_frame_v2(const Fsr4LiveFrameV2 *frame);
// Optional scaler fence, without changing either existing frame ABI. Used by
// Netal's texture adapter; legacy FSR entry points continue to work unchanged.
int fsr4_encode_live_frame_with_fence_v2(const Fsr4LiveFrameV2 *frame, void *fence);

// A frame that uses the original MetalFX scaler creates a temporal gap. The
// next FSR frame must reset. The lifecycle callback drops a destroyed scaler's
// state without retaining the scaler itself.
void fsr4_invalidate_live_owner(void *device, void *owner);
void fsr4_release_live_owner(void *device, void *owner);

static inline int fsr4_live_frame_v2_valid(const Fsr4LiveFrameV2 *frame) {
    return frame && frame->abiVersion == FSR4_LIVE_FRAME_ABI_V2
        && frame->structSize >= sizeof(Fsr4LiveFrameV2);
}

// Legacy entry points obtain allocation dimensions from the actual Metal
// textures, set unknown maximum input dimensions to zero, then use this same
// conversion as V2. The live encoder must verify V2 geometry against its
// actual textures before encoding copies or dispatches.
static inline Fsr4InputDesc fsr4_live_input_desc(const Fsr4LiveFrame *frame,
                                              const Fsr4InputGeometry *geometry,
                                              int inputContentProperties) {
    Fsr4InputDesc input;
    memset(&input, 0, sizeof(input));
    if (!frame || !geometry) return input;
    input.geometry = *geometry;
    input.rw = frame->rw; input.rh = frame->rh;
    input.uw = frame->uw; input.uh = frame->uh;
    input.jitterX = frame->jitterX; input.jitterY = frame->jitterY;
    input.mvScaleX = frame->mvScaleX; input.mvScaleY = frame->mvScaleY;
    input.preExposure = frame->preExposure;
    input.reset = frame->reset; input.depthReversed = frame->depthReversed;
    input.jitteredMV = frame->jitteredMV; input.outputResMV = frame->outputResMV;
    input.autoExposure = frame->autoExposure;
    input.hasExposureTexture = frame->exposure != 0;
    input.inputContentProperties = inputContentProperties;
    return input;
}

// Legacy entry point (owner = NULL, flags unknown).
int fsr4_encode_live(void *device, void *commandBuffer,
                     void *color, void *depth, void *motion, void *output,
                     void *exposure,
                     uint32_t rw, uint32_t rh, uint32_t uw, uint32_t uh,
                     float jitterX, float jitterY,
                     float mvScaleX, float mvScaleY,
                     float preExposure, int reset, int depthReversed);

// --- status / settings for the panel (src/live/fsr4_panel.mm) and the hook ---

typedef struct Fsr4LiveStatus {
    int active;              // the last real encode ran FSR4
    char reason[96];         // why not, when !active
    char preset[16];
    char model[8];           // i8mpp | f16 | i8-ref | scalar; version is in variant
    char variant[96];        // shader variant key
    uint32_t rw, rh, uw, uh, uwA, uhA;
    float frameMs;           // EMA of the interval between real encodes (game frame time)
    uint64_t encodes, replaced, stubs;
    float sharpness;         // effective RCAS sharpness (0 = off)
} Fsr4LiveStatus;

void fsr4_live_get_status(Fsr4LiveStatus *out);
// Publish a complete snapshot from an independently implemented model bridge.
void fsr4_live_set_status(const Fsr4LiveStatus *status);
// Mark FSR4 inactive with a reason (hook: no textures, FSR4_REPLACE=0).
void fsr4_live_set_inactive(const char *reason);
// Report a frame upscaled by MetalFX. variant is the scaler's class name.
// reason explains why another MetalFX variant runs, or is empty.
void fsr4_live_report_metalfx(const char *variant, const char *reason,
                              uint32_t rw, uint32_t rh, uint32_t uw, uint32_t uh);

// RCAS sharpness setting: FSR scale 0..1 plus an on/off flag. Defaults come
// from FSR4_SHARPNESS / FSR4_RCAS, then dist/crossover/panel.conf (written
// by the panel) overrides them; FSR4_SETTINGS=none ignores the file.
void fsr4_live_get_sharpness(float *sharpness, int *rcas);
void fsr4_live_set_sharpness(float sharpness, int rcas);
// Upscaler profile: 0 = Exact, 1 = Lossy, 2 = Exact-fast
// (exact-fast in FSR4_PROFILE/panel.conf), 3 = the FSR 4.0.2 model ("fsr4"),
// 4 = Lossy2 ("lossy2", lossy with the six trained layers),
// 5 = AMD FSR 4.1.2 INT8 Lite ("int8-lite", default), 6 = Lite with the
// pixelization fix ("int8-lite-pixfix", alias "int8-lite-hair"),
// 7 = Lite Lossy ("int8-lite-lossy", alias "lite-lossy"),
// 8 = experimental half-tile Lite Lossy ("int8-lite-lossy-tiled",
// alias "lite-lossy-tiled"), 9 = experimental DLSS SR via Netal ("netal",
// alias "dlss"). Netal requires separately linked source and a complete local
// netal.sr.runtime.v2 Preset K bundle; no NVIDIA models are bundled.
// Lossy modes require the pinned initializer
// and receipt in build/fsr412_lossy (fetch with make lite-lossy-weights).
// FSR4_PROFILE sets the initial preference; panel.conf overrides it unless
// FSR4_SETTINGS=none. The 4.1.1 bridge includes 0-2 in its session/history
// identity; switching to or from 3 or 5-8 changes the model and resets history.
// Canonical profile names written to panel.conf and status.conf; the encoder
// parses the same names (plus aliases) back.
// 10 and 11 keep the game on Apple's own MetalFX V4 or BBR ("metalfx-v4",
// "metalfx-bbr"). The hook handles them; the FSR encoder never sees such frames.
enum { FSR4_PROFILE_METALFX_V4 = 10, FSR4_PROFILE_METALFX_BBR = 11 };
static inline const char *fsr4_live_profile_name(int profile) {
    return profile == 1 ? "lossy" : profile == 2 ? "exact-fast" : profile == 3 ? "fsr4"
         : profile == 4 ? "lossy2" : profile == 5 ? "int8-lite" : profile == 6 ? "int8-lite-pixfix"
         : profile == 7 ? "int8-lite-lossy" : profile == 8 ? "int8-lite-lossy-tiled"
         : profile == 9 ? "netal" : profile == FSR4_PROFILE_METALFX_V4 ? "metalfx-v4"
         : profile == FSR4_PROFILE_METALFX_BBR ? "metalfx-bbr" : "exact";
}

void fsr4_live_get_profile(int *profile);
// FSR 4.1.2 Lite pixelization fix strength 0..1 (panel slider, default 0.5);
// used only with profile 6.
void fsr4_live_get_pixelization_strength(float *strength);
// Whole-frame Lite Lossy uses new-look by default. Set new_look=0 in
// panel.conf to opt out; an explicit FSR4_NEW_LOOK=0|1 takes precedence.
void fsr4_live_get_new_look(int *enabled);
// Reduced-Grid Beta is opt-in for profiles 4 and 7. FSR4_LOSSY_GRID=0|1
// takes precedence over the panel's lossy_grid preference.
// Zero means Auto for divisor/filter and Off for frame skipping.
void fsr4_live_get_lossy_grid(int *enabled);
void fsr4_live_get_lossy_grid_params(float *grid_div, float *filter_width, int *frame_skip);
void fsr4_live_get_lossy_grid_beta2(int *fast_history, int *skip_rules);
void fsr4_live_set_profile(int profile);
// Model the live bridge encodes: "4.0.2" when FSR4_VERSION=4.0.2 or the
// profile is 3, "netal" for mode 9, "metalfx" for 10 and 11, "4.1.2" for INT8 Lite modes 5-8,
// otherwise "4.1.1". A legacy FSR4_VERSION pin still takes precedence.
const char *fsr4_live_model_version(void);

// FSR4_PANEL=1: launch dist/crossover/FSR4 Panel.app once (src/live/fsr4_panel.mm).
void fsr4_panel_request(void);
// Publish the status for the panel app to dist/crossover/status.conf (2 Hz).
void fsr4_panel_publish(void);

#ifdef __cplusplus
}

#include <cstdio>
#include <cstdlib>

// Shared by the live reader and the standalone panel (which does not link
// the encoder). Prefer the full-grid dll-2026-11-22 Lossy path for image
// quality. Opt into Reduced-Grid Beta via the panel, lossy_grid=1 or FSR4_LOSSY_GRID=1.
namespace fsr4_settings {
inline int environment_flag(const char *name) {
    const char *value = std::getenv(name);
    if (value && !strcmp(value, "0")) return 0;
    if (value && !strcmp(value, "1")) return 1;
    return -1;
}

struct LossyGrid {
    bool enabled = false;
    float gridDiv = 0;
    float filterWidth = 0;
    int frameSkip = 0;
    bool fastHistory = true;
    int skipRules = 0; // 0 = auto, 1 = full, 2 = light

    static float in_range_or_auto(float value, float minimum, float maximum) {
        return value >= minimum && value <= maximum ? value : 0.f;
    }

    static float read_float(const char *text, float minimum, float maximum) {
        char *end = nullptr;
        const float value = std::strtof(text, &end);
        if (end == text || end[strspn(end, " \t\r\n")] != '\0') return 0.f;
        return in_range_or_auto(value, minimum, maximum);
    }

    static int read_digit(const char *text, const char *allowed, int fallback = 0) {
        char digit, trailing;
        if (std::sscanf(text, " %c %c", &digit, &trailing) == 1 && strchr(allowed, digit))
            return digit - '0';
        return fallback;
    }

    static int read_skip_rules(const char *text, int fallback = 0) {
        if (!text) return fallback;
        char token[16], trailing;
        if (std::sscanf(text, " %15s %c", token, &trailing) != 1) return fallback;
        if (!strcmp(token, "0") || !strcmp(token, "auto")) return 0;
        if (!strcmp(token, "1") || !strcmp(token, "full")) return 1;
        if (!strcmp(token, "2") || !strcmp(token, "light")) return 2;
        return fallback;
    }

    void read(const char *key, const char *value) {
        if (!value) return;
        if (!strcmp(key, "lossy_grid")) enabled = read_digit(value, "01", 0) == 1;
        else if (!strcmp(key, "lossy_grid_div")) gridDiv = read_float(value, 2.25f, 5.0f);
        else if (!strcmp(key, "lossy_filter_width")) filterWidth = read_float(value, 1.f, 1.6f);
        else if (!strcmp(key, "lossy_frame_skip")) frameSkip = read_digit(value, "0234", 0);
        else if (!strcmp(key, "lossy_fast_history")) fastHistory = read_digit(value, "01", 1) == 1;
        else if (!strcmp(key, "lossy_skip_rules")) skipRules = read_skip_rules(value, 0);
    }

    static LossyGrid parameters_from_environment() {
        LossyGrid settings;
        settings.read("lossy_grid_div", std::getenv("FSR4_LOSSY_GRID_DIV"));
        settings.read("lossy_filter_width", std::getenv("FSR4_LOSSY_FILTER_WIDTH"));
        settings.read("lossy_frame_skip", std::getenv("FSR4_LOSSY_FRAME_SKIP"));
        settings.read("lossy_fast_history", std::getenv("FSR4_LOSSY_FAST_HISTORY"));
        settings.read("lossy_skip_rules", std::getenv("FSR4_LOSSY_SKIP_RULES"));
        return settings;
    }

    static LossyGrid from_environment() {
        LossyGrid settings = parameters_from_environment();
        settings.enabled = environment_flag("FSR4_LOSSY_GRID") == 1;
        return settings;
    }
};
}
#endif

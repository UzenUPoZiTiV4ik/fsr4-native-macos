// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif
#define FSR4_ANR_FG_ABI 2u
// No changes to the existing SR frame ABI. FG has its own settings/status.
typedef struct Fsr4AnrFrame {
    uint32_t structSize, abiVersion;
    void *device, *commandBuffer, *owner;
    // ui points either to a premultiplied RGBA overlay, or (uiComposited)
    // to current clean color + UI. It does not mean color contains the HUD.
    void *color, *previousColor, *depth, *motion, *output, *ui, *fence;
    uint32_t rw, rh, uw, uh;
    float motionScaleX, motionScaleY, jitterX, jitterY;
    float nearPlane, farPlane, deltaTime, fieldOfView, aspectRatio;
    int reset, depthReversed, uiComposited;
    // 0 = linear HDR, 1 = SDR code values, 2 = PQ10 code values.
    int colorEncoding;
    int colorIsSrgbView, outputIsSrgbView, uiIsSrgbView;
    uint32_t colorOffsetX, colorOffsetY, depthOffsetX, depthOffsetY;
    uint32_t motionOffsetX, motionOffsetY, outputOffsetX, outputOffsetY;
    float prevNearPlane, prevFarPlane;
} Fsr4AnrFrame;

// Host mirror of AnrConvert in the helper metallib (also used by GPU tests).
typedef struct Fsr4AnrConvert {
    uint32_t width, height, rw, rh, encoding, reversed;
    float whiteNits;
    uint32_t uiMode;
    float uiNoiseFloor;
    uint32_t colorSrgb, outputSrgb, uiSrgb;
    uint32_t colorX, colorY, depthX, depthY, motionX, motionY, outputX, outputY;
    uint32_t historyValid, lumaParity;
    float motionScaleX, motionScaleY, qMax;
} Fsr4AnrConvert;
typedef enum Fsr4AnrUIMode {
    FSR4_ANR_UI_NONE=0, FSR4_ANR_UI_OVERLAY=1, FSR4_ANR_UI_PRECOMPOSITED=2
} Fsr4AnrUIMode;
static inline Fsr4AnrUIMode fsr4_anr_ui_mode(const Fsr4AnrFrame *f) {
    return !f || !f->ui ? FSR4_ANR_UI_NONE :
        f->uiComposited ? FSR4_ANR_UI_PRECOMPOSITED : FSR4_ANR_UI_OVERLAY;
}
typedef struct Fsr4AnrStatus {
    int active,selectedAnr;
    char reason[160];
    uint32_t width,height,colorFormat,uiFormat;
    uint64_t encodes,generated,primed,fallbacks;
    uint64_t uiComposited,uiOverlay;
    Fsr4AnrUIMode uiMode;
    uint32_t uiSamples,uiChanged,uiSoft,uiOpaque,uiOpacitySum;
    float motionScaleX,motionScaleY,anrMotionScaleX,anrMotionScaleY;
    uint32_t multiplier;
    uint64_t generatedExtra3x;
    int mppActive;
    char release[24];
    char encodingName[16];
    // ANR 3x as measured on the display, not as requested.
    double pacingErrorMs, displayIntervalMs;
    uint64_t skipped3x;
} Fsr4AnrStatus;
// 1 generated and consumed, 2 history primed (run original without invalidating),
// 0 rejected (run original and invalidate ANR history).
int fsr4_anr_encode_frame(const Fsr4AnrFrame *frame);
void fsr4_anr_invalidate_owner(void *device,void *owner);
void fsr4_anr_release_owner(void *device,void *owner);
void fsr4_anr_get_status(Fsr4AnrStatus *out);
uint64_t fsr4_anr_scene_cuts(void);
void fsr4_anr_set_inactive(const char *reason);
void fsr4_anr_publish_passthrough(void);

// 3x extra-frame presentation handoff (only active when ANR 3x is selected).
// Returns:
//   0 = no 3x pacing action needed
//   1 = first interpolated frame (t=1/3) is being presented; caller presents it at
//       displayTime, then immediately queues extraTexture (CF-retained MTLTexture)
//       for extraDisplayTime and calls fsr4_anr_release_extra_ticket(ticket, presented).
//   2 = real frame following an inserted t=2/3 frame; caller presents it at displayTime.
// Times use the CACurrentMediaTime clock.
typedef struct Fsr4AnrPresent {
    void *extraTexture;
    double displayTime, extraDisplayTime;
    uint64_t ticket;
} Fsr4AnrPresent;
int fsr4_anr_on_present_event(void *device, Fsr4AnrPresent *out);
// Live hooks must supply the actual drawable. The device-only entry above
// is for offscreen consumers that explicitly drain the next generated pair.
int fsr4_anr_on_drawable_present(void *layer, void *texture, int metal4, Fsr4AnrPresent *out);
int fsr4_anr_is_3x_layer(void *layer);
void fsr4_anr_release_extra_ticket(uint64_t ticket, int presented);
// The GPU finished both generated frames of this ticket.
void fsr4_anr_report_ready(uint64_t ticket, double finishedTime);
// phase: 0 and 1 are the generated frames, 2 the rendered one. displayedTime is
// the drawable's presentedTime, 0 when the display skipped the frame.
void fsr4_anr_report_displayed(uint64_t ticket, int phase, double displayedTime);

static inline const char *fsr4_anr_frame_reason(const Fsr4AnrFrame *f) {
    if(!f || f->abiVersion!=FSR4_ANR_FG_ABI || f->structSize<sizeof(*f))return "ANR: incompatible FG ABI";
    if(!f->device || !f->commandBuffer || !f->owner || !f->color || !f->depth || !f->motion || !f->output)
        return "ANR: missing FG textures/device/owner";
    if(!f->rw || !f->rh || !f->uw || !f->uh || f->rw>f->uw || f->rh>f->uh)return "ANR: invalid FG geometry";
    if (!isfinite(f->nearPlane) || f->nearPlane <= 0 || !(f->farPlane > f->nearPlane))
        return "ANR: invalid camera near/far planes";
    if(!isfinite(f->motionScaleX)||!isfinite(f->motionScaleY)||!f->motionScaleX||!f->motionScaleY)
        return "ANR: invalid motion scale";
    if(!isfinite(f->jitterX)||!isfinite(f->jitterY)||fabsf(f->jitterX)>.5f||fabsf(f->jitterY)>.5f)
        return "ANR: jitter outside pixel range";
    // uiTextureComposited only describes an optional ui texture. With no
    // texture the flag is ignored, just as there is no overlay to composite.
    if(f->colorEncoding<0||f->colorEncoding>2)return "ANR: unknown color encoding";
    return 0;
}
// 204-byte hard-frame contract recovered from the shipped GPU program.
// No camera-only flow is synthesized: MetalFX motion already contains camera
// motion, so flag 128 selects the model's explicit no-matrix path.
static inline void fsr4_anr_frame_constants(const Fsr4AnrFrame *f,uint8_t out[204],int stateValid) {
    memset(out,0,204);
    const int previous = stateValid && f->prevNearPlane > 0 && f->prevFarPlane > f->prevNearPlane;
    const float previousFar = previous ? f->prevFarPlane : f->farPlane;
    float values[]={previous ? f->prevNearPlane : f->nearPlane, isinf(previousFar) ? 0.f : previousFar,
                    f->nearPlane, isinf(f->farPlane) ? 0.f : f->farPlane,
                    f->motionScaleX*(float)f->uw/f->rw,f->motionScaleY*(float)f->uh/f->rh,
                    f->jitterX,f->jitterY};
    memcpy(out,values,sizeof(values));
    // MetalFX vectors already map the current pixel to prevColorTexture. Its
    // absolute camera jitter is not the inter-frame MV correction (bit 16).
    uint32_t flags = 128u | (f->depthReversed ? 1u : 0u) | (isinf(f->farPlane) ? 2u : 0u)
        | (f->colorIsSrgbView && f->colorEncoding == 1 ? 32u : 0u) | (stateValid ? 256u : 0u);
    memcpy(out+32,&flags,4);
    uint32_t sizes[] = {f->uw, f->uh, f->uw, f->uh, f->colorOffsetX, f->colorOffsetY,
                        f->depthOffsetX, f->depthOffsetY, f->motionOffsetX, f->motionOffsetY};
    memcpy(out + 36, sizes, sizeof(sizes));
    // Identity camera bases are intentionally ignored by flag 128.
    float camera[]={1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0};
    memcpy(out+76,camera,sizeof(camera));
}

// V.B20 d1 samples depth/motion on independent grids. With render-sized
// inputs it applies the output/render motion ratio itself, after motionScale.
static inline void fsr4_anr_render_dm_constants(const Fsr4AnrFrame *f, uint8_t out[204], int stateValid) {
    fsr4_anr_frame_constants(f, out, stateValid);
    const float scales[] = {f->motionScaleX, f->motionScaleY};
    const uint32_t sizes[] = {f->rw, f->rh, f->rw, f->rh};
    memcpy(out + 16, scales, sizeof(scales));
    memcpy(out + 36, sizes, sizeof(sizes));
}
#ifdef __cplusplus
}
#endif

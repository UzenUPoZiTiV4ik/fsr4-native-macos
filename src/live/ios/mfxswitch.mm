#include "mfxswitch.h"
#include "mfxswitch_models.h"
#include "fsr4_ios.h"
#include "fsr4_live.h"

int fsr4_ios_ignores_reactive_mask();

static Fsr4InputSurface region(const MFXSwitchSurface &s) {
    return {s.width, s.height, s.offsetX, s.offsetY};
}

static int encode(const MFXSwitchFrameV1 *input) {
    if (!input || input->structSize < sizeof(*input) || input->abiVersion != MFXSWITCH_ABI_V1)
        return 0;
    const auto &s = *input;
    Fsr4LiveFrameV2 v = {};
    v.structSize = sizeof(v);
    v.abiVersion = FSR4_LIVE_FRAME_ABI_V2;
    v.geometry = {region(s.color), region(s.depth), region(s.motion), region(s.output),
                  s.maxInputWidth, s.maxInputHeight};
    v.inputContentProperties = s.inputContentProperties;
    auto &f = v.frame;
    f.device = s.device;
    f.commandBuffer = s.commandBuffer;
    f.owner = s.owner;
    f.color = s.color.texture;
    f.depth = s.depth.texture;
    f.motion = s.motion.texture;
    f.output = s.output.texture;
    f.exposure = s.exposure;
    // The FSR 4 models have no reactive-mask input. Leave the host texture untouched.
    f.rw = s.inputWidth; f.rh = s.inputHeight;
    f.uw = s.outputWidth; f.uh = s.outputHeight;
    f.jitterX = s.jitterX; f.jitterY = s.jitterY;
    f.mvScaleX = s.mvScaleX; f.mvScaleY = s.mvScaleY;
    f.preExposure = s.preExposure;
    f.reset = s.reset; f.depthReversed = s.depthReversed;
    f.jitteredMV = s.jitteredMV; f.outputResMV = s.outputResMV;
    f.autoExposure = s.autoExposure;
    f.mvOffX = s.motion.offsetX; f.mvOffY = s.motion.offsetY;
    return fsr4_encode_live_frame_v2(&v);
}

const MFXSwitchAPI *mfxswitch_get_api(uint32_t version) {
    static const MFXSwitchAPI api = {
        sizeof(MFXSwitchAPI), MFXSWITCH_ABI_V1, upscalerModelCount, upscalerModelAt,
        fsr4_ios_select_model, encode, fsr4_invalidate_live_owner, fsr4_release_live_owner,
        fsr4_ios_ignores_reactive_mask
    };
    return version == api.abiVersion ? &api : nullptr;
}

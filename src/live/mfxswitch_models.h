#pragma once
#include <iterator>

namespace {
struct Entry {
    int profile;
    MFXSwitchUpscalerModel model;
};
// Public IDs are independent of the runtime profile names.
constexpr Entry models[] = {
    {5, {"mfx.amd.fsr.4.1.2", "FSR 4 Lite", nullptr}},
    {2, {"mfx.amd.fsr.4.1.1", "FSR 4 Full", nullptr}},
    {7, {"int8-lite-lossy", "FSR 4 Lite RG", "mfx.amd.fsr.4.1.2"}},
    {4, {"lossy2", "FSR 4 Full RG", "mfx.amd.fsr.4.1.1"}},
};
}

static inline uint32_t upscalerModelCount() { return std::size(models); }
static inline const MFXSwitchUpscalerModel *upscalerModelAt(uint32_t index) {
    return index < upscalerModelCount() ? &models[index].model : nullptr;
}

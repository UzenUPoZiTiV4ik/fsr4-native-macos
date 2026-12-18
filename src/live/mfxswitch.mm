// FSR4Mac adapter for the provider-independent MFXSwitch contract.
#include "mfxswitch.h"
#include "mfxswitch_models.h"
#include <cstring>

extern "C" int fsr4_ignores_reactive_mask(void);
extern "C" int fsr4_set_process_mode(int mode);
static int selectUpscalerModel(const char *, const char *identifier) {
    if (!identifier) return fsr4_set_process_mode(0);
    if (!strcmp(identifier, "system")) return fsr4_set_process_mode(-1);
    for (const auto &entry : models)
        if (!strcmp(identifier, entry.model.identifier)) return fsr4_set_process_mode(entry.profile);
    return 0;
}

const MFXSwitchAPI *mfxswitch_get_api(uint32_t version) {
    static const MFXSwitchAPI api = {
        sizeof(MFXSwitchAPI), MFXSWITCH_ABI_V1, upscalerModelCount, upscalerModelAt,
        selectUpscalerModel, fsr4_ignores_reactive_mask
    };
    return version == api.abiVersion ? &api : nullptr;
}

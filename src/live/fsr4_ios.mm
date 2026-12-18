#include "fsr4_ios.h"
#include "mfxswitch_models.h"
#include "fsr4_live.h"
#include <atomic>
#include <cstring>
#include <string>
#include <unistd.h>

static std::atomic<bool> configured{false};

int fsr4_ios_ignores_reactive_mask() { return configured.load(); }

uint32_t fsr4_ios_model_count(void) { return upscalerModelCount(); }

const Fsr4IosModel *fsr4_ios_model_at(uint32_t index) {
    return upscalerModelAt(index);
}

int fsr4_ios_select_model(const char *assetRoot, const char *model) {
    if (!assetRoot || assetRoot[0] != '/' || !model) return 0;
    const std::string graphs = std::string(assetRoot) + "/Graphs";
    if (access((graphs + "/runtime-msl-v1").c_str(), R_OK)) return 0;
    for (const auto &entry : models) {
        if (strcmp(model, entry.model.identifier)) continue;
        if (setenv("FSR4_ROOT", assetRoot, 1) || setenv("FSR4_BUILD_DIR", graphs.c_str(), 1) ||
            setenv("FSR4_SETTINGS", "none", 1) ||
            setenv("FSR4_COMPILE", "0", 1) || setenv("FSR4_PANEL", "0", 1) ||
            setenv("FSR4_PROFILE", fsr4_live_profile_name(entry.profile), 1) || setenv("FSR4_LOSSY_GRID", "1", 1)) return 0;
        fsr4_live_set_profile(entry.profile);
        configured.store(true);
        return 1;
    }
    return 0;
}

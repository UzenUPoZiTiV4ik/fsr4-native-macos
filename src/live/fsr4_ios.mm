#include "fsr4_ios.h"
#include "fsr4_live.h"
#include <cstring>
#include <string>
#include <unistd.h>
#include <iterator>

namespace {
struct Entry {
    int profile;
    Fsr4IosModel model;
};
const Entry models[] = {
    {5, {fsr4_live_profile_name(5), "FSR 4 Lite"}},
    {2, {fsr4_live_profile_name(2), "FSR 4 Full"}},
    {7, {fsr4_live_profile_name(7), "FSR 4 Lite RG"}},
    {4, {fsr4_live_profile_name(4), "FSR 4 Full RG"}},
};
}

uint32_t fsr4_ios_model_count(void) {
    return std::size(models);
}

const Fsr4IosModel *fsr4_ios_model_at(uint32_t index) {
    return index < fsr4_ios_model_count() ? &models[index].model : nullptr;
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
            setenv("FSR4_PROFILE", model, 1) || setenv("FSR4_LOSSY_GRID", "1", 1)) return 0;
        fsr4_live_set_profile(entry.profile);
        return 1;
    }
    return 0;
}

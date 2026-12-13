// SPDX-License-Identifier: MIT
// CPU-only adapter/live/parser contract. Device creation is replaced with a
// stub, so neither accepted nor rejected CLI options can touch a GPU.
#include "../../src/fsr41x/fsr412_live.mm"
#include <stdexcept>
#include <vector>

static int deviceQueries = 0;
static id<MTLDevice> fsr412_cpu_only_device() { ++deviceQueries; return nil; }
#define MTLCreateSystemDefaultDevice fsr412_cpu_only_device
#include "../../src/fsr41x/fsr412_cli.mm"
#undef MTLCreateSystemDefaultDevice

static int selectedProfile = 5;
static int selectedNewLook = 1;
extern "C" void fsr4_live_get_new_look(int *enabled) { if (enabled) *enabled = selectedNewLook; }
extern "C" void fsr4_live_get_lossy_grid(int *enabled) {
    *enabled = fsr4_settings::LossyGrid::from_environment().enabled;
}
extern "C" void fsr4_live_get_lossy_grid_params(float *div, float *width, int *skip) {
    const auto grid = fsr4_settings::LossyGrid::from_environment();
    *div = grid.gridDiv;
    *width = grid.filterWidth;
    *skip = grid.frameSkip;
}
extern "C" void fsr4_live_get_lossy_grid_beta2(int *fast_history, int *skip_rules) {
    const auto grid = fsr4_settings::LossyGrid::from_environment();
    if (fast_history) *fast_history = grid.fastHistory ? 1 : 0;
    if (skip_rules) *skip_rules = grid.skipRules;
}
extern "C" void fsr4_live_get_profile(int *profile) { if (profile) *profile = selectedProfile; }
extern "C" void fsr4_live_get_sharpness(float *sharpness, int *rcas) {
    if (sharpness) *sharpness = .4f;
    if (rcas) *rcas = 1;
}
extern "C" void fsr4_live_get_pixelization_strength(float *strength) {
    if (strength) *strength = fsr412::kPixelFixStrength;
}
extern "C" void fsr4_live_get_status(Fsr4LiveStatus *status) { if (status) *status = {}; }
extern "C" void fsr4_live_set_status(const Fsr4LiveStatus *) {}

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
static void clear_settings_env() {
    for (const char *key : {"FSR4_PROFILE", "FSR4_MODEL", "FSR4_NEURAL_TILE_SIZE",
                           "FSR4_OPTIMIZE", "FSR4_PRESET", "FSR4_COLORSPACE", "FSR4_LOW_RES_MV",
                           "FSR4_JITTERED_MV", "FSR4_AUTOEXPOSURE", "FSR4_COMPILE", "FSR4_TEMPORAL_QUALITY",
                           "FSR4_LOSSY_GRID", "FSR4_LOSSY_GRID_DIV", "FSR4_LOSSY_FILTER_WIDTH", "FSR4_LOSSY_FRAME_SKIP",
                           "FSR4_LOSSY_FAST_HISTORY", "FSR4_LOSSY_SKIP_RULES",
                           "FSR4_RG_H5", "FSR4_RG_D5", "FSR4_RG_COLOR_TILE", "FSR4_NEW_LOOK"}) unsetenv(key);
    setenv("FSR4_ROOT", "/tmp/fsr412-cpu-options", 1);
}
static void cli(std::vector<std::string> arguments, bool accepted) {
    arguments.insert(arguments.begin(), "fsr4mac");
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    deviceQueries = 0;
    require(fsr412_main(int(argv.size()), argv.data()) == 1, "CPU CLI did not report its stubbed device/error");
    require(deviceQueries == (accepted ? 1 : 0), "CLI validation occurred after device creation or rejected valid options");
}

static void test_grid_validation() {
    fsr412::Options valid;
    std::string error;
    valid.reducedGrid.enabled = true;
    require(fsr412::validate_options(valid, error), "automatic reduced-grid settings rejected");
    valid.profile = fsr412::Profile::Int8LiteLossy;
    valid.reducedGrid.gridDiv = 2.75f;
    valid.reducedGrid.filterWidth = 1.5f;
    valid.reducedGrid.frameSkip = 3;
    require(fsr412::validate_options(valid, error), "valid manual reduced-grid settings rejected");

    auto reject = [&](auto change, const char *reason) {
        auto invalid = valid;
        change(invalid);
        error.clear();
        require(!fsr412::validate_options(invalid, error), "invalid reduced-grid option accepted");
        require(error.find(reason) != std::string::npos, "wrong reduced-grid error");
    };
    reject([](auto &o) { o.reducedGrid.gridDiv = 2.0f; }, "divisor");
    reject([](auto &o) { o.reducedGrid.filterWidth = 1.7f; }, "filter width");
    reject([](auto &o) { o.reducedGrid.frameSkip = 1; }, "frame skip");
    reject([](auto &o) { o.reducedGrid.skipRules = 3; }, "skip rules");
    reject([](auto &o) { o.backend = fsr412::Backend::Reference; }, "reference");
    reject([](auto &o) { o.newLook = true; }, "new-look");
    reject([](auto &o) { o.neuralTileSize = 128; }, "tiling");
    reject([](auto &o) { o.pixelFix = true; }, "pixelization");
}

static void test_grid_live_and_cli(const Fsr4LiveFrameV2 &input) {
    clear_settings_env();
    selectedProfile = 7;
    fsr412::Frame frame;
    fsr412::Options live;
    std::string error;
    require(!fsr4_settings::LossyGrid{}.enabled, "reduced-grid became a default");
    require(options_for(input, frame, live, error) && !live.reducedGrid.enabled && live.newLook,
            "stable Lite Lossy did not apply new-look by default");
    selectedNewLook = 0;
    setenv("FSR4_LOSSY_GRID", "0", 1);
    require(options_for(input, frame, live, error) && !live.reducedGrid.enabled && !live.newLook,
            "explicit full-grid/new-look opt-out ignored");
    selectedNewLook = 1;
    for (const auto *key : {"FSR4_NEURAL_TILE_SIZE", "FSR4_COLORSPACE"}) {
        setenv(key, !strcmp(key, "FSR4_COLORSPACE") ? "srgb" : "128", 1);
        fsr412::Options incompatible;
        require(options_for(input, frame, incompatible, error) && !incompatible.newLook,
                "default new-look broke a supported Lite Lossy route");
        unsetenv(key);
    }
    auto large = input;
    large.frame.uw = 5120;
    require(options_for(large, frame, live, error) && !live.newLook, "5K live frame requested unsupported new-look");
    setenv("FSR4_LOSSY_GRID", "1", 1);
    setenv("FSR4_LOSSY_GRID_DIV", "3.25", 1);
    setenv("FSR4_LOSSY_FILTER_WIDTH", "1.5", 1);
    setenv("FSR4_LOSSY_FRAME_SKIP", "4", 1);
    setenv("FSR4_LOSSY_FAST_HISTORY", "0", 1);
    setenv("FSR4_LOSSY_SKIP_RULES", "light", 1);
    setenv("FSR4_RG_H5", "1", 1);
    setenv("FSR4_RG_D5", "0", 1);
    setenv("FSR4_RG_COLOR_TILE", "1", 1);
    setenv("FSR4_NEURAL_TILE_SIZE", "128", 1);
    require(options_for(input, frame, live, error), "live Lite Lossy rejected reduced-grid");
    const auto &grid = live.reducedGrid;
    require(grid.enabled && !live.newLook && !live.neuralTileSize, "reduced-grid did not override conflicting live settings");
    require(grid.gridDiv == 3.25f && grid.filterWidth == 1.5f && grid.frameSkip == 4
            && !grid.fastHistory && grid.skipRules == 2u, "live grid parameters lost");
    require(grid.history5Tap && !grid.depth5Tap && grid.useColorTile, "live grid tuning lost");
    unsetenv("FSR4_NEURAL_TILE_SIZE");

    cli({"--reference"}, false);
    cli({"--reference", "--no-reduced-grid"}, true);
    setenv("FSR4_RG_H5", "bad", 1);
    require(!options_for(input, frame, live, error), "active grid ignored malformed live tuning");
    selectedProfile = 5;
    require(options_for(input, frame, live, error) && !grid.enabled, "live grid leaked into ordinary Lite");
    selectedNewLook = 0;
    cli({"--scalar"}, false);
    clear_settings_env();

    cli({"--lossy-grid", "--scalar", "--grid-div", "5", "--filter-width", "1.2", "--frame-skip", "2",
         "--skip-rules", "full", "--rg-no-fast-history", "--rg-fast-history",
         "--rg-h5", "--rg-h9", "--rg-d5", "--rg-d9", "--rg-tile", "--rg-no-tile"}, true);
    cli({"--reduced-grid", "--reference"}, false);
    cli({"--reduced-grid", "--grid-div", "1"}, false);
    cli({"--reduced-grid", "--grid-div", "5.1"}, false);
    cli({"--reduced-grid", "--filter-width", "3"}, false);
    cli({"--reduced-grid", "--frame-skip", "1"}, false);
    cli({"--reduced-grid", "--skip-rules", "3"}, false);
}

int main() { @autoreleasepool { try {
    clear_settings_env();
    fsr412::Options options;
    require(options.profile == fsr412::Profile::Int8Lite && !options.pixelFix && !options.neuralTileSize,
            "ordinary Lite default changed");
    for (const char *name : {"int8-lite-lossy", "lite-lossy", "int8-lite-lossy-tiled", "lite-lossy-tiled"}) {
        require(fsr412::parse_profile(name, options.profile), "Lossy alias rejected");
        require(options.profile == fsr412::Profile::Int8LiteLossy, "Lossy alias selected ordinary Lite");
        options.neuralTileSize = fsr412::tiled_profile(name) ? 512 : 0;
        require(std::string(fsr412::profile_name(options)) == (options.neuralTileSize ? "int8-lite-lossy-tiled" : "int8-lite-lossy"),
                "actual Lossy report profile mismatch");
    }
    require(fsr412::profile_from_int(7) == fsr412::Profile::Int8LiteLossy
            && fsr412::profile_from_int(8) == fsr412::Profile::Int8LiteLossy, "live Lossy ID mapping rejected");
    for (unsigned tile : {0u, 128u, 256u, 512u, 1024u, 2048u}) {
        unsigned parsed = 999;
        require(fsr412::parse_neural_tile_size(std::to_string(tile), parsed) && parsed == tile, "valid neural tile rejected");
    }
    for (const char *bad : {"", "-1", "+512", "0128", "127", "513", "4096", "1.0", "512junk"}) {
        unsigned parsed = 0;
        require(!fsr412::parse_neural_tile_size(bad, parsed), "invalid neural tile accepted");
    }
    std::string error;
    options.backend = fsr412::Backend::Reference;
    require(!fsr412::validate_options(options, error) && error.find("reference") != std::string::npos,
            "Lossy reference silently accepted");
    options.profile = fsr412::Profile::Int8Lite; options.neuralTileSize = 512;
    require(!fsr412::validate_options(options, error), "ordinary Lite neural tiles accepted");
    options.neuralTileSize = 0; fsr412::apply_pixel_fix(options,true,0.5f);
    require(options.pixelFix && std::string(fsr412::profile_name(options)) == "int8-lite",
            "pixel fix reporting compatibility changed");
    options.pixelFix = false; options.optimize = 1;
    for (auto profile : {fsr412::Profile::Int8Lite, fsr412::Profile::Int8LiteLossy}) {
        options.profile = profile; options.temporalQuality = 1;
        require(!fsr412::validate_options(options, error) && error.find("4.1.1") != std::string::npos,
                "legacy temporal quality silently accepted on Lite");
    }
    options.temporalQuality = 0;

    Fsr4LiveFrameV2 input = {}; input.frame.rw = 1280; input.frame.uw = 1920;
    test_grid_validation();
    test_grid_live_and_cli(input);
    // New-look and neural tiling belong to legacy Lossy. Reduced Grid is
    // enabled by default and deliberately clears both (tested above).
    setenv("FSR4_LOSSY_GRID", "0", 1);
    for (int id : {5, 6, 7, 8}) {
        fsr412::Frame frame; fsr412::Options live;
        selectedProfile = id;
        require(options_for(input, frame, live, error), "valid live mode rejected");
        require(live.profile == (id >= 7 ? fsr412::Profile::Int8LiteLossy : fsr412::Profile::Int8Lite), "live model mismatch");
        require(live.neuralTileSize == (id == 8 ? 512u : 0u) && live.pixelFix == (id == 6),
                "live tile/pixel-fix mapping mismatch");
    }
    selectedNewLook = 1;
    for (int id : {5, 6, 7, 8}) {
        selectedProfile = id; fsr412::Frame f; fsr412::Options o;
        require(options_for(input, f, o, error), "valid new-look preference rejected");
        require(o.newLook == (id == 7), "new-look leaked into another live mode");
    }
    selectedNewLook = 0;
    {
        fsr412::Options o; o.profile = fsr412::Profile::Int8LiteLossy; o.newLook = true;
        require(fsr412::validate_options(o,error), "whole-frame new-look rejected");
        o.neuralTileSize = 128;
        require(!fsr412::validate_options(o,error), "new-look accepted tiled route");
        o.neuralTileSize = 0; o.colorspace = 1;
        require(!fsr412::validate_options(o,error), "log-space constants applied to nonlinear colors");
    }
    cli({"--profile", "int8-lite-lossy", "--scalar", "--new-look"}, true);
    for (const char *name : {"int8-lite", "int8-lite-lossy-tiled"})
        cli({"--profile", name, "--scalar", "--new-look"}, false);
    cli({"--profile", "int8-lite-lossy", "--scalar", "--new-look", "--tier", "4320"}, false);
    selectedProfile = 8;
    setenv("FSR4_NEURAL_TILE_SIZE", "256", 1);
    fsr412::Frame frame; fsr412::Options live;
    require(options_for(input, frame, live, error) && live.neuralTileSize == 256, "live env overrides rejected");
    setenv("FSR4_NEURAL_TILE_SIZE", "0", 1);
    require(options_for(input, frame, live, error) && !live.neuralTileSize, "zero override did not disable partial tiles");
    selectedProfile = 5;
    require(!options_for(input, frame, live, error), "ordinary Lite accepted an explicit neural tile env");
    selectedProfile = 7; unsetenv("FSR4_NEURAL_TILE_SIZE"); setenv("FSR4_MODEL", "reference", 1);
    require(!options_for(input, frame, live, error) && error.find("reference") != std::string::npos, "live Lossy reference accepted");
    clear_settings_env();
    fsr412::Options liveValidation;
    // FSR4_TEMPORAL_QUALITY belongs to the 4.1.1 hook; the 4.1.2 bridge never
    // turns it into a Lite option, so a stray value cannot change the graph.
    setenv("FSR4_OPTIMIZE", "1", 1); setenv("FSR4_TEMPORAL_QUALITY", "1", 1);
    require(options_for(input, frame, liveValidation, error) && liveValidation.temporalQuality == 0,
            "live 4.1.2 accepted a legacy temporal-quality mode");
    setenv("FSR4_TEMPORAL_QUALITY", "bad", 1);
    require(options_for(input, frame, liveValidation, error), "stray temporal-quality env broke the live bridge");
    clear_settings_env();

    for (const char *profile : {"int8-lite-lossy", "int8-lite-lossy-tiled", "lite-lossy", "lite-lossy-tiled"}) {
        cli({"--profile", profile, "--reference"}, false);
        cli({"--profile", profile, "--scalar", "--neural-tile-size", "0"}, true);
        cli({"--profile", profile, "--simd", "--neural-tile-size", "2048"}, true);
        cli({"--profile", profile, "--scalar", "--pixelization-fix"}, false);
    }
    cli({"--profile", "int8-lite", "--neural-tile-size", "0"}, false);
    cli({"--profile", "int8-lite-lossy", "--neural-tile-size", "513"}, false);
    cli({"--profile", "int8-lite-hair", "--scalar"}, true);
    cli({"--profile", "int8-lite-pixfix", "--scalar"}, true);
    setenv("FSR4_NEURAL_TILE_SIZE", "128", 1);
    cli({"--profile", "int8-lite-lossy-tiled", "--scalar"}, true);
    cli({"--profile", "int8-lite", "--scalar"}, false);
    setenv("FSR4_NEURAL_TILE_SIZE", "bad", 1);
    cli({"--profile", "int8-lite-lossy", "--scalar"}, false);
    clear_settings_env();
    // FSR4_TEMPORAL_QUALITY is a 4.1.1 setting; the 4.1.2 CLI has no such flag.
    setenv("FSR4_TEMPORAL_QUALITY", "1", 1);
    cli({"--profile", "int8-lite", "--scalar"}, true);
    cli({"--profile", "int8-lite-lossy", "--scalar"}, true);
    clear_settings_env();
    setenv("FSR4_OPTIMIZE", "1", 1);
    cli({"--profile", "int8-lite-lossy", "--scalar"}, true);
    cli({"--profile", "int8-lite-lossy", "--scalar", "--pixelization-fix"}, false);
    clear_settings_env();
    puts("FSR 4.1.2 CPU options passed (no GPU device created)"); return 0;
} catch (const std::exception &error) {
    fprintf(stderr, "FSR 4.1.2 CPU options test: %s\n", error.what()); return 1;
} } }

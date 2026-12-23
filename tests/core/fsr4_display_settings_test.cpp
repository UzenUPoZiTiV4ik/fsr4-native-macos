// SPDX-License-Identifier: MIT
#include "../../src/common/fsr4_display_settings.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

int main() {
    using namespace fsr4_display;
    // Reflex / Blur Busters Auto VRR curve across standard macOS & external FreeSync displays.
    assert(auto_vrr_fps(60.0) == 58);
    assert(auto_vrr_fps(75.0) == 73);
    assert(auto_vrr_fps(120.0) == 116);
    assert(auto_vrr_fps(144.0) == 138);
    assert(auto_vrr_fps(165.0) == 157);
    assert(auto_vrr_fps(240.0) == 224);
    assert(auto_vrr_fps(0.0) == 58);

    // Auto VRR engages VSync automatically unless explicitly forced Off.
    assert(effective_vsync(VSyncMode::Game, kFpsAutoVrr) == VSyncMode::ForceOn);
    assert(effective_vsync(VSyncMode::ForceOff, kFpsAutoVrr) == VSyncMode::ForceOff);
    assert(effective_vsync(VSyncMode::Game, 60) == VSyncMode::Game);
    assert(effective_fps_cap(kFpsOff, 120.0) == 0);
    assert(effective_fps_cap(kFpsAutoVrr, 120.0) == 116);
    assert(effective_fps_cap(72, 120.0) == 72);

    // Parsing & validation.
    VSyncMode vm = VSyncMode::Game;
    assert(parse_vsync("game", vm) && vm == VSyncMode::Game);
    assert(parse_vsync("on", vm) && vm == VSyncMode::ForceOn);
    assert(parse_vsync("off", vm) && vm == VSyncMode::ForceOff);
    assert(!parse_vsync("invalid", vm));

    int fps = 0;
    assert(parse_fps_limit("off", fps) && fps == 0);
    assert(parse_fps_limit("auto_vrr", fps) && fps == -1);
    assert(parse_fps_limit("116", fps) && fps == 116);
    assert(!parse_fps_limit("10", fps));
    assert(!parse_fps_limit("500", fps));

    int aniso = 0;
    assert(parse_anisotropy("0", aniso) && aniso == 0);
    assert(parse_anisotropy("16", aniso) && aniso == 16);
    assert(!parse_anisotropy("32", aniso));

    // Only the process drawing the game owns the shared status file.
    const uint64_t second = 1000000000ULL;
    assert(owns_display_status("re9.exe", 10 * second, 11 * second));
    assert(!owns_display_status("re9.exe", 0, 11 * second));
    assert(!owns_display_status("re9.exe", 10 * second, 13 * second));
    assert(!owns_display_status("Steam.exe", 10 * second, 10 * second));
    assert(!owns_display_status("gameoverlayui64.exe", 10 * second, 10 * second));
    assert(owns_display_status("steamworld.exe", 10 * second, 10 * second));

    // Atomic file round-trip.
    char dir[] = "/tmp/fsr4-display-settings-XXXXXX";
    assert(mkdtemp(dir) != nullptr);
    const std::string path = std::string(dir) + "/display-settings.conf";
    assert(write_settings(path, VSyncMode::ForceOn, kFpsAutoVrr, 16));
    auto loaded = read_settings(path);
    assert(loaded.exists && loaded.valid);
    assert(loaded.vsync == VSyncMode::ForceOn);
    assert(loaded.fpsLimit == kFpsAutoVrr);
    assert(loaded.anisotropy == 16);

    assert(write_settings(path, VSyncMode::ForceOff, 72, 0));
    loaded = read_settings(path);
    assert(loaded.valid && loaded.vsync == VSyncMode::ForceOff && loaded.fpsLimit == 72 && loaded.anisotropy == 0);
    assert(!write_settings(path, VSyncMode::Game, 5, 0));
    assert(!write_settings(path, VSyncMode::Game, 0, 7));

    unlink(path.c_str());
    rmdir(dir);
    puts("display settings contract passed");
    return 0;
}

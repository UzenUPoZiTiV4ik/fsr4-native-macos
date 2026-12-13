// SPDX-License-Identifier: MIT
// CPU-only panel settings test. Does not launch NSApplication or the game.
#define main fsr4_panel_app_main
#include "../../tools/crossover/panel_app.mm"
#undef main
#include <stdexcept>

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
static void fixture(const std::string &path, const char *text) {
    FILE *file = fopen(path.c_str(), "w"); require(file, "cannot write fixture");
    bool ok = fputs(text, file) >= 0;
    if (fclose(file)) ok = false;
    require(ok, "cannot save fixture");
}

static void check_grid(bool enabled, float div, float width, int skip) {
    bool actualEnabled;
    float actualDiv, actualWidth;
    int actualSkip;
    read_lossy_grid_settings(actualEnabled, actualDiv, actualWidth, actualSkip);
    require(actualEnabled == enabled && actualDiv == div && actualWidth == width && actualSkip == skip,
            "panel read the wrong reduced-grid settings");
}

static std::string receipt_fixture(const std::string &base, const char *schema = "fsr412_lite_lossy_import_v1",
                            const char *source = "5f17b595b5abd9fbe19178f21912a4046bbe560929383ef889a43f7109110a43") {
    const char *weights = "weights";
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(weights, (CC_LONG)strlen(weights), digest);
    NSMutableString *hash = [NSMutableString stringWithCapacity:64];
    for (unsigned char byte : digest) [hash appendFormat:@"%02x", byte];
    NSDictionary *receipt = @{@"schema": [NSString stringWithUTF8String:schema],
                              @"source_dll_sha256": [NSString stringWithUTF8String:source],
                              @"initializers": @{@"initializers-lite-lossy.bin": hash}};
    NSData *data = [NSJSONSerialization dataWithJSONObject:receipt options:0 error:nil];
    require([data writeToFile:[NSString stringWithUTF8String:(base + "/import.json").c_str()] atomically:YES], "cannot save receipt");
    return hash.UTF8String;
}

int main() { @autoreleasepool { try {
    char temporary[] = "/tmp/fsr4-panel-settings-XXXXXX";
    require(mkdtemp(temporary), "cannot create temporary root");
    g_root = temporary;
    require(mkdir((g_root + "/build").c_str(), 0700) == 0, "cannot create build fixture");
    const std::string base = g_root + "/build/fsr412_lossy";
    require(mkdir(base.c_str(), 0700) == 0, "cannot create weights fixture");
    require(mkdir((g_root + "/dist").c_str(), 0700) == 0, "cannot create dist fixture");
    require(mkdir((g_root + "/dist/crossover").c_str(), 0700) == 0, "cannot create panel fixture");
    for (const char *key : {"FSR4_PROFILE", "FSR4_NEW_LOOK", "FSR4_LOSSY_GRID", "FSR4_LOSSY_GRID_DIV",
                            "FSR4_LOSSY_FILTER_WIDTH", "FSR4_LOSSY_FRAME_SKIP",
                            "FSR4_LOSSY_FAST_HISTORY", "FSR4_LOSSY_SKIP_RULES"}) unsetenv(key);
    g_has402 = g_has_lossy2 = false;
    g_has_lite_lossy = has_lite_lossy();
    require(!g_has_lite_lossy, "missing weights offered legacy Lite Lossy");
    check_grid(false, 0, 0, 0);
    require(read_new_look(), "missing settings did not enable new-look");
    require(stop_for_profile(4) == -1 && stop_for_profile(7) == -1 && stop_for_profile(8) == -1,
            "full-grid Lossy stops offered without weights");

    // Without weights, only opting into Beta (saved or pinned) unlocks both Lossy stops.
    for (bool savedGrid : {false, true}) {
        const bool savedLook = !savedGrid;
        require(write_settings(.5f, true, 7, false, .5f, savedLook, savedGrid), "cannot save Lossy preferences");
        require((stop_for_profile(4) >= 0) == savedGrid && (stop_for_profile(7) >= 0) == savedGrid,
                "saved Beta preference did not control Lossy stops");
        require(read_new_look() == savedLook, "saved new-look preference ignored");
        setenv("FSR4_LOSSY_GRID", savedGrid ? "0" : "1", 1);
        setenv("FSR4_NEW_LOOK", savedLook ? "0" : "1", 1);
        require((stop_for_profile(4) >= 0) == !savedGrid && (stop_for_profile(7) >= 0) == !savedGrid
                && stop_for_profile(8) == -1, "grid pin did not control Lossy stops");
        require(read_new_look() == !savedLook, "new-look pin ignored");
        require(write_settings(.6f, true, 7, false, .5f), "cannot save sharpness while pinned");
        auto saved = read_kv(dist_path("panel.conf"));
        require(saved["lossy_grid"] == (savedGrid ? "1" : "0") && saved["new_look"] == (savedLook ? "1" : "0"),
                "unrelated panel save overwrote preferences with environment pins");
        unsetenv("FSR4_LOSSY_GRID");
        unsetenv("FSR4_NEW_LOOK");
    }
    require(unlink(dist_path("panel.conf").c_str()) == 0, "cannot restore settings defaults");
    require(mode_profile(-1) == 5, "documented unselected fallback changed");
    fixture(base + "/initializers-lite-lossy.bin", "weights");
    require(!has_lite_lossy(), "initializer without receipt offered Lite Lossy");
    unlink((base + "/initializers-lite-lossy.bin").c_str());
    const std::string fixturePin = receipt_fixture(base);
    require(!has_lite_lossy(fixturePin.c_str()), "receipt without initializer offered Lite Lossy");
    fixture(base + "/initializers-lite-lossy.bin", "weights");
    for (const char *malformed : {"not JSON", "[]", "{}", "{\"initializers\": []}"}) {
        fixture(base + "/import.json", malformed);
        require(!has_lite_lossy(fixturePin.c_str()), "malformed receipt offered Lite Lossy");
    }
    receipt_fixture(base, "other");
    require(!has_lite_lossy(fixturePin.c_str()), "wrong receipt schema offered Lite Lossy");
    receipt_fixture(base, "fsr412_lite_lossy_import_v1", "untrusted DLL");
    require(!has_lite_lossy(fixturePin.c_str()), "wrong source DLL offered Lite Lossy");
    receipt_fixture(base);
    fixture(base + "/initializers-lite-lossy.bin", "ordinary Lite or corrupt bytes");
    require(!has_lite_lossy(fixturePin.c_str()), "hash mismatch offered Lite Lossy");
    fixture(base + "/initializers-lite-lossy.bin", "");
    require(!has_lite_lossy(fixturePin.c_str()), "empty initializer offered Lite Lossy");
    fixture(base + "/initializers-lite-lossy.bin", "weights");
    require(!has_lite_lossy(), "production pin accepted self-consistent replacement weights");
    g_has_lite_lossy = has_lite_lossy(fixturePin.c_str());
    require(g_has_lite_lossy, "both required inputs did not enable Lite Lossy");
    require(mode_profile(stop_for_profile(7)) == 7, "Lite Lossy stop ID mismatch");
    require(stop_for_profile(8) == -1, "tiled is still offered in the panel");
    {
        int modes[8]; const int count = panel_modes(modes);
        require(count == 3 && modes[0] == 2 && modes[1] == 5 && modes[2] == 7,
                "quality/performance stops have the wrong order");
        require(stop_for_profile(6) == stop_for_profile(5), "pixelization fix must reuse the Lite stop");
        for (int optional = 0; optional < 4; ++optional) {
            g_has402 = (optional & 1) != 0; g_has_lossy2 = (optional & 2) != 0;
            const int available = panel_modes(modes);
            require((stop_for_profile(4) >= 0) == g_has_lossy2, "full-grid Lossy stop did not follow its weights");
            require(modes[0] == 2 && modes[available - 1] == 7, "slider endpoints changed");
            for (int i = 0; i < available; ++i) {
                require(modes[i] != 8, "tiled is selectable");
                require(mode_profile(i) == modes[i] && stop_for_profile(modes[i]) == i, "stop/ID round trip failed");
            }
        }
        g_has402 = g_has_lossy2 = false;
        require(profile_after_change(8, stop_for_profile(5), false, true) == 8, "sharpness edit silently replaced tiled");
        require(profile_after_change(7, -1, true, false) == 7, "invalid stop replaced the saved mode");
        require(profile_after_change(8, stop_for_profile(5), true, false) == 5, "explicit mode switch failed");
        require(profile_after_change(2, stop_for_profile(5), true, true) == 6, "Lite switch lost the pixelization fix");
        require(profile_after_change(6, stop_for_profile(2), true, true) == 2, "fix forced the wrong model");
        require(profile_after_change(6, -1, false, false) == 5, "disabling the fix did not return to Lite");
        require([kModeExplanation containsString:@"Render and output resolution stay unchanged"], "resolution disclaimer missing");
        require([kModeExplanation containsString:@"stutters or pauses"] && [kModeExplanation containsString:@"Try different modes"],
                "switching guidance missing");
    }
    require(profile_from_name("lite-lossy", -1) == 7 && profile_from_name("7", -1) == 7, "Lossy aliases rejected");
    require(profile_from_name("lite-lossy-tiled", -1) == 8 && profile_from_name("8", -1) == 8, "tiled aliases rejected");
    setenv("FSR4_LOSSY_GRID", "1", 1);
    setenv("FSR4_LOSSY_GRID_DIV", "3.25", 1);
    setenv("FSR4_LOSSY_FILTER_WIDTH", "1.35", 1);
    setenv("FSR4_LOSSY_FRAME_SKIP", "4", 1);
    check_grid(true, 3.25f, 1.35f, 4);
    // An ordinary panel save must not make the temporary Beta pin permanent.
    require(write_settings(.5f, true, 7, false, .5f), "first panel save failed");
    auto keys = read_kv(dist_path("panel.conf"));
    require(!keys.count("lossy_grid") && keys["new_look"] == "1", "first save did not preserve defaults");
    for (const char *key : {"FSR4_LOSSY_GRID", "FSR4_LOSSY_GRID_DIV", "FSR4_LOSSY_FILTER_WIDTH", "FSR4_LOSSY_FRAME_SKIP"})
        unsetenv(key);
    fixture(dist_path("panel.conf"), "profile=lossy2\n");
    check_grid(false, 0, 0, 0);
    fixture(dist_path("panel.conf"), "lossy_grid=1oops\nlossy_grid_div=3.0junk\nlossy_filter_width=1.2x\nlossy_frame_skip=4!\n");
    check_grid(false, 0, 0, 0);
    fixture(dist_path("panel.conf"), "lossy_grid=0\nlossy_grid_div=2.875\nlossy_filter_width=1.138\nlossy_frame_skip=3\n");
    for (int id : {7, 8}) {
        require(write_settings(.6f, false, id, false, .5f), "cannot save Lossy settings");
        check_grid(false, 2.875f, 1.138f, 3);
        unlink((base + "/initializers-lite-lossy.bin").c_str());
        g_has_lite_lossy = has_lite_lossy();
        float sharp, strength; bool rcas, fix; int profile;
        read_settings(sharp, rcas, profile, fix, strength);
        require(profile == id && fabs(sharp - .6f) < 1e-4 && !rcas && !fix, "unavailable saved mode was discarded");
        require(stop_for_profile(profile) == -1, "unavailable legacy mode remains selectable");
        fixture(base + "/initializers-lite-lossy.bin", "weights");
        g_has_lite_lossy = has_lite_lossy(fixturePin.c_str());
    }
    require(write_settings(.6f, false, 8, false, .5f, -1, 1, 2.875f, 1.138f, 3), "cannot restore grid fixture");
    unsetenv("FSR4_FG");unsetenv("FSR4_FG_SETTINGS");
    require([frame_generation_warning() containsString:@"!"]&&[frame_generation_warning() containsString:@"Experimental feature"],"FG warning missing");
    for(auto mode:{fsr4_fg::Mode::MetalFX,fsr4_fg::Mode::ANR,fsr4_fg::Mode::ANR3x}){
        require(write_frame_generation(mode),"cannot save FG mode");
        require(read_frame_generation()==mode,"saved FG mode not reflected");
        float sharp,strength;bool rc,fix;int profile;read_settings(sharp,rc,profile,fix,strength);
        require(profile==8&&fabs(sharp-.6f)<1e-4&&!rc,"FG mode changed SR settings");
    }
    require(write_settings(.2f,true,7,false,.5f),"cannot save SR settings");
    require(read_frame_generation()==fsr4_fg::Mode::ANR3x,"SR change discarded FG mode");
    for(const char *bad:{"", "mode=other\n", "mode=anr\nmode=metalfx\n", "mode=anr\ngarbage\n"})
        require(!fsr4_fg::parse_settings(bad).valid,"malformed FG settings accepted");
    require(fsr4_fg::parse_settings("# mode\nschema=fsr4.fg.settings.v1\nmode=metalfx\n").valid,"valid FG file rejected");
    require(fsr4_fg::parse_settings("schema=fsr4.fg.settings.v1\nmode=anr3x\n").valid,"valid ANR 3x FG file rejected");
    require(!write_frame_generation(static_cast<fsr4_fg::Mode>(99)),"unknown FG mode saved");
    require(read_new_look(), "SR/FG changes discarded default new-look");
    require(write_settings(.3f,true,7,false,.6f,1) && read_new_look(),"new-look setting not saved");
    require(write_settings(.4f,false,5,true,.7f) && read_new_look(),"SR settings discarded new-look preference");
    require(write_frame_generation(fsr4_fg::Mode::MetalFX) && read_new_look(),"FG switch discarded new-look preference");
    require(write_settings(.4f,false,7,true,.7f,0) && !read_new_look(),"new-look opt-out not saved");
    check_grid(true, 2.875f, 1.138f, 3);
    require(write_settings(.4f, false, 5, true, .7f, 1, 0), "cannot disable reduced-grid");
    check_grid(false, 2.875f, 1.138f, 3);
    require(write_settings(.4f, false, 7, true, .7f, -1, 1, 3.f, 1.6f, 2, 0, 2), "cannot save grid overrides");
    check_grid(true, 3.f, 1.6f, 2);
    require(!read_lossy_grid().fastHistory && read_lossy_grid().skipRules == 2, "beta 2 panel settings not saved");
    require(read_new_look(), "grid edit discarded saved new-look");
    require(write_settings(.4f, false, 7, true, .7f, -1, 0, 0, 0, 0, 1, 0), "cannot restore Auto/Off");
    check_grid(false, 0, 0, 0);
    require(read_lossy_grid().fastHistory && read_lossy_grid().skipRules == 0, "beta 2 defaults not restored");
    g_managed = true;
    for (auto mode : globalModes) {
        require(set_global_profile(mode.profile), "cannot set managed mode");
        require(write_settings(.4f, true, 3, false, .5f), "cannot adjust sharpness");
        int selected; float amount, power; bool enabled, fix;
        read_settings(amount, enabled, selected, fix, power);
        require(selected == mode.profile && !read_kv(dist_path("panel.conf")).count("profile"), "stale mode");
    }
    require(read_lossy_grid().enabled, "managed RG disabled");
    unlink(mode_path().fileSystemRepresentation);
    unlink(dist_path("fg-settings.conf").c_str());
    unlink(dist_path("panel.conf").c_str());
    rmdir((g_root + "/dist/crossover").c_str()); rmdir((g_root + "/dist").c_str());
    unlink((base + "/initializers-lite-lossy.bin").c_str()); unlink((base + "/import.json").c_str());
    rmdir(base.c_str()); rmdir((g_root + "/build").c_str()); rmdir(g_root.c_str());
    puts("panel settings passed"); return 0;
} catch (const std::exception &error) {
    fprintf(stderr, "panel settings test: %s\n", error.what()); return 1;
} } }

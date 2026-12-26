// FSR 4 panel: a small Dock application (dist/crossover/FSR4 Panel.app) that
// shows what the CrossOver hook is doing and sets its profile/RCAS sharpness. It is a
// separate process; the hook publishes dist/crossover/status.conf at 2 Hz and
// reloads dist/crossover/panel.conf (written here) when its mtime changes.
// Diagnostic captures use an atomic capture.request and capture-status.conf.
// The window is a non-activating floating panel, so clicking a control does
// not take focus away from the game.
//
//   FSR4 Panel [--root <repo>] [--snapshot <png>] [--make-icon <dir>]
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <algorithm>
#include <string>
#include <map>
#include <cmath>
#include <mach-o/dyld.h>
#include "../../src/common/fsr4_fg_settings.h"
#include "../../src/common/fsr4_display_settings.h"
#include "../../src/live/fsr4_live.h"

struct Status {
    bool ok = false, active = false;
    std::string reason, model, preset, version;
    int profile = 5;
    unsigned rw = 0, rh = 0, uw = 0, uh = 0;
    double frameMs = 0, t = 0;
    unsigned long long replaced = 0, stubs = 0;
};

static std::string g_root;
static bool g_managed = false;

// The panel ships as one binary without .lproj folders, so both texts sit side by side.
static bool panel_in_russian() {
    if (const char *forced = getenv("FSR4_PANEL_LANG")) return !strcmp(forced, "ru");
    return [NSLocale.preferredLanguages.firstObject hasPrefix:@"ru"];
}
static NSString *tr(NSString *english, NSString *russian) { return panel_in_russian() ? russian : english; }

// Managed bottles share the launcher's atomic preference, even in passthrough.
// These tags match the runtime profiles for the four FSR modes.
struct GlobalMode { int profile; const char *key; const char *title; };
// Local IDs. The hook only sees the names in panel.conf and override-mode.
static constexpr int kMetalFXV4 = -4, kMetalFXBBR = -5;
static constexpr GlobalMode globalModes[] = {
    {5, "lite", "FSR 4 Lite"}, {2, "full", "FSR 4 Full"}, {-1, "system", "Use system default"},
    {7, "liteRG", "FSR 4 Lite RG"}, {4, "fullRG", "FSR 4 Full RG"},
    {-3, "V3", "MetalFX V3"}, {kMetalFXV4, "V4", "MetalFX V4"}, {kMetalFXBBR, "BBR", "MetalFX BBR"}
};
static NSString *mode_path() { return [@(g_root.c_str()) stringByAppendingPathComponent:@"override-mode"]; }
static int global_profile() {
    NSString *value = [NSString stringWithContentsOfFile:mode_path() encoding:NSUTF8StringEncoding error:NULL];
    for (auto mode : globalModes) if ([value isEqualToString:@(mode.key)]) return mode.profile;
    return 2;
}
static bool set_global_profile(int profile) {
    for (auto mode : globalModes) if (profile == mode.profile)
        return [@(mode.key) writeToFile:mode_path() atomically:YES encoding:NSUTF8StringEncoding error:NULL];
    return false;
}
static void notify_launcher() {
    if (g_managed)
        [NSDistributedNotificationCenter.defaultCenter postNotificationName:@"org.fsr4mac.settingsChanged"
            object:nil userInfo:nil deliverImmediately:YES];
}
static std::string dist_path(const char *name) { return g_root + "/dist/crossover/" + name; }

static std::map<std::string, std::string> read_kv(const std::string &path, bool *opened = nullptr) {
    std::map<std::string, std::string> kv;
    FILE *f = fopen(path.c_str(), "r");
    if (opened) *opened = f != nullptr;
    if (!f) return kv;
    char *line = nullptr;
    size_t capacity = 0;
    while (getline(&line, &capacity, f) >= 0) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        std::string v(eq + 1);
        while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.pop_back();
        kv[line] = v;
    }
    free(line);
    fclose(f);
    return kv;
}

// IDs 0-6 retain the existing modes, 7/8 are FSR 4.1.2 Lite Lossy, negative IDs are MetalFX.
static int profile_from_name(const std::string &name, int fallback) {
    if (name == "exact" || name == "0") return 0;
    if (name == "lossy" || name == "1") return 1;
    if (name == "exact-fast" || name == "2") return 2;
    if (name == "lossy2" || name == "4") return 4;
    if (name == "int8-lite" || name == "lite" || name == "5") return 5;
    if (name == "int8-lite-pixfix" || name == "lite-pixfix" || name == "int8-lite-hair" || name == "lite-hair" || name == "6") return 6;
    if (name == "int8-lite-lossy" || name == "lite-lossy" || name == "7") return 7;
    if (name == "int8-lite-lossy-tiled" || name == "lite-lossy-tiled" || name == "8") return 8;
    if (name == "fsr4" || name == "3") return 3;
    if (name == "metalfx-v4") return kMetalFXV4;
    if (name == "metalfx-bbr") return kMetalFXBBR;
    return fallback;
}
static const char *profile_label(int profile) {
    return profile == 1 ? "lossy" : profile == 2 ? "exact-fast" : profile == 3 ? "fsr4"
         : profile == 4 ? "lossy2" : profile == 5 ? "int8-lite" : profile == 6 ? "int8-lite-pixfix"
         : profile == 7 ? "int8-lite-lossy" : profile == 8 ? "int8-lite-lossy-tiled"
         : profile == kMetalFXV4 ? "metalfx-v4" : profile == kMetalFXBBR ? "metalfx-bbr" : "exact";
}
// The old Lite (profile 1) is retired from the panel. Keep its saved ID
// readable for compatibility; Lite 2 (profile 4) is now displayed as Lossy.
// AMD 4.1.2 Lite (profile 5) uses its own INT8 architecture and weights.
// Profile 6 is the same model with the POST pixelization fix; the panel shows
// it as Lite plus the "Pixelization fix" checkbox. Tiled and FSR 4.0.2 remain
// readable as saved/CLI profiles, but are not in the panel's list.
// Lossy profiles are offered only with both pinned inputs, never by an
// environment override or a fallback to the ordinary Lite initializer.
static bool g_has_lossy2 = false, g_has_lite_lossy = false;
static const char *kLiteLossyInitializerSha256 = "899dc09a238930f67742165d0c8f741150cc3ec83780198588256aaec655d981";
static bool has_lite_lossy(const char *expectedHash = kLiteLossyInitializerSha256) {
    struct stat st = {};
    for (const char *name : {"initializers-lite-lossy.bin", "import.json"}) {
        const std::string path = g_root + "/build/fsr412_lossy/" + name;
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    }
    const std::string base = g_root + "/build/fsr412_lossy/";
    NSData *receiptData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(base + "import.json").c_str()]];
    if (!receiptData) return false;
    id receipt = [NSJSONSerialization JSONObjectWithData:receiptData options:0 error:nil];
    if (![receipt isKindOfClass:NSDictionary.class]
        || ![receipt[@"schema"] isEqual:@"fsr412_lite_lossy_import_v1"]
        || ![receipt[@"source_dll_sha256"] isEqual:@"5f17b595b5abd9fbe19178f21912a4046bbe560929383ef889a43f7109110a43"]) return false;
    id initializers = receipt[@"initializers"];
    if (![initializers isKindOfClass:NSDictionary.class]) return false;
    id expected = initializers[@"initializers-lite-lossy.bin"];
    if (![expected isKindOfClass:NSString.class] || [expected length] != CC_SHA256_DIGEST_LENGTH * 2) return false;
    NSData *weights = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(base + "initializers-lite-lossy.bin").c_str()]];
    if (!weights.length || weights.length > UINT32_MAX) return false;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(weights.bytes, (CC_LONG)weights.length, digest);
    NSMutableString *actual = [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
    for (unsigned char byte : digest) [actual appendFormat:@"%02x", byte];
    return [actual isEqualToString:expected] && expectedHash
        && [actual isEqualToString:[NSString stringWithUTF8String:expectedHash]];
}
static bool has_lossy2() {
    const char *env = getenv("FSR4_LOSSY2_WEIGHTS");
    const std::string path = env && *env ? std::string(env) : g_root + "/build/fsr411_lossy2/weights_lossy2.npz";
    struct stat st = {};
    return stat(path.c_str(), &st) == 0;
}
static bool lossy_grid_enabled();

// The modes a bottle's own panel offers, best FSR quality first, then MetalFX.
static int panel_modes(int *modes) {
    const bool rg = lossy_grid_enabled();
    int count = 0;
    modes[count++] = 2;
    if (rg || g_has_lossy2) modes[count++] = 4;
    modes[count++] = 5;
    if (rg || g_has_lite_lossy) modes[count++] = 7;
    modes[count++] = kMetalFXV4;
    modes[count++] = kMetalFXBBR;
    return count;
}
static bool offers_profile(int profile) {
    int modes[8];
    const int count = panel_modes(modes);
    if (profile == 6) profile = 5;
    return std::find(modes, modes + count, profile) != modes + count;
}
// Short names match FSR4Mac. The full ones include the model version.
static const char *mode_title(int profile, bool abbreviated = false) {
    switch (profile) {
        case 2: return abbreviated ? "FSR 4 Full" : "FSR 4.1.2 Full";
        case 3: return "FSR 4.0.2";
        case 4: return abbreviated ? "FSR 4 Lossy" : "FSR 4.1.2 Lossy";
        case 5: return abbreviated ? "FSR 4 Lite" : "FSR 4.1.2 Lite";
        case 6: return abbreviated ? "FSR 4 Lite" : "FSR 4.1.2 Lite + Pixelization fix";
        case 7: return abbreviated ? "FSR 4 Lite Lossy" : "FSR 4.1.2 Lite Lossy";
        case 8: return "Lite Lossy Tiled";
        case 1: return "Legacy Lossy";
        case kMetalFXV4: return "MetalFX V4";
        case kMetalFXBBR: return "MetalFX BBR";
        case -1: return "System MetalFX";
        case -3: return "MetalFX V3";
        default: return "Exact reference";
    }
}
// Unrelated controls must never replace a saved unavailable/retired profile.
static int profile_after_change(int savedProfile, int selected, bool modeChanged, bool fix) {
    const int profile = modeChanged && offers_profile(selected) ? selected : savedProfile;
    return profile == 5 || profile == 6 ? (fix ? 6 : 5) : profile;
}
static NSString *const kModeExplanation =
    @"Switch between upscalers. Render and output resolution stay unchanged. "
     "Switching may cause stutters or pauses. Try different modes and choose the best balance of "
     "image quality and performance for your game.";

static Status read_status() {
    Status s;
    auto kv = read_kv(dist_path("status.conf"));
    if (kv.empty()) return s;
    s.ok = true;
    s.active = atoi(kv["active"].c_str()) != 0;
    s.reason = kv["reason"]; s.model = kv["model"]; s.preset = kv["preset"];
    s.version = kv["fsr_version"];
    if (s.version.empty()) s.version = "4.0.2";
    s.profile = profile_from_name(kv["profile"], 5);
    s.rw = atoi(kv["rw"].c_str()); s.rh = atoi(kv["rh"].c_str());
    s.uw = atoi(kv["uw"].c_str()); s.uh = atoi(kv["uh"].c_str());
    s.frameMs = atof(kv["frame_ms"].c_str());
    s.t = atof(kv["t"].c_str());
    s.replaced = strtoull(kv["replaced"].c_str(), nullptr, 10);
    s.stubs = strtoull(kv["stubs"].c_str(), nullptr, 10);
    return s;
}

// Why the game still runs system MetalFX instead of the selected variant, or nil.
static NSString *metalfx_notice(const Status &st, int profile) {
    if (st.version != "metalfx" || st.reason.empty()) return nil;
    NSString *format = st.reason == "warming up"
        ? tr(@"Starting %s…", @"Запускаю %s…")
        : tr(@"%s did not start in this game", @"%s не запустился в этой игре");
    return [NSString stringWithFormat:format, mode_title(profile)];
}

static void read_settings(float &sharp, bool &rcas, int &profile, bool &pixelFix, float &strength,
                          int fallbackProfile = 5) {
    sharp = 0.4f; rcas = true; profile = fallbackProfile; pixelFix = false; strength = 0.5f;
    if (const char *value = getenv("FSR4_PROFILE")) profile = profile_from_name(value, profile);
    auto kv = read_kv(dist_path("panel.conf"));
    if (kv.count("sharpness")) sharp = (float)atof(kv["sharpness"].c_str());
    if (kv.count("rcas")) rcas = atoi(kv["rcas"].c_str()) != 0;
    profile = g_managed ? global_profile() : profile_from_name(kv["profile"], profile);
    // Remembered while another mode is selected; profile 6 implies it.
    if (kv.count("pixelization_fix")) pixelFix = atoi(kv["pixelization_fix"].c_str()) != 0;
    if (g_managed && profile == 5 && pixelFix) profile = 6;
    if (profile == 6) pixelFix = true;
    if (kv.count("pixelization_strength")) strength = (float)atof(kv["pixelization_strength"].c_str());
    if (!std::isfinite(strength)) strength = .5f;
    strength = strength < 0 ? 0 : strength > 1 ? 1 : strength;
    if (!std::isfinite(sharp)) sharp = .4f;
    if (sharp < 0) sharp = 0; if (sharp > 1) sharp = 1;
}

static bool read_new_look() {
    const int pin = fsr4_settings::environment_flag("FSR4_NEW_LOOK");
    if (pin >= 0) return pin == 1;
    auto kv = read_kv(dist_path("panel.conf"));
    return fsr4_settings::LossyGrid::read_digit(kv["new_look"].c_str(), "01", 1) == 1;
}

static fsr4_settings::LossyGrid read_lossy_grid() {
    const auto kv = read_kv(dist_path("panel.conf"));
    auto grid = fsr4_settings::LossyGrid::parameters_from_environment();
    for (const auto &entry : kv) grid.read(entry.first.c_str(), entry.second.c_str());
    const int pin = fsr4_settings::environment_flag("FSR4_LOSSY_GRID");
    grid.enabled = pin >= 0 ? pin == 1 : grid.enabled;
    if (g_managed) grid.enabled = true;
    return grid;
}

[[maybe_unused]] static void read_lossy_grid_settings(bool &enabled, float &gridDiv, float &filterWidth, int &frameSkip) {
    const auto grid = read_lossy_grid();
    enabled = grid.enabled;
    gridDiv = grid.gridDiv;
    filterWidth = grid.filterWidth;
    frameSkip = grid.frameSkip;
}

static bool lossy_grid_enabled() {
    return read_lossy_grid().enabled;
}

static float grid_from_segment(NSInteger index) {
    static const float kGrid[4] = {2.5f, 0.0f, 3.5f, 5.0f};
    return index >= 0 && index < 4 ? kGrid[index] : -1.0f;
}

static NSInteger segment_for_grid(float div) {
    if (div == 0.0f) return 1;
    if (fabsf(div - 2.5f) < 0.01f) return 0;
    if (fabsf(div - 3.5f) < 0.01f) return 2;
    if (fabsf(div - 5.0f) < 0.01f) return 3;
    return -1;
}

static int skip_from_menu_index(NSInteger index) {
    static const int kSkip[4] = {0, 4, 3, 2};
    return index >= 0 && index < 4 ? kSkip[index] : 0;
}

static NSInteger menu_index_for_skip(int skip) {
    return skip == 4 ? 1 : skip == 3 ? 2 : skip == 2 ? 3 : 0;
}

// Keep manual lossy_grid* overrides when already present in panel.conf,
// without writing implicit keys that would shadow bottle environment flags.
static bool write_settings(float sharp, bool rcas, int profile, bool pixelFix, float strength, int newLook = -1,
                           int lossyGrid = -1, float gridDiv = -1.f, float filterWidth = -1.f, int frameSkip = -1,
                           int fastHistory = -1, int skipRules = -1) {
    auto existing = read_kv(dist_path("panel.conf"));
    if (newLook < 0) newLook = fsr4_settings::LossyGrid::read_digit(existing["new_look"].c_str(), "01", 1);
    const std::string p = dist_path("panel.conf"), tmp = p + ".tmp." + std::to_string(getpid());
    FILE *f = fopen(tmp.c_str(), "w");
    if (!f) return false;
    bool ok = fprintf(f, "sharpness=%.3f\nrcas=%d\npixelization_fix=%d\npixelization_strength=%.3f\nnew_look=%d\n",
                      sharp, rcas ? 1 : 0, pixelFix ? 1 : 0, strength, newLook == 1 ? 1 : 0) > 0;
    if (!g_managed) ok = ok && fprintf(f, "profile=%s\n", profile_label(profile)) > 0;
    // Round-trip untouched keys verbatim, including custom precision. Do not
    // persist an environment pin or create Auto keys when only the checkbox moved.
    auto keep = [&](const char *key) {
        auto it = existing.find(key);
        return it == existing.end() || fprintf(f, "%s=%s\n", key, it->second.c_str()) > 0;
    };
    ok = ok && (lossyGrid < 0 ? keep("lossy_grid") : fprintf(f, "lossy_grid=%d\n", lossyGrid == 1) > 0);
    ok = ok && (gridDiv == -1.f ? keep("lossy_grid_div") : fprintf(f, "lossy_grid_div=%.3f\n",
        fsr4_settings::LossyGrid::in_range_or_auto(gridDiv, 2.25f, 5.f)) > 0);
    ok = ok && (filterWidth == -1.f ? keep("lossy_filter_width") : fprintf(f, "lossy_filter_width=%.3f\n",
        fsr4_settings::LossyGrid::in_range_or_auto(filterWidth, 1.f, 1.6f)) > 0);
    ok = ok && (frameSkip == -1 ? keep("lossy_frame_skip") : fprintf(f, "lossy_frame_skip=%d\n",
        frameSkip >= 2 && frameSkip <= 4 ? frameSkip : 0) > 0);
    ok = ok && (fastHistory < 0 ? keep("lossy_fast_history") : fprintf(f, "lossy_fast_history=%d\n",
        fastHistory == 1) > 0);
    ok = ok && (skipRules < 0 ? keep("lossy_skip_rules") : fprintf(f, "lossy_skip_rules=%d\n",
        skipRules >= 0 && skipRules <= 2 ? skipRules : 0) > 0);
    if (fclose(f) != 0) ok = false;
    if (!ok || rename(tmp.c_str(), p.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

static NSString *frame_generation_warning() {
    return tr(@"! Experimental feature. ANR may cause artifacts and judder.",
              @"Экспериментально: возможны артефакты и рывки.");
}
static fsr4_fg::Mode read_frame_generation() {
    fsr4_fg::Mode mode = fsr4_fg::Mode::MetalFX;
    auto status = read_kv(dist_path("fg-status.conf"));
    if (!fsr4_fg::parse_mode(status["selected_mode"], mode) && atoi(status["active"].c_str()))
        mode = fsr4_fg::Mode::ANR;
    if (const char *env = getenv("FSR4_FG")) fsr4_fg::parse_mode(env, mode);
    auto path = fsr4_fg::settings_path(g_root.c_str(), getenv("FSR4_FG_SETTINGS"));
    if (!path.empty()) {
        auto saved = fsr4_fg::read_settings(path);
        if (saved.valid) mode = saved.mode;
    }
    return mode;
}
static bool write_frame_generation(fsr4_fg::Mode mode) {
    auto path = fsr4_fg::settings_path(g_root.c_str(), getenv("FSR4_FG_SETTINGS"));
    return !path.empty() && fsr4_fg::write_settings(path, mode);
}

static double panel_display_refresh_hz() {
    NSScreen *screen = NSScreen.mainScreen ?: NSScreen.screens.firstObject;
    if (screen && [screen respondsToSelector:@selector(maximumFramesPerSecond)]) {
        const NSInteger maxFps = screen.maximumFramesPerSecond;
        if (maxFps >= 30 && maxFps <= 480) return (double)maxFps;
    }
    return 60.0;
}

static fsr4_display::Settings read_display_settings() {
    fsr4_display::Settings s;
    if (const char *e = getenv("FSR4_VSYNC")) fsr4_display::parse_vsync(e, s.vsync);
    if (const char *e = getenv("FSR4_FPS_LIMIT")) fsr4_display::parse_fps_limit(e, s.fpsLimit);
    if (const char *e = getenv("FSR4_ANISO")) fsr4_display::parse_anisotropy(e, s.anisotropy);
    auto path = fsr4_display::settings_path(g_root.c_str(), getenv("FSR4_DISPLAY_SETTINGS"));
    if (!path.empty()) {
        auto saved = fsr4_display::read_settings(path);
        if (saved.valid) return saved;
    }
    return s;
}

static bool write_display_settings(fsr4_display::VSyncMode vsync, int fpsLimit, int anisotropy) {
    auto path = fsr4_display::settings_path(g_root.c_str(), getenv("FSR4_DISPLAY_SETTINGS"));
    return !path.empty() && fsr4_display::write_settings(path, vsync, fpsLimit, anisotropy);
}

static NSInteger fps_segment_for_limit(int fps) {
    if (fps == fsr4_display::kFpsOff) return 0;
    if (fps == fsr4_display::kFpsAutoVrr) return 1;
    if (fps == 60) return 2;
    if (fps == 90) return 3;
    if (fps == 120) return 4;
    return -1;
}

static int fps_limit_for_segment(NSInteger seg) {
    switch (seg) {
        case 1: return fsr4_display::kFpsAutoVrr;
        case 2: return 60;
        case 3: return 90;
        case 4: return 120;
        default: return fsr4_display::kFpsOff;
    }
}

static NSString *capture_status_stamp() {
    struct stat st = {};
    if (stat(dist_path("capture-status.conf").c_str(), &st) != 0) return @"";
    return [NSString stringWithFormat:@"%llu:%llu:%lld:%ld:%lld",
            (unsigned long long)st.st_dev, (unsigned long long)st.st_ino,
            (long long)st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec, (long long)st.st_size];
}

static bool write_capture_request(NSString **reason) {
    NSData *request = [@"frames=8\ndelay_ms=1500\n" dataUsingEncoding:NSUTF8StringEncoding];
    NSString *path = [NSString stringWithUTF8String:dist_path("capture.request").c_str()];
    NSError *error = nil;
    if ([request writeToFile:path options:NSDataWritingAtomic error:&error]) return true;
    if (reason) *reason = error.localizedDescription;
    return false;
}

@interface PanelApp : NSObject <NSApplicationDelegate>
@property(nonatomic, strong) NSPanel *panel;
@property(nonatomic, strong) NSStackView *stack, *details;
@property(nonatomic, strong) NSMutableArray<NSStackView *> *rows;
@property(nonatomic, strong) NSButton *disclosure;
@property(nonatomic) BOOL expanded;
@property(nonatomic, strong) NSTextField *headline, *fpsValue, *fpsUnit, *fpsDetail;
@property(nonatomic, strong) NSTextField *status, *res, *sharpVal, *fixVal, *fgStatus, *fgWarning;
@property(nonatomic, strong) NSTextField *displayStatus, *vrrHint;
@property(nonatomic, strong) NSSegmentedControl *frameGeneration, *vsyncControl, *fpsLimitControl;
@property(nonatomic, strong) NSButton *aniso16;
@property(nonatomic, strong) NSString *fgSettingsError, *displaySettingsError;
@property(nonatomic) int savedFpsLimit;
@property(nonatomic) double measuredFps;
@property(nonatomic, strong) NSSlider *slider, *fixStrength;
@property(nonatomic, strong) NSButton *rcas, *pixelFix;
@property(nonatomic, strong, getter=experimentalLook) NSButton *newLook;
@property(nonatomic, strong) NSButton *lossyGrid, *fastHistory;
@property(nonatomic, strong) NSSegmentedControl *gridPreset, *frameSkip, *skipRules;
@property(nonatomic, strong) NSPopUpButton *modePicker;
@property(nonatomic, strong) NSMutableSet<NSNumber *> *availableMetalFX;
@property(nonatomic, strong) NSString *modeListContents;
@property(nonatomic, strong) NSTextField *profileHint;
@property(nonatomic, strong) NSString *modeDescription;
@property(nonatomic) int savedProfile;
@property(nonatomic, strong) NSString *settingsError;
@property(nonatomic, strong) NSButton *captureButton;
@property(nonatomic, strong) NSTextField *captureMessage;
@property(nonatomic, strong) NSString *captureStatusBaseline, *captureRequestError;
@property(nonatomic) BOOL awaitingCaptureStatus;
@property(nonatomic, strong) NSTimer *timer;
@end

@implementation PanelApp

static const CGFloat kPanelWidth = 344, kPanelMargin = 16, kLabelWidth = 108;
static const CGFloat kRowWidth = kPanelWidth - 2 * kPanelMargin;

static NSTextField *label(NSString *text, CGFloat size, NSColor *color) {
    NSTextField *field = [NSTextField labelWithString:text];
    field.font = [NSFont systemFontOfSize:size];
    field.textColor = color;
    field.lineBreakMode = NSLineBreakByTruncatingTail;
    [field setContentCompressionResistancePriority:NSLayoutPriorityDefaultLow
                                    forOrientation:NSLayoutConstraintOrientationHorizontal];
    return field;
}

static NSTextField *note() {
    NSTextField *field = [NSTextField wrappingLabelWithString:@""];
    field.font = [NSFont systemFontOfSize:11];
    field.textColor = NSColor.secondaryLabelColor;
    field.selectable = NO;
    field.preferredMaxLayoutWidth = kRowWidth;
    return field;
}

static NSSegmentedControl *segments(NSArray<NSString *> *titles, id target, SEL action, NSString *name, NSString *tip) {
    NSSegmentedControl *control = [NSSegmentedControl segmentedControlWithLabels:titles
        trackingMode:NSSegmentSwitchTrackingSelectOne target:target action:action];
    control.controlSize = NSControlSizeSmall;
    control.font = [NSFont systemFontOfSize:NSFont.smallSystemFontSize];
    [control setContentCompressionResistancePriority:NSLayoutPriorityDefaultLow
                                      forOrientation:NSLayoutConstraintOrientationHorizontal];
    control.segmentDistribution = NSSegmentDistributionFillEqually;
    control.accessibilityLabel = name;
    control.toolTip = tip;
    return control;
}

static NSButton *checkbox(NSString *title, id target, SEL action, NSString *tip) {
    NSButton *button = [NSButton checkboxWithTitle:title target:target action:action];
    button.font = [NSFont systemFontOfSize:12];
    button.toolTip = tip;
    return button;
}

static NSSlider *slider(double value, id target, SEL action, NSString *name) {
    NSSlider *control = [NSSlider sliderWithValue:value minValue:0 maxValue:1 target:target action:action];
    control.controlSize = NSControlSizeSmall;
    control.continuous = YES;
    control.accessibilityLabel = name;
    return control;
}

// Rows collapse when nothing useful is left in them, so the window only takes the space it needs.
- (NSStackView *)addRow:(NSArray<NSView *> *)views to:(NSStackView *)parent {
    NSStackView *row = [NSStackView stackViewWithViews:views];
    row.orientation = NSUserInterfaceLayoutOrientationHorizontal;
    row.alignment = NSLayoutAttributeCenterY;
    row.spacing = 8;
    row.detachesHiddenViews = YES;
    [parent addArrangedSubview:row];
    [row.widthAnchor constraintEqualToConstant:kRowWidth].active = YES;
    [self.rows addObject:row];
    return row;
}

- (NSStackView *)addSetting:(NSString *)title control:(NSView *)control trailing:(NSView *)trailing to:(NSStackView *)parent {
    NSTextField *name = label(title, 12, NSColor.labelColor);
    name.identifier = @"caption";
    [name.widthAnchor constraintEqualToConstant:kLabelWidth].active = YES;
    // Every control ends at the same right edge.
    if (!trailing) [control.widthAnchor constraintEqualToConstant:kRowWidth - kLabelWidth - 8].active = YES;
    return [self addRow:trailing ? @[name, control, trailing] : @[name, control] to:parent];
}

- (void)addChecks:(NSArray<NSView *> *)checks {
    [self addRow:checks to:self.details].distribution = NSStackViewDistributionFillEqually;
}

static NSStackView *column(CGFloat spacing) {
    NSStackView *stack = [NSStackView new];
    stack.orientation = NSUserInterfaceLayoutOrientationVertical;
    stack.alignment = NSLayoutAttributeLeading;
    stack.spacing = spacing;
    stack.detachesHiddenViews = YES;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    return stack;
}

- (void)build {
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskUtilityWindow
                     | NSWindowStyleMaskNonactivatingPanel | NSWindowStyleMaskFullSizeContentView;
    NSPanel *p = [[NSPanel alloc] initWithContentRect:NSMakeRect(40, 400, kPanelWidth, 260)
                                            styleMask:style backing:NSBackingStoreBuffered defer:NO];
    p.title = @"FSR 4";
    p.titlebarAppearsTransparent = YES;
    [p standardWindowButton:NSWindowMiniaturizeButton].hidden = YES;
    [p standardWindowButton:NSWindowZoomButton].hidden = YES;
    p.movableByWindowBackground = YES;
    // The panel floats over games of any brightness, so it stays dark.
    p.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    p.level = NSStatusWindowLevel;
    p.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
                         | NSWindowCollectionBehaviorStationary;
    p.hidesOnDeactivate = NO;
    p.floatingPanel = YES;
    p.becomesKeyOnlyIfNeeded = YES;
    p.releasedWhenClosed = NO;
    p.frameAutosaveName = @"FSR4Panel";
    self.panel = p;
    self.rows = [NSMutableArray array];
    self.stack = column(12);
    self.details = column(9);

    [self buildBackground];
    [self buildReadout];
    [self buildMainSettings];
    [self buildDetails];
    // Ignore the result of a recording made before this launch.
    self.captureStatusBaseline = capture_status_stamp();
    self.awaitingCaptureStatus = YES;
    self.expanded = [NSUserDefaults.standardUserDefaults boolForKey:@"FSR4PanelExpanded"];

    [self refresh];
    [p orderFrontRegardless];
    self.timer = [NSTimer scheduledTimerWithTimeInterval:0.5 target:self selector:@selector(tick) userInfo:nil repeats:YES];
    [[NSRunLoop mainRunLoop] addTimer:self.timer forMode:NSRunLoopCommonModes];
}

- (void)buildBackground {
    NSView *content = self.panel.contentView;
    NSView *background;
    if (@available(macOS 26.0, *)) {
        NSGlassEffectView *glass = [NSGlassEffectView new];
        glass.cornerRadius = 18;
        // Glass drops its tint in inactive windows, and this panel is never the active one.
        // A separate dark layer keeps the text readable over a bright game.
        NSView *shade = [NSView new];
        shade.wantsLayer = YES;
        shade.layer.backgroundColor = [NSColor colorWithWhite:0.05 alpha:0.5].CGColor;
        shade.layer.cornerRadius = glass.cornerRadius;
        shade.layer.cornerCurve = kCACornerCurveContinuous;
        glass.contentView = shade;
        background = glass;
        self.panel.opaque = NO;
        self.panel.backgroundColor = NSColor.clearColor;
    } else {
        NSVisualEffectView *blur = [NSVisualEffectView new];
        blur.material = NSVisualEffectMaterialHUDWindow;
        blur.state = NSVisualEffectStateActive;
        background = blur;
    }
    background.frame = content.bounds;
    background.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [content addSubview:background];
    [content addSubview:self.stack];
    [NSLayoutConstraint activateConstraints:@[
        [self.stack.leadingAnchor constraintEqualToAnchor:content.leadingAnchor constant:kPanelMargin],
        [self.stack.topAnchor constraintEqualToAnchor:content.topAnchor constant:32],
        [self.stack.widthAnchor constraintEqualToConstant:kRowWidth]
    ]];
}

- (void)buildReadout {
    self.headline = label(@"", 13, NSColor.secondaryLabelColor);
    [self addRow:@[self.headline] to:self.stack];
    self.fpsValue = label(@"", 30, NSColor.labelColor);
    self.fpsValue.font = [NSFont monospacedDigitSystemFontOfSize:30 weight:NSFontWeightMedium];
    self.fpsUnit = label(@"FPS", 12, NSColor.secondaryLabelColor);
    self.fpsDetail = label(@"", 11, NSColor.secondaryLabelColor);
    self.fpsDetail.maximumNumberOfLines = 2;
    self.fpsDetail.alignment = NSTextAlignmentRight;
    [self.fpsDetail setContentHuggingPriority:1 forOrientation:NSLayoutConstraintOrientationHorizontal];
    for (NSTextField *field in @[self.fpsValue, self.fpsUnit])
        [field setContentHuggingPriority:NSLayoutPriorityRequired forOrientation:NSLayoutConstraintOrientationHorizontal];
    NSStackView *row = [self addRow:@[self.fpsValue, self.fpsUnit, self.fpsDetail] to:self.stack];
    row.spacing = 5;
}

- (void)buildMainSettings {
    float sharp, strength; bool rc, fix; int profile;
    read_settings(sharp, rc, profile, fix, strength);
    NSString *upscaler = tr(@"Upscaler", @"Апскейлер");
    g_has_lossy2 = has_lossy2();
    g_has_lite_lossy = has_lite_lossy();
    self.savedProfile = profile;
    [self buildModePicker:upscaler];

    self.frameGeneration = segments(@[@"MetalFX", @"ANR 2×", @"ANR 3×"], self, @selector(frameGenerationChanged:),
        tr(@"Frame generation", @"Генерация кадров"),
        tr(@"MetalFX: Apple's original method, no ANR GPU work. ANR 2x/3x: experimental V.B20 neural generator "
           @"(3x inserts two frames per real frame). DLSS FG must be enabled in-game.",
           @"MetalFX: обычный способ от Apple. ANR 2×/3×: экспериментальная нейросеть, 3× вставляет два кадра между настоящими. "
           @"В игре должна быть включена генерация кадров DLSS."));
    [self addSetting:tr(@"Frame generation", @"Генерация кадров") control:self.frameGeneration trailing:nil to:self.stack];
    self.fgWarning = note();
    self.fgWarning.accessibilityLabel = tr(@"Frame generation warning", @"Предупреждение о генерации кадров");
    [self addRow:@[self.fgWarning] to:self.stack];

    self.slider = slider(sharp, self, @selector(changed:), tr(@"Sharpness", @"Резкость"));
    self.sharpVal = label(@"", 12, NSColor.secondaryLabelColor);
    self.sharpVal.font = [NSFont monospacedDigitSystemFontOfSize:12 weight:NSFontWeightRegular];
    self.sharpVal.alignment = NSTextAlignmentRight;
    [self.sharpVal.widthAnchor constraintEqualToConstant:30].active = YES;
    [self addSetting:tr(@"Sharpness", @"Резкость") control:self.slider trailing:self.sharpVal to:self.stack];

    [self.stack addArrangedSubview:self.details];
    self.disclosure = [NSButton buttonWithTitle:@"" target:self action:@selector(toggleDetails:)];
    self.disclosure.bordered = NO;
    self.disclosure.font = [NSFont systemFontOfSize:12];
    self.disclosure.contentTintColor = NSColor.secondaryLabelColor;
    self.disclosure.imagePosition = NSImageTrailing;
    // A borderless button pads its title by 4 pt. Pull it back to line up with the labels.
    NSView *footer = [NSView new];
    self.disclosure.translatesAutoresizingMaskIntoConstraints = NO;
    [footer addSubview:self.disclosure];
    [NSLayoutConstraint activateConstraints:@[
        [self.disclosure.leadingAnchor constraintEqualToAnchor:footer.leadingAnchor constant:-4],
        [self.disclosure.trailingAnchor constraintLessThanOrEqualToAnchor:footer.trailingAnchor],
        [self.disclosure.topAnchor constraintEqualToAnchor:footer.topAnchor],
        [self.disclosure.bottomAnchor constraintEqualToAnchor:footer.bottomAnchor],
    ]];
    [self.stack addArrangedSubview:footer];
}

- (void)buildModePicker:(NSString *)title {
    self.modePicker = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    self.modePicker.controlSize = NSControlSizeSmall;
    self.modePicker.font = [NSFont systemFontOfSize:NSFont.smallSystemFontSize];
    self.modePicker.target = self;
    self.modePicker.action = @selector(changed:);
    self.modePicker.autoenablesItems = NO;
    self.modePicker.accessibilityLabel = title;
    [self.modePicker setContentCompressionResistancePriority:NSLayoutPriorityDefaultLow
                                              forOrientation:NSLayoutConstraintOrientationHorizontal];
    self.availableMetalFX = [NSMutableSet set];
    [self refreshModeList];
    for (auto mode : globalModes)
        if (mode.profile < -1 && [self.modePicker indexOfItemWithTag:mode.profile] >= 0) [self checkMetalFX:mode];
    [self addSetting:title control:self.modePicker trailing:nil to:self.stack];
}

// Private MetalFX variants differ between macOS versions and chips. Use the
// launcher's isolated check, off the main thread.
- (void)checkMetalFX:(GlobalMode)mode {
    NSString *variant = @(mode.key);
    const int profile = mode.profile;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        NSTask *probe = [NSTask new];
        probe.executableURL = [NSBundle.mainBundle.bundleURL URLByAppendingPathComponent:@"Contents/Helpers/TemporalProbe"];
        probe.arguments = @[variant];
        probe.standardOutput = NSFileHandle.fileHandleWithNullDevice;
        if (![probe launchAndReturnError:NULL]) return;
        [probe waitUntilExit];
        if (probe.terminationStatus != 0) return;
        dispatch_async(dispatch_get_main_queue(), ^{
            [self.availableMetalFX addObject:@(profile)];
            [self.modePicker.menu itemWithTag:profile].enabled = YES;
        });
    });
}

- (void)addMode:(int)profile title:(NSString *)title {
    [self.modePicker.menu addItemWithTitle:title action:nil keyEquivalent:@""];
    NSMenuItem *item = self.modePicker.lastItem;
    item.tag = profile;
    item.enabled = profile >= -1 || [self.availableMetalFX containsObject:@(profile)];
}

// Rebuild the list only when its contents change, so an open menu stays intact.
- (void)refreshModeList {
    if (g_managed) {
        if (self.modePicker.numberOfItems) return;
        for (auto mode : globalModes)
            [self addMode:mode.profile title:mode.profile == -1 ? tr(@(mode.title), @"Системный MetalFX") : @(mode.title)];
        return;
    }
    const bool beta = lossy_grid_enabled();
    const bool listed = offers_profile(self.savedProfile);
    int modes[8];
    const int count = panel_modes(modes);
    NSString *contents = [NSString stringWithFormat:@"%d %d %d", beta, count, listed ? 0 : self.savedProfile];
    if ([contents isEqual:self.modeListContents]) return;
    self.modeListContents = contents;
    [self.modePicker removeAllItems];
    if (!listed) {
        // Show a saved mode that the list no longer offers, without letting anyone pick it again.
        [self addMode:self.savedProfile title:@(mode_title(self.savedProfile))];
        self.modePicker.lastItem.enabled = NO;
        [self.modePicker.menu addItem:NSMenuItem.separatorItem];
    }
    for (int i = 0; i < count; ++i) {
        if (modes[i] == kMetalFXV4) [self.modePicker.menu addItem:NSMenuItem.separatorItem];
        const bool usesBeta = beta && (modes[i] == 4 || modes[i] == 7);
        [self addMode:modes[i] title:[@(mode_title(modes[i], true)) stringByAppendingString:usesBeta ? @" · Beta" : @""]];
    }
}

- (void)buildDetails {
    float sharp, strength; bool rc, fix; int profile;
    read_settings(sharp, rc, profile, fix, strength);
    NSStackView *box = self.details;
    SEL changed = @selector(changed:), display = @selector(displaySettingsChanged:);

    self.vsyncControl = segments(panel_in_russian() ? @[@"Игра", @"Вкл", @"Выкл"] : @[@"Game", @"On", @"Off"], self, display, @"VSync",
        tr(@"On enables macOS VSync (and ProMotion / FreeSync VRR) even when DLSS FG disables VSync in-game. Off uncaps FPS.",
           @"«Вкл» включает VSync, даже если его отключает генерация кадров DLSS. «Выкл» снимает ограничение FPS."));
    [self addSetting:@"VSync" control:self.vsyncControl trailing:nil to:box];
    self.fpsLimitControl = segments(@[tr(@"Off", @"Нет"), tr(@"Auto", @"Авто"), @"60", @"90", @"120"], self, display,
        tr(@"FPS limit", @"Лимит FPS"),
        tr(@"Auto caps FPS just below your display refresh rate (116 on 120 Hz ProMotion, 58 on 60 Hz) and turns on VSync "
           @"for smooth tear-free frames with low lag.",
           @"«Авто» держит FPS чуть ниже частоты экрана (116 на 120 Гц, 58 на 60 Гц) и включает VSync: плавно и без разрывов."));
    [self addSetting:tr(@"FPS limit", @"Лимит FPS") control:self.fpsLimitControl trailing:nil to:box];
    self.vrrHint = note();
    self.vrrHint.accessibilityLabel = tr(@"Display sync hint", @"Подсказка о синхронизации");
    [self addRow:@[self.vrrHint] to:box];

    self.rcas = checkbox(@"RCAS", self, changed, tr(@"FSR sharpening pass. Off ignores the sharpness slider.",
                                                    @"Повышение резкости FSR. Без него ползунок резкости не работает."));
    self.rcas.state = rc ? NSControlStateValueOn : NSControlStateValueOff;
    self.aniso16 = checkbox(tr(@"16× anisotropic", @"Анизотропия 16×"), self, display,
        tr(@"Sharper distant floors and roads. Applies to newly created samplers (or after restart).",
           @"Чётче пол и дороги вдалеке. Действует на новые текстуры или после перезапуска игры."));
    [self addChecks:@[self.rcas, self.aniso16]];

    self.lossyGrid = checkbox(tr(@"Fast Beta mode", @"Fast Beta"), self, changed, nil);
    self.newLook = checkbox(tr(@"Preserve fine details", @"Мелкие детали"), self, changed, nil);
    self.fastHistory = checkbox(tr(@"Lower VRAM (10-bit)", @"Меньше памяти"), self, changed,
        tr(@"Recommended default: uses half the memory for frame history and runs a bit faster. "
           @"Uncheck only if you notice subtle color banding in dark scenes.",
           @"Рекомендуется: история кадров занимает вдвое меньше памяти. Выключайте, только если в темноте видны полосы."));
    [self addChecks:@[self.lossyGrid, self.newLook, self.fastHistory]];

    self.gridPreset = segments(panel_in_russian() ? @[@"Чётко", @"Авто", @"Быстро", @"Макс"] : @[@"Fine", @"Auto", @"Fast", @"Max"],
        self, changed, tr(@"Beta network grid", @"Сетка Fast Beta"),
        tr(@"How fine the neural grid is: Fine /2.5, Auto /2.75 at 1080p Lite and /3 elsewhere, Fast /3.5, Max /5. Coarser is faster and softer.",
           @"Насколько мелкая сетка у нейросети: /2.5, авто, /3.5, /5. Чем крупнее, тем быстрее и мягче картинка."));
    self.gridPreset.segmentDistribution = NSSegmentDistributionFillProportionally;
    [self addSetting:tr(@"Beta grid", @"Сетка") control:self.gridPreset trailing:nil to:box];
    self.frameSkip = segments(@[tr(@"Off", @"Нет"), @"1/4", @"1/3", @"1/2"], self, changed, tr(@"Frame skip", @"Пропуск кадров"),
        tr(@"Skips neural upscaling on some frames for extra FPS. 1/4 = subtle boost, 1/2 = maximum FPS.",
           @"На части кадров нейросеть не запускается, и FPS растёт. 1/4 почти незаметно, 1/2 даёт больше всего FPS."));
    [self addSetting:tr(@"Frame skip", @"Пропуск кадров") control:self.frameSkip trailing:nil to:box];
    self.skipRules = segments(panel_in_russian() ? @[@"Авто", @"Чище", @"Быстрее"] : @[@"Auto", @"High", @"Fast"], self, changed,
        tr(@"Skipped-frame quality", @"Очистка пропущенных кадров"),
        tr(@"Cleanup on skipped frames. Auto picks High on M5 and Fast on M1-M4.",
           @"Убирает шлейфы и искры на пропущенных кадрах. «Авто» выбирает «Чище» на M5 и «Быстрее» на M1-M4."));
    [self addSetting:tr(@"Skip quality", @"Очистка") control:self.skipRules trailing:nil to:box];

    self.pixelFix = checkbox(tr(@"Pixelization fix", @"Без пикселей"), self, changed,
        tr(@"Smooths blocky hair and thin edges in FSR 4.1.2 Lite. Turning it on or off resets history.",
           @"Сглаживает «кубики» на волосах и тонких краях в FSR 4.1.2 Lite."));
    self.pixelFix.state = fix ? NSControlStateValueOn : NSControlStateValueOff;
    [self.pixelFix.widthAnchor constraintEqualToConstant:kLabelWidth].active = YES;
    // Strength applies on the next frame; no shader rebuild or history reset.
    self.fixStrength = slider(strength, self, changed, tr(@"Pixelization fix strength", @"Сила сглаживания"));
    self.fixVal = label(@"", 12, NSColor.secondaryLabelColor);
    self.fixVal.alignment = NSTextAlignmentRight;
    [self.fixVal.widthAnchor constraintEqualToConstant:30].active = YES;
    [self addRow:@[self.pixelFix, self.fixStrength, self.fixVal] to:box];

    self.profileHint = note();
    [self addRow:@[self.profileHint] to:box];
    self.status = label(@"", 11, NSColor.secondaryLabelColor);
    self.res = label(@"", 11, NSColor.secondaryLabelColor);
    self.fgStatus = label(@"", 11, NSColor.secondaryLabelColor);
    self.displayStatus = label(@"", 11, NSColor.secondaryLabelColor);
    NSStackView *previous = nil;
    for (NSTextField *line in @[self.status, self.res, self.fgStatus, self.displayStatus]) {
        if (previous) [box setCustomSpacing:3 afterView:previous];
        previous = [self addRow:@[line] to:box];
    }

    self.captureButton = [NSButton buttonWithTitle:tr(@"Record diagnostics", @"Записать диагностику")
        target:self action:@selector(requestCapture:)];
    self.captureButton.controlSize = NSControlSizeSmall;
    self.captureButton.font = [NSFont systemFontOfSize:NSFont.smallSystemFontSize];
    self.captureButton.toolTip = tr(@"Record 8 frames 1.5 seconds after clicking.", @"Записывает 8 кадров через 1,5 секунды после нажатия.");
    [self addRow:@[self.captureButton] to:box];
    self.captureMessage = note();
    self.captureMessage.maximumNumberOfLines = 3;
    self.captureMessage.accessibilityLabel = tr(@"Diagnostics recording status", @"Состояние записи диагностики");
    [self addRow:@[self.captureMessage] to:box];
}

- (void)setExpanded:(BOOL)expanded {
    _expanded = expanded;
    self.details.hidden = !expanded;
    self.disclosure.title = expanded ? tr(@"Fewer settings ", @"Свернуть ") : tr(@"All settings ", @"Все настройки ");
    self.disclosure.image = [NSImage imageWithSystemSymbolName:expanded ? @"chevron.up" : @"chevron.down" accessibilityDescription:nil];
}

- (void)toggleDetails:(id)sender {
    self.expanded = !self.expanded;
    [NSUserDefaults.standardUserDefaults setBool:self.expanded forKey:@"FSR4PanelExpanded"];
    [self refresh];
}

// Hide empty rows, then resize the window from its top edge.
- (void)fitWindow {
    for (NSStackView *row in self.rows) {
        BOOL empty = YES;
        for (NSView *view in row.arrangedSubviews) {
            const bool blank = [view isKindOfClass:NSTextField.class] && !((NSTextField *)view).stringValue.length;
            if (!view.hidden && !blank && ![view.identifier isEqual:@"caption"]) empty = NO;
        }
        row.hidden = empty;
    }
    [self.stack layoutSubtreeIfNeeded];
    const CGFloat height = ceil(self.stack.fittingSize.height) + 32 + 14;
    NSRect frame = self.panel.frame;
    if (fabs(frame.size.height - height) < 0.5 && fabs(frame.size.width - kPanelWidth) < 0.5) return;
    frame.origin.y = NSMaxY(frame) - height;
    frame.size = NSMakeSize(kPanelWidth, height);
    const NSRect screen = self.panel.screen.visibleFrame;
    if (self.panel.screen && frame.origin.y < NSMinY(screen)) frame.origin.y = NSMinY(screen);
    [self.panel setFrame:frame display:YES];
}

- (void)changed:(id)sender {
    if (g_managed && sender == self.modePicker) {
        self.settingsError = set_global_profile((int)self.modePicker.selectedTag) ? nil : tr(@"Could not save the global upscaler.", @"Не удалось сохранить апскейлер.");
        if (!self.settingsError) notify_launcher();
        [self refresh];
        return;
    }
    const bool fix = self.pixelFix.state == NSControlStateValueOn;
    const int profile = profile_after_change(self.savedProfile, (int)self.modePicker.selectedTag,
                                              sender == self.modePicker, fix);
    const int newLook = sender == self.newLook ? (self.newLook.state == NSControlStateValueOn) : -1;
    const int lossyGrid = sender == self.lossyGrid ? (self.lossyGrid.state == NSControlStateValueOn) : -1;
    const float gridDiv = sender == self.gridPreset ? grid_from_segment(self.gridPreset.selectedSegment) : -1.f;
    const int frameSkip = sender == self.frameSkip ? skip_from_menu_index(self.frameSkip.selectedSegment) : -1;
    const int fastHistory = sender == self.fastHistory ? (self.fastHistory.state == NSControlStateValueOn) : -1;
    const int skipRules = sender == self.skipRules ? (int)self.skipRules.selectedSegment : -1;
    const bool saved = write_settings((float)self.slider.doubleValue, self.rcas.state == NSControlStateValueOn,
                                     profile, fix, (float)self.fixStrength.doubleValue, newLook, lossyGrid,
                                     gridDiv, -1.f, frameSkip, fastHistory, skipRules);
    self.settingsError = saved ? nil : tr(@"Could not save panel settings.", @"Не удалось сохранить настройки.");
    [self refresh];
}

- (void)frameGenerationChanged:(id)sender {
    const NSInteger selected = self.frameGeneration.selectedSegment;
    if (selected < 0 || selected > 2) return;
    const auto mode = selected == 2 ? fsr4_fg::Mode::ANR3x
                    : selected == 1 ? fsr4_fg::Mode::ANR
                                    : fsr4_fg::Mode::MetalFX;
    self.fgSettingsError = write_frame_generation(mode) ? nil : tr(@"! Could not save the frame generation mode.", @"Не удалось сохранить генерацию кадров.");
    if (!self.fgSettingsError) notify_launcher();
    [self refresh];
}

- (void)displaySettingsChanged:(id)sender {
    auto cur = read_display_settings();
    if (sender == self.vsyncControl) {
        const NSInteger seg = self.vsyncControl.selectedSegment;
        cur.vsync = seg == 1 ? fsr4_display::VSyncMode::ForceOn
                  : seg == 2 ? fsr4_display::VSyncMode::ForceOff
                             : fsr4_display::VSyncMode::Game;
    } else if (sender == self.fpsLimitControl) {
        cur.fpsLimit = fps_limit_for_segment(self.fpsLimitControl.selectedSegment);
    } else if (sender == self.aniso16) {
        cur.anisotropy = self.aniso16.state == NSControlStateValueOn ? 16 : 0;
    }
    self.displaySettingsError = write_display_settings(cur.vsync, cur.fpsLimit, cur.anisotropy)
        ? nil : tr(@"Could not save display settings.", @"Не удалось сохранить настройки экрана.");
    [self refresh];
}

- (void)refreshDisplay {
    const auto s = read_display_settings();
    self.savedFpsLimit = s.fpsLimit;
    const bool editable = !fsr4_display::settings_path(g_root.c_str(), getenv("FSR4_DISPLAY_SETTINGS")).empty();
    self.vsyncControl.selectedSegment = s.vsync == fsr4_display::VSyncMode::ForceOn ? 1
                                      : s.vsync == fsr4_display::VSyncMode::ForceOff ? 2 : 0;
    self.vsyncControl.enabled = editable;
    self.fpsLimitControl.selectedSegment = fps_segment_for_limit(s.fpsLimit);
    self.fpsLimitControl.enabled = editable;
    self.aniso16.state = s.anisotropy >= 16 ? NSControlStateValueOn : NSControlStateValueOff;
    self.aniso16.enabled = editable;

    auto ds = read_kv(dist_path("display-status.conf"));
    const double age = ds.empty() ? 1e9 : (double)time(NULL) - atof(ds["t"].c_str());
    double hz = panel_display_refresh_hz();
    if (!ds.empty() && age <= 5.0 && atof(ds["hz"].c_str()) >= 30.0) hz = atof(ds["hz"].c_str());
    const auto effSync = fsr4_display::effective_vsync(s.vsync, s.fpsLimit);
    const int effCap = fsr4_display::effective_fps_cap(s.fpsLimit, hz);
    NSString *syncText = effSync == fsr4_display::VSyncMode::ForceOn ? tr(@"VSync on", @"VSync вкл")
                       : effSync == fsr4_display::VSyncMode::ForceOff ? tr(@"VSync off", @"VSync выкл") : tr(@"VSync by game", @"VSync как в игре");
    NSMutableArray<NSString *> *parts = [NSMutableArray array];
    [parts addObject:[NSString stringWithFormat:tr(@"%.0f Hz", @"%.0f Гц"), hz]];
    [parts addObject:syncText];
    [parts addObject:effCap > 0 ? [NSString stringWithFormat:tr(@"up to %d FPS", @"до %d FPS"), effCap] : tr(@"no FPS limit", @"без лимита")];
    self.displayStatus.stringValue = [parts componentsJoinedByString:@" · "];
    self.displayStatus.toolTip = self.displayStatus.stringValue;
    const bool live = !ds.empty() && age <= 3.0;
    self.measuredFps = live ? atof(ds["measured_fps"].c_str()) : 0;
    self.vrrHint.textColor = self.displaySettingsError ? NSColor.systemRedColor : NSColor.secondaryLabelColor;
    self.vrrHint.stringValue = self.displaySettingsError ? self.displaySettingsError : @"";
    if (!self.displaySettingsError && effCap > 0 && fps_segment_for_limit(s.fpsLimit) < 0)
        self.vrrHint.stringValue = [NSString stringWithFormat:tr(@"Custom FPS limit: %d", @"Свой лимит: %d FPS"), effCap];
}

- (void)refreshFrameGeneration {
    if (g_managed && access((g_root + "/ANR/current/manifest.json").c_str(), R_OK)) {
        self.frameGeneration.enabled = NO;
        self.frameGeneration.selectedSegment = 0;
        self.fgWarning.textColor = NSColor.secondaryLabelColor;
        self.fgWarning.stringValue = tr(@"Set up ANR in FSR4Mac to choose 2× or 3×.", @"Чтобы выбрать 2× или 3×, настройте ANR в FSR4Mac.");
        self.fgStatus.stringValue = @"";
        return;
    }
    auto fg = read_kv(dist_path("fg-status.conf"));
    const auto requested = read_frame_generation();
    self.frameGeneration.selectedSegment = requested == fsr4_fg::Mode::ANR3x ? 2
                                         : requested == fsr4_fg::Mode::ANR ? 1 : 0;
    self.frameGeneration.enabled = !fsr4_fg::settings_path(g_root.c_str(), getenv("FSR4_FG_SETTINGS")).empty();
    // The reminder about ANR belongs to the full view. Errors are always shown.
    const bool remind = self.expanded && requested != fsr4_fg::Mode::MetalFX;
    self.fgWarning.stringValue = self.fgSettingsError ? self.fgSettingsError : remind ? frame_generation_warning() : @"";
    self.fgWarning.textColor = self.fgSettingsError ? NSColor.systemRedColor : NSColor.systemOrangeColor;
    const double fgAge = fg.empty() ? 1e9 : (double)time(NULL) - atof(fg["t"].c_str());
    if (!fg.empty() && fg.count("selected_mode") && fg["selected_mode"] != fsr4_fg::name(requested))
        self.fgStatus.stringValue = tr(@"FG: switching mode...", @"Генерация: переключаю режим…");
    else if (requested == fsr4_fg::Mode::MetalFX)
        self.fgStatus.stringValue = tr(@"FG: MetalFX, no ANR", @"Генерация: MetalFX, без ANR");
    else if (fg.empty()) self.fgStatus.stringValue = tr(@"FG: no data (enable DLSS FG in the game)", @"Генерация: включите генерацию кадров в игре");
    else if (fgAge > 3) self.fgStatus.stringValue = tr(@"FG: no recent frames", @"Генерация: новых кадров нет");
    else if (atoi(fg["active"].c_str())) {
        const char *ui = (fg["ui_mode"] == "precomposited-copy" || fg["ui_mode"] == "precomposited-adaptive") ? ", HUD"
                       : fg["ui_mode"] == "premultiplied-overlay" ? ", UI" : "";
        const int mult = fg.count("multiplier") && atoi(fg["multiplier"].c_str()) >= 2
            ? atoi(fg["multiplier"].c_str()) : fsr4_fg::multiplier(requested);
        std::string meta = std::to_string(mult) + "x";
        if (fg.count("release") && !fg["release"].empty()) meta += " " + fg["release"];
        if (fg.count("encoding") && !fg["encoding"].empty()) meta += " " + fg["encoding"];
        if (fg.count("mpp_active") && atoi(fg["mpp_active"].c_str())) meta += " MPP";
        if (mult == 3 && fg.count("generated_extra_3x")) {
            self.fgStatus.stringValue = [NSString stringWithFormat:tr(@"FG: ANR active (%s), %s (+%s extra)%s", @"Генерация: ANR %s, создано %s (+%s)%s"),
                meta.c_str(), fg["generated"].c_str(), fg["generated_extra_3x"].c_str(), ui];
        } else {
            self.fgStatus.stringValue = [NSString stringWithFormat:tr(@"FG: ANR active (%s), generated %s%s", @"Генерация: ANR %s, создано %s%s"),
                meta.c_str(), fg["generated"].c_str(), ui];
        }
    } else
        self.fgStatus.stringValue = [NSString stringWithFormat:tr(@"FG: original MetalFX, %s", @"Генерация: обычный MetalFX, %s"), fg["reason"].c_str()];
    self.fgStatus.toolTip = [NSString stringWithFormat:@"Release: %s, encoding: %s, extra 3x: %s, UI: %s (%s/%s)",
        fg["release"].c_str(), fg["encoding"].c_str(), fg["generated_extra_3x"].c_str(),
        fg["ui_mode"].c_str(), fg["ui_composited"].c_str(), fg["ui_overlay"].c_str()];
}

- (void)requestCapture:(id)sender {
    self.captureStatusBaseline = capture_status_stamp();
    NSString *reason = nil;
    if (!write_capture_request(&reason)) {
        self.captureRequestError = reason ?: tr(@"Could not create the recording request.", @"Не удалось создать запрос на запись.");
        self.captureMessage.stringValue = tr(@"Could not request diagnostics.", @"Не удалось начать запись.");
        self.captureMessage.textColor = NSColor.systemRedColor;
        self.captureMessage.toolTip = self.captureRequestError;
        return;
    }
    self.captureRequestError = nil;
    self.awaitingCaptureStatus = YES;
    self.captureMessage.stringValue = tr(@"In 1.5 s: move the camera", @"Через 1,5 с двигайте камеру");
    self.captureMessage.textColor = NSColor.secondaryLabelColor;
    self.captureMessage.toolTip = nil;
}

- (void)refreshCapture {
    if (self.captureRequestError) return;
    NSString *stamp = capture_status_stamp();
    // Keep the new request's hint until the writer replaces the old status.
    if (self.awaitingCaptureStatus && [stamp isEqualToString:self.captureStatusBaseline]) return;
    auto kv = read_kv(dist_path("capture-status.conf"));
    const std::string &state = kv["state"];
    if (state != "waiting" && state != "recording" && state != "writing"
        && state != "complete" && state != "error") return;
    NSString *message = [NSString stringWithUTF8String:kv["message"].c_str()];
    if (!message.length) return;
    self.awaitingCaptureStatus = NO;
    // The hook writes English. Errors stay as they are, so reports can be searched.
    if (panel_in_russian()) {
        if (state == "waiting") message = @"Двигайте камеру, запись начнётся через 1,5 с.";
        else if (state == "recording") message = @"Записываю кадры…";
        else if (state == "writing") message = @"Сохраняю кадры…";
        else if (state == "complete") message = @"Готово, кадры записаны.";
    }
    self.captureMessage.stringValue = message;
    self.captureMessage.textColor = state == "error" ? NSColor.systemRedColor : NSColor.secondaryLabelColor;
    NSString *directory = [NSString stringWithUTF8String:kv["directory"].c_str()];
    self.captureMessage.toolTip = directory.isAbsolutePath
        ? [NSString stringWithFormat:@"%@\n%@", message, directory] : message;
}

- (void)tick {
    if (self.panel.visible) [self refresh];
}

- (void)refresh {
    [self refreshSettings];
    [self fitWindow];
}

- (void)refreshReadout:(const Status &)st age:(double)age profile:(int)profile {
    const bool running = st.ok && age <= 3.0;
    const double gameFps = running && st.frameMs > 0 ? 1000.0 / st.frameMs : 0;
    const double shownFps = running && self.measuredFps > 1 ? self.measuredFps : gameFps;
    const bool live = running && st.active && shownFps > 0;
    self.fpsValue.hidden = self.fpsUnit.hidden = self.fpsDetail.hidden = !live;
    NSString *notice = live ? metalfx_notice(st, profile) : nil;
    self.headline.hidden = live && !notice;
    if (live) {
        self.headline.stringValue = notice ?: @"";
        self.fpsValue.stringValue = [NSString stringWithFormat:@"%.0f", shownFps];
        NSMutableArray<NSString *> *lines = [NSMutableArray array];
        if (st.rw) [lines addObject:[NSString stringWithFormat:@"%u×%u → %u×%u", st.rw, st.rh, st.uw, st.uh]];
        // With frame generation the screen shows more frames than the game renders.
        if (gameFps > 0 && shownFps > gameFps * 1.2)
            [lines addObject:[NSString stringWithFormat:tr(@"%.0f from the game", @"%.0f от самой игры"), gameFps]];
        self.fpsDetail.stringValue = [lines componentsJoinedByString:@"\n"];
        return;
    }
    if (g_managed && profile < 0) self.headline.stringValue = tr(@"MetalFX selected in FSR4Mac", @"В FSR4Mac выбран MetalFX");
    else if (!st.ok) self.headline.stringValue = tr(@"The game has not run with FSR 4 yet", @"Игра ещё не запускалась с FSR 4");
    else if (!running) self.headline.stringValue = tr(@"Game is not running", @"Игра не запущена");
    else self.headline.stringValue = st.active ? tr(@"Waiting for frames", @"Жду кадры от игры") : tr(@"FSR 4 is not active", @"FSR 4 сейчас не работает");
}

- (void)refreshSettings {
    [self refreshFrameGeneration];
    [self refreshDisplay];
    Status st = read_status();
    const double age = st.ok ? (double)time(NULL) - st.t : 1e9;
    float s, strength; bool rc, fix; int profile;
    read_settings(s, rc, profile, fix, strength, st.ok && age <= 3.0 ? st.profile : 5);
    self.savedProfile = profile;
    if (!st.ok)
        self.status.stringValue = tr(@"No data from the game", @"Данных от игры нет");
    else if (age > 3.0)
        self.status.stringValue = [NSString stringWithFormat:tr(@"Last frame %.0f s ago", @"Последний кадр %.0f с назад"), age];
    else if (st.active && metalfx_notice(st, profile))
        self.status.stringValue = tr(@"System MetalFX active", @"Работает системный MetalFX");
    else if (st.active && st.version == "metalfx")
        self.status.stringValue = [NSString stringWithFormat:tr(@"%s active (%s)", @"Работает %s (%s)"),
                                   mode_title(profile), st.preset.c_str()];
    else if (st.active)
        self.status.stringValue = [NSString stringWithFormat:tr(@"FSR %s active (%s, %s)", @"Работает FSR %s (%s, %s)"),
                                   st.version.c_str(), st.model.c_str(), st.preset.c_str()];
    else
        self.status.stringValue = [NSString stringWithFormat:tr(@"Inactive: %@", @"Не работает: %@"),
                                   st.reason.empty() ? tr(@"no frames yet", @"кадров пока нет") : [NSString stringWithUTF8String:st.reason.c_str()]];
    self.status.toolTip = self.status.stringValue;
    self.res.stringValue = st.ok && st.rw && st.version != "metalfx"
        ? [NSString stringWithFormat:tr(@"%llu frames upscaled, %llu skipped", @"Кадров обработано: %llu, пропущено: %llu"), st.replaced, st.stubs] : @"";
    self.res.toolTip = self.res.stringValue;
    [self refreshReadout:st age:age profile:profile];
    [self refreshModeList];
    [self.modePicker selectItemWithTag:profile == 6 ? 5 : profile];
    const bool newLook = read_new_look();
    const auto grid = read_lossy_grid();
    const bool lossyProfile = profile == 4 || profile == 7;
    const bool reducedGrid = lossyProfile && grid.enabled;
    NSString *suffix = @"";
    if (reducedGrid) {
        NSMutableArray<NSString *> *parts = [NSMutableArray arrayWithObject:@"Fast Beta"];
        if (grid.gridDiv >= 2.25f) {
            [parts addObject:[NSString stringWithFormat:@"/%.3g", grid.gridDiv]];
        }
        if (grid.frameSkip)
            [parts addObject:[NSString stringWithFormat:tr(@"skip 1/%d", @"пропуск 1/%d"), grid.frameSkip]];
        suffix = [NSString stringWithFormat:@" (%@)", [parts componentsJoinedByString:@", "]];
    } else if (profile == 7 && newLook) {
        suffix = tr(@" + fine details", @" + мелкие детали");
    }
    self.modeDescription = [NSString stringWithFormat:@"%s%@", mode_title(profile), suffix];
    NSString *explanation = panel_in_russian()
        ? @"Меняет алгоритм. Разрешение игры и экрана остаётся прежним. При переключении возможна короткая пауза."
        : kModeExplanation;
    if (g_managed) explanation = tr(@"Shared with FSR4Mac. Affects all games using the launcher's settings.",
                                    @"Общая настройка с FSR4Mac. Действует на все игры, которые берут настройки из лаунчера.");
    self.modePicker.toolTip = [NSString stringWithFormat:@"%@\n%@", self.modeDescription, explanation];
    // FSR4_VERSION=4.0.2 in the bottle pins the old model; the modes then do nothing.
    const bool pinned = st.ok && st.active && age <= 3.0 && st.version == "4.0.2" && profile != 3;
    self.modePicker.enabled = !pinned;
    const int gridPin = fsr4_settings::environment_flag("FSR4_LOSSY_GRID");
    const int lookPin = fsr4_settings::environment_flag("FSR4_NEW_LOOK");
    NSString *betaTip = tr(@"Faster Lossy engine (Beta 3): higher FPS, half history memory, and fixed dark screen edges. "
                         @"Supports any upscale ratio (including Native AA), display-res & jittered motion vectors, "
                         @"non-linear SDR, Lite Ultra Performance, coarser grids up to /5, and up to 5K.",
                         @"Ускоренный Lossy (Beta 3): больше FPS и вдвое меньше памяти на историю кадров. "
                         @"Работает с любым масштабом, SDR и разрешением до 5K.");
    const bool showBeta = lossyProfile && !pinned;
    const bool showBetaControls = showBeta && reducedGrid;
    const bool showNewLook = profile == 7 && g_has_lite_lossy && !pinned && !reducedGrid;
    const bool showSkipQuality = showBetaControls && grid.frameSkip > 0;

    self.lossyGrid.hidden = g_managed || !showBeta;
    self.lossyGrid.enabled = !g_managed && showBeta && gridPin < 0;
    self.lossyGrid.state = reducedGrid ? NSControlStateValueOn : NSControlStateValueOff;
    self.lossyGrid.toolTip = gridPin < 0 ? betaTip : [NSString stringWithFormat:tr(@"Set by FSR4_LOSSY_GRID=%d. %@", @"Задано в FSR4_LOSSY_GRID=%d. %@"), gridPin, betaTip];

    self.newLook.hidden = !showNewLook;
    self.newLook.state = showNewLook && newLook ? NSControlStateValueOn : NSControlStateValueOff;
    self.newLook.enabled = showNewLook && lookPin < 0;
    self.newLook.toolTip = lookPin >= 0 ? [NSString stringWithFormat:tr(@"Set by FSR4_NEW_LOOK=%d.", @"Задано в FSR4_NEW_LOOK=%d."), lookPin]
        : tr(@"Default for Lite Lossy: keeps thin lines, wires, and small particles sharper.",
             @"Включено по умолчанию для Lite Lossy: тонкие линии, провода и мелкие частицы остаются чётче.");

    self.fastHistory.hidden = !showBetaControls;
    self.fastHistory.state = grid.fastHistory ? NSControlStateValueOn : NSControlStateValueOff;
    self.fastHistory.enabled = showBetaControls;

    self.gridPreset.hidden = !showBetaControls;
    self.gridPreset.selectedSegment = segment_for_grid(grid.gridDiv);
    self.gridPreset.enabled = showBetaControls;

    self.frameSkip.hidden = !showBetaControls;
    self.frameSkip.selectedSegment = menu_index_for_skip(grid.frameSkip);
    self.frameSkip.enabled = showBetaControls;

    self.skipRules.hidden = !showSkipQuality;
    self.skipRules.selectedSegment = (grid.skipRules >= 0 && grid.skipRules <= 2 ? grid.skipRules : 0);
    self.skipRules.enabled = showSkipQuality;

    const bool lite = profile == 5 || profile == 6;
    self.pixelFix.hidden = !lite || pinned;
    NSControlStateValue wantFix = profile == 6 || (!lite && fix) ? NSControlStateValueOn : NSControlStateValueOff;
    if (self.pixelFix.state != wantFix) self.pixelFix.state = wantFix;
    self.fixStrength.hidden = self.fixVal.hidden = self.pixelFix.hidden;
    self.fixStrength.enabled = profile == 6;
    self.fixVal.stringValue = [NSString stringWithFormat:@"%.2f", strength];
    if (!self.fixStrength.highlighted && fabs(self.fixStrength.doubleValue - strength) > 1e-3)
        self.fixStrength.doubleValue = strength;

    self.profileHint.textColor = self.settingsError ? NSColor.systemRedColor : NSColor.secondaryLabelColor;
    self.profileHint.stringValue = self.settingsError ? self.settingsError
        : pinned ? tr(@"The bottle pins FSR 4.0.2 (FSR4_VERSION).", @"В бутылке закреплён FSR 4.0.2 (FSR4_VERSION).")
        : [self hintForProfile:profile reducedGrid:reducedGrid newLook:newLook];
    self.sharpVal.stringValue = [NSString stringWithFormat:@"%.2f", s];
    if (!self.slider.highlighted && fabs(self.slider.doubleValue - s) > 1e-3) self.slider.doubleValue = s;
    NSControlStateValue want = rc ? NSControlStateValueOn : NSControlStateValueOff;
    if (self.rcas.state != want) self.rcas.state = want;
    // Sharpening and the recorder are parts of the FSR pass. MetalFX has neither.
    const bool metalFX = profile < 0;
    self.slider.hidden = self.sharpVal.hidden = self.rcas.hidden = metalFX;
    self.captureButton.hidden = self.captureMessage.hidden = metalFX;
    [self refreshCapture];
}

- (NSString *)hintForProfile:(int)profile reducedGrid:(bool)reducedGrid newLook:(bool)newLook {
    if (reducedGrid) return tr(@"Fast Beta: higher FPS and half the history memory, with slightly softer details.",
                               @"Fast Beta: больше FPS и вдвое меньше памяти, но картинка чуть мягче.");
    if (profile == kMetalFXV4)
        return tr(@"Apple's regular upscaler. The fastest mode, but FSR 4 looks better.",
                  @"Обычный апскейлер Apple. Самый быстрый режим, но у FSR 4 картинка лучше.");
    if (profile == kMetalFXBBR)
        return tr(@"Apple's neural upscaler. The GPU load is close to FSR 4 Full.",
                  @"Нейросетевой апскейлер Apple. Нагрузка на GPU близка к FSR 4 Full.");
    if (g_managed) return @"";
    if ((profile == 7 || profile == 8) && !g_has_lite_lossy)
        return tr(@"Lite Lossy weights are missing. Run make lite-lossy-weights, or switch to another mode.",
                  @"Нет весов Lite Lossy. Выполните make lite-lossy-weights или выберите другой режим.");
    if (profile == 4 && !g_has_lossy2)
        return tr(@"Full Lossy weights are missing. Install them or turn on Fast Beta mode.",
                  @"Нет весов Full Lossy. Установите их или включите Fast Beta.");
    switch (profile) {
        case 7: return newLook ? tr(@"High FPS with crisp thin lines and particles.", @"Высокий FPS, тонкие линии и частицы остаются чёткими.")
                               : tr(@"High FPS without extra detail preservation.", @"Высокий FPS без сохранения мелких деталей.");
        case 8: return tr(@"Tiled is no longer offered. Your saved setting is kept until you choose another mode.",
                          @"Режима Tiled больше нет в списке. Настройка сохранится, пока вы не выберете другой.");
        case 6: return tr(@"Lite with extra smoothing for blocky hair and thin edges.", @"Lite с дополнительным сглаживанием волос и тонких краёв.");
        case 5: return tr(@"Balanced speed and quality. The lighter model runs on every frame.", @"Баланс скорости и качества. Лёгкая модель работает на каждом кадре.");
        case 4: return tr(@"Faster full-size model.", @"Ускоренная полная модель.");
        case 3: return tr(@"The old 4.0.2 model is no longer in the list. Your saved setting is kept until you choose another mode.",
                          @"Старой модели 4.0.2 больше нет в списке. Настройка сохранится, пока вы не выберете другой режим.");
        case 2: return tr(@"Best image quality. The full model runs on every frame.", @"Лучшая картинка. Полная модель работает на каждом кадре.");
        case 1: return tr(@"This saved mode was removed. Select Lossy or Lite.", @"Этот режим убран. Выберите Lossy или Lite.");
        default: return tr(@"FSR 4.1.1 reference mode, set by FSR4_PROFILE.", @"Эталонный режим FSR 4.1.1 из FSR4_PROFILE.");
    }
}

- (void)applicationDidFinishLaunching:(NSNotification *)n {
    [self build];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
    [self.panel orderFrontRegardless];   // Dock click re-shows a closed panel
    return NO;
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return NO; }

// test aid: content view to PNG (the HUD material is a window property, so
// the view gets a dark layer background for the capture)
- (void)snapshot:(NSString *)path {
    NSView *v = self.panel.contentView;
    v.wantsLayer = YES;
    v.layer.backgroundColor = CGColorCreateGenericGray(0.16, 1.0);
    [v displayIfNeeded];
    NSBitmapImageRep *rep = [v bitmapImageRepForCachingDisplayInRect:v.bounds];
    [v cacheDisplayInRect:v.bounds toBitmapImageRep:rep];
    [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:path atomically:YES];
    printf("panel %.0fx%.0f written to %s\n", v.bounds.size.width, v.bounds.size.height, path.UTF8String);
}

@end

// icon: rounded dark tile with "FSR 4", rendered with CoreGraphics (no window needed)
static void make_icon_png(const char *path, int size) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef c = CGBitmapContextCreate(NULL, size, size, 8, 0, cs, kCGImageAlphaPremultipliedLast);
    const CGFloat r = size * 0.22, inset = size * 0.04;
    CGRect rect = CGRectMake(inset, inset, size - 2 * inset, size - 2 * inset);
    CGPathRef rr = CGPathCreateWithRoundedRect(rect, r, r, NULL);
    CGContextAddPath(c, rr);
    CGContextClip(c);
    CGFloat comps[8] = {0.55, 0.12, 0.12, 1.0, 0.20, 0.05, 0.05, 1.0};
    CGGradientRef g = CGGradientCreateWithColorComponents(cs, comps, NULL, 2);
    CGContextDrawLinearGradient(c, g, CGPointMake(0, size), CGPointMake(0, 0), 0);
    CGGradientRelease(g);
    CGPathRelease(rr);
    NSFont *f = [NSFont boldSystemFontOfSize:size * 0.30];
    NSDictionary *attrs = @{NSFontAttributeName: f, NSForegroundColorAttributeName: NSColor.whiteColor};
    NSAttributedString *s1 = [[NSAttributedString alloc] initWithString:@"FSR" attributes:attrs];
    NSAttributedString *s2 = [[NSAttributedString alloc] initWithString:@"4" attributes:attrs];
    NSGraphicsContext *gc = [NSGraphicsContext graphicsContextWithCGContext:c flipped:NO];
    [NSGraphicsContext saveGraphicsState];
    [NSGraphicsContext setCurrentContext:gc];
    NSSize a = s1.size, b = s2.size;
    [s1 drawAtPoint:NSMakePoint((size - a.width) / 2, size * 0.50)];
    [s2 drawAtPoint:NSMakePoint((size - b.width) / 2, size * 0.16)];
    [NSGraphicsContext restoreGraphicsState];
    CGImageRef img = CGBitmapContextCreateImage(c);
    NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:img];
    [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:[NSString stringWithUTF8String:path] atomically:YES];
    CGImageRelease(img);
    CGContextRelease(c);
    CGColorSpaceRelease(cs);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *snap = nullptr, *icondir = nullptr;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--root") && i + 1 < argc) g_root = argv[++i];
            else if (!strcmp(argv[i], "--snapshot") && i + 1 < argc) snap = argv[++i];
            else if (!strcmp(argv[i], "--make-icon") && i + 1 < argc) icondir = argv[++i];
        }
        if (icondir) {
            const int sizes[] = {16, 32, 64, 128, 256, 512, 1024};
            for (int sz : sizes) {
                char p[1024];
                if (sz <= 512) { snprintf(p, sizeof p, "%s/icon_%dx%d.png", icondir, sz, sz); make_icon_png(p, sz); }
                if (sz >= 32) { snprintf(p, sizeof p, "%s/icon_%dx%d@2x.png", icondir, sz / 2, sz / 2); make_icon_png(p, sz); }
            }
            return 0;
        }
        if (g_root.empty()) {
            if (const char *e = getenv("FSR4_ROOT")) g_root = e;
        }
        if (g_root.empty()) {
            // dist/crossover/FSR4 Panel.app/Contents/MacOS/<exe> -> repo root
            char buf[4096]; uint32_t sz = sizeof buf;
            if (_NSGetExecutablePath(buf, &sz) == 0) {
                std::string p = buf;
                for (int i = 0; i < 6; i++) p = p.substr(0, p.rfind('/'));
                g_root = p;
            }
        }
        g_managed = !access((g_root + "/BottleRuntime/build/runtime-msl-v1").c_str(), R_OK);
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        // minimal menu so Cmd+Q works
        NSMenu *bar = [NSMenu new];
        NSMenuItem *appItem = [NSMenuItem new];
        [bar addItem:appItem];
        NSMenu *appMenu = [NSMenu new];
        [appMenu addItemWithTitle:tr(@"Quit FSR 4", @"Завершить FSR 4") action:@selector(terminate:) keyEquivalent:@"q"];
        appItem.submenu = appMenu;
        app.mainMenu = bar;
        PanelApp *pa = [PanelApp new];
        app.delegate = pa;
        if (snap) {
            NSString *path = [NSString stringWithUTF8String:snap];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.0 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
                [pa snapshot:path];
                exit(0);
            });
        }
        [app run];
    }
    return 0;
}

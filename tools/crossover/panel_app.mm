// FSR 4 panel: a small Dock application (dist/crossover/FSR4 Panel.app) that
// shows what the CrossOver hook is doing and sets its profile/RCAS sharpness. It is a
// separate process; the hook publishes dist/crossover/status.conf at 2 Hz and
// reloads dist/crossover/panel.conf (written here) when its mtime changes.
// Diagnostic captures use an atomic capture.request and capture-status.conf.
// The window is a non-activating floating panel, so clicking the slider does
// not take focus away from the game.
//
//   FSR4 Panel [--root <repo>] [--snapshot <png>] [--make-icon <dir>]
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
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

// Managed bottles share the launcher's atomic preference, even in passthrough.
// These tags match the runtime profiles for the four FSR modes.
struct GlobalMode { int profile; const char *key; const char *title; };
static constexpr GlobalMode globalModes[] = {
    {5, "lite", "FSR 4 Lite"}, {2, "full", "FSR 4 Full"}, {-1, "system", "Use system default"},
    {7, "liteRG", "FSR 4 Lite RG"}, {4, "fullRG", "FSR 4 Full RG"},
    {-3, "V3", "MetalFX V3"}, {-4, "V4", "MetalFX V4"}, {-5, "BBR", "MetalFX BBR"}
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

// IDs 0-6 retain the existing modes; 7/8 are FSR 4.1.2 Lite Lossy.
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
    return fallback;
}
static const char *profile_label(int profile) {
    return profile == 1 ? "lossy" : profile == 2 ? "exact-fast" : profile == 3 ? "fsr4"
         : profile == 4 ? "lossy2" : profile == 5 ? "int8-lite" : profile == 6 ? "int8-lite-pixfix"
         : profile == 7 ? "int8-lite-lossy" : profile == 8 ? "int8-lite-lossy-tiled" : "exact";
}
// The old Lite (profile 1) is retired from the panel. Keep its saved ID
// readable for compatibility; Lite 2 (profile 4) is now displayed as Lossy.
// AMD 4.1.2 Lite (profile 5) uses its own INT8 architecture and weights.
// Profile 6 is the same model with the POST pixelization fix; the panel shows
// it as the Lite stop plus the "Pixelization fix" checkbox. Tiled remains
// readable as a saved/CLI profile, but is not a selectable panel stop.
// FSR 4 is offered only when the 4.0.2 weights are present (the 4.1-only
// release omits them).
// Lossy profiles are offered only with both pinned inputs, never by an
// environment override or a fallback to the ordinary Lite initializer.
static bool g_has402 = true, g_has_lossy2 = false, g_has_lite_lossy = false;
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
static bool has_fsr402() {
    struct stat st = {};
    return stat((g_root + "/third_party/fsr4/internal/shaders/fsr4_model_v07_i8_quality/initializers.bin").c_str(), &st) == 0;
}
static bool has_lossy2() {
    const char *env = getenv("FSR4_LOSSY2_WEIGHTS");
    const std::string path = env && *env ? std::string(env) : g_root + "/build/fsr411_lossy2/weights_lossy2.npz";
    struct stat st = {};
    return stat(path.c_str(), &st) == 0;
}
// A suggested quality/performance progression, not a measured quality score.
// IDs stay stable; positions may change when optional models are unavailable.
static bool lossy_grid_enabled();

static int panel_modes(int *modes) {
    const bool rg = lossy_grid_enabled();
    int count = 0;
    modes[count++] = 2;
    if (g_has402) modes[count++] = 3;
    if (rg || g_has_lossy2) modes[count++] = 4;
    modes[count++] = 5;
    if (rg || g_has_lite_lossy) modes[count++] = 7;
    return count;
}
static int mode_profile(NSInteger stop) {
    int modes[8], count = panel_modes(modes);
    return stop >= 0 && stop < count ? modes[stop] : 5;
}
static NSInteger stop_for_profile(int profile) {
    int modes[8], count = panel_modes(modes);
    if (profile == 6) profile = 5;
    for (int i = 0; i < count; ++i) if (modes[i] == profile) return i;
    return -1;
}
static const char *mode_title(int profile, bool abbreviated = false) {
    switch (profile) {
        case 2: return abbreviated ? "Exact" : "FSR 4.1.2 Exact";
        case 3: return abbreviated ? "FSR 4" : "FSR 4 (4.0.2)";
        case 4: return abbreviated ? "Lossy" : "FSR 4.1.2 Lossy";
        case 5: return abbreviated ? "Lite" : "FSR 4.1.2 Lite";
        case 6: return abbreviated ? "Lite" : "FSR 4.1.2 Lite + Pixelization fix";
        case 7: return abbreviated ? "Lite Lossy" : "FSR 4.1.2 Lite Lossy";
        case 8: return "Lite Lossy Tiled (CLI only)";
        case 1: return "Legacy Lossy (CLI only)";
        default: return "Exact reference (CLI only)";
    }
}
// Unrelated controls must never replace a saved unavailable/retired profile.
static int profile_after_change(int savedProfile, NSInteger stop, bool modeChanged, bool fix) {
    int modes[8], count = panel_modes(modes);
    int profile = modeChanged && stop >= 0 && stop < count ? mode_profile(stop) : savedProfile;
    return profile == 5 || profile == 6 ? (fix ? 6 : 5) : profile;
}
static NSString *const kModeExplanation =
    @"Switch between FSR processing modes. Render and output resolution stay unchanged. "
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

static void read_settings(float &sharp, bool &rcas, int &profile, bool &pixelFix, float &strength,
                          int fallbackProfile = -1) {
    sharp = 0.4f; rcas = true; profile = fallbackProfile >= 0 ? fallbackProfile : 5; pixelFix = false; strength = 0.5f;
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
    return @"! Experimental feature. ANR may cause artifacts and judder.";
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
@property(nonatomic, strong) NSTextField *status, *res, *frame, *sharpVal, *fixVal, *fgStatus, *fgWarning;
@property(nonatomic, strong) NSTextField *displayStatus, *vrrHint;
@property(nonatomic, strong) NSSegmentedControl *frameGeneration, *vsyncControl, *fpsLimitControl;
@property(nonatomic, strong) NSButton *aniso16;
@property(nonatomic, strong) NSString *fgSettingsError, *displaySettingsError;
@property(nonatomic) int savedFpsLimit;
@property(nonatomic, strong) NSSlider *slider, *fixStrength;
@property(nonatomic, strong) NSButton *rcas, *pixelFix;
@property(nonatomic, strong, getter=experimentalLook) NSButton *newLook;
@property(nonatomic, strong) NSButton *lossyGrid, *fastHistory;
@property(nonatomic, strong) NSSegmentedControl *gridPreset, *frameSkip, *skipRules;
@property(nonatomic, strong) NSTextField *gridLabel, *frameSkipLabel, *skipRulesLabel;
@property(nonatomic, strong) NSPopUpButton *globalPicker;
@property(nonatomic, strong) NSSlider *modeSlider;
@property(nonatomic, strong) NSMutableArray<NSTextField *> *modeLabels;
@property(nonatomic, strong) NSTextField *modeValue, *modeExplanation, *profileHint;
@property(nonatomic) int savedProfile;
@property(nonatomic, strong) NSString *settingsError;
@property(nonatomic, strong) NSButton *captureButton;
@property(nonatomic, strong) NSTextField *captureMessage;
@property(nonatomic, strong) NSString *captureStatusBaseline, *captureRequestError;
@property(nonatomic) BOOL awaitingCaptureStatus;
@property(nonatomic, strong) NSTimer *timer;
@end

@implementation PanelApp

static NSTextField *label(NSString *s, CGFloat x, CGFloat y, CGFloat w, BOOL bold) {
    NSTextField *t = [NSTextField labelWithString:s];
    t.frame = NSMakeRect(x, y, w, 18);
    t.font = bold ? [NSFont boldSystemFontOfSize:12] : [NSFont systemFontOfSize:12];
    t.textColor = NSColor.whiteColor;
    t.lineBreakMode = NSLineBreakByTruncatingTail;
    return t;
}

// The HUD panel has a dark background; checkboxes need an explicit title color.
static void title_color(NSButton *button, NSColor *color) {
    button.attributedTitle = [[NSAttributedString alloc] initWithString:button.title
        attributes:@{NSForegroundColorAttributeName: color,
                     NSFontAttributeName: [NSFont systemFontOfSize:12]}];
}

- (void)refreshModeStops {
    // Beta can make an additional Lossy stop available without trained weights.
    int modes[8];
    int count = panel_modes(modes);
    if (self.modeLabels.count != count) {
        for (NSTextField *name in self.modeLabels) [name removeFromSuperview];
        self.modeLabels = [NSMutableArray arrayWithCapacity:count];
        self.modeSlider.maxValue = count - 1;
        self.modeSlider.numberOfTickMarks = count;
        NSView *view = self.modeSlider.superview;
        CGFloat width = NSWidth(view.bounds);
        for (int i = 0; i < count; ++i) {
            CGFloat center = 70 + (width - 140) * i / (count - 1);
            NSTextField *name = label(@"", center - 58, NSMinY(self.modeSlider.frame) - 20, 116, NO);
            name.alignment = NSTextAlignmentCenter;
            name.font = [NSFont systemFontOfSize:11];
            name.textColor = NSColor.lightGrayColor;
            [self.modeLabels addObject:name];
            [view addSubview:name];
        }
    }
    for (int i = 0; i < count; ++i)
        self.modeLabels[i].stringValue = [NSString stringWithUTF8String:mode_title(modes[i], true)];
}

- (void)build {
    const CGFloat W = 660, H = 776;
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskUtilityWindow
                     | NSWindowStyleMaskNonactivatingPanel | NSWindowStyleMaskHUDWindow;
    NSPanel *p = [[NSPanel alloc] initWithContentRect:NSMakeRect(40, 80, W, H)
                                            styleMask:style backing:NSBackingStoreBuffered defer:NO];
    p.title = @"FSR 4";
    p.level = NSStatusWindowLevel;
    p.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
                         | NSWindowCollectionBehaviorStationary;
    p.hidesOnDeactivate = NO;
    p.floatingPanel = YES;
    p.becomesKeyOnlyIfNeeded = YES;
    p.releasedWhenClosed = NO;
    p.alphaValue = 0.94;
    p.frameAutosaveName = @"FSR4Panel";
    // Keep the saved position, but never restore the old 320-point layout size.
    [p setContentSize:NSMakeSize(W, H)];
    NSView *v = p.contentView;

    CGFloat y = H - 26;
    [v addSubview:label(@"FSR 4 replacing DLSS (CrossOver)", 12, y, W - 24, YES)]; y -= 22;
    self.status = label(@"", 12, y, W - 24, NO); [v addSubview:self.status]; y -= 20;
    self.res = label(@"", 12, y, W - 24, NO); [v addSubview:self.res]; y -= 20;
    self.frame = label(@"", 12, y, W - 24, NO); [v addSubview:self.frame]; y -= 20;
    self.fgStatus = label(@"FG: no data", 12, y, W - 24, NO); [v addSubview:self.fgStatus]; y -= 20;
    self.fgStatus.accessibilityLabel = @"Frame generation status";
    self.displayStatus = label(@"Display: detecting...", 12, y, W - 24, NO); [v addSubview:self.displayStatus]; y -= 30;
    self.displayStatus.accessibilityLabel = @"Display sync and FPS limit status";
    [v addSubview:label(@"Frame generation", 12, y, 180, YES)];
    self.frameGeneration = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(202, y - 4, W - 214, 26)];
    self.frameGeneration.segmentCount = 3;
    [self.frameGeneration setLabel:@"MetalFX" forSegment:0];
    [self.frameGeneration setLabel:@"ANR 2x" forSegment:1];
    [self.frameGeneration setLabel:@"ANR 3x" forSegment:2];
    self.frameGeneration.trackingMode = NSSegmentSwitchTrackingSelectOne;
    self.frameGeneration.target = self; self.frameGeneration.action = @selector(frameGenerationChanged:);
    self.frameGeneration.accessibilityLabel = @"Frame generation";
    self.frameGeneration.toolTip = @"MetalFX: Apple's original method, no ANR GPU work. ANR 2x/3x: experimental V.B20 "
                                   @"neural generator (3x inserts two frames per real frame). DLSS FG must be enabled in-game.";
    [v addSubview:self.frameGeneration]; y -= 30;
    self.fgWarning = label(frame_generation_warning(), 12, y, W - 24, NO);
    self.fgWarning.font = [NSFont systemFontOfSize:11];
    self.fgWarning.textColor = NSColor.systemOrangeColor;
    self.fgWarning.accessibilityLabel = @"Experimental frame generation";
    [v addSubview:self.fgWarning]; y -= 32;

    [v addSubview:label(@"VSync", 12, y, 180, YES)];
    self.vsyncControl = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(202, y - 4, W - 214, 26)];
    self.vsyncControl.segmentCount = 3;
    self.vsyncControl.segmentDistribution = NSSegmentDistributionFillEqually;
    [self.vsyncControl setLabel:@"Game" forSegment:0];
    [self.vsyncControl setLabel:@"Force On" forSegment:1];
    [self.vsyncControl setLabel:@"Force Off" forSegment:2];
    self.vsyncControl.trackingMode = NSSegmentSwitchTrackingSelectOne;
    self.vsyncControl.target = self; self.vsyncControl.action = @selector(displaySettingsChanged:);
    self.vsyncControl.accessibilityLabel = @"VSync override";
    self.vsyncControl.toolTip = @"Force On enables macOS VSync (and ProMotion / FreeSync VRR) even when DLSS FG disables VSync in-game. "
                                @"Force Off disables VSync for uncapped FPS.";
    [v addSubview:self.vsyncControl]; y -= 32;

    [v addSubview:label(@"FPS limit", 12, y, 180, YES)];
    self.fpsLimitControl = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(202, y - 4, W - 214, 26)];
    self.fpsLimitControl.segmentCount = 5;
    self.fpsLimitControl.segmentDistribution = NSSegmentDistributionFillEqually;
    [self.fpsLimitControl setLabel:@"Off" forSegment:0];
    [self.fpsLimitControl setLabel:@"Auto VRR" forSegment:1];
    [self.fpsLimitControl setLabel:@"60" forSegment:2];
    [self.fpsLimitControl setLabel:@"90" forSegment:3];
    [self.fpsLimitControl setLabel:@"120" forSegment:4];
    self.fpsLimitControl.trackingMode = NSSegmentSwitchTrackingSelectOne;
    self.fpsLimitControl.target = self; self.fpsLimitControl.action = @selector(displaySettingsChanged:);
    self.fpsLimitControl.accessibilityLabel = @"FPS limit";
    self.fpsLimitControl.toolTip = @"Auto VRR caps FPS just below your display refresh rate (e.g. 116 on 120 Hz ProMotion, "
                                   @"138 on 144 Hz FreeSync, 58 on 60 Hz) and turns on VSync for smooth tear-free frames with low lag. "
                                   @"Works with 1x, 2x, and 3x FG.";
    [v addSubview:self.fpsLimitControl]; y -= 30;

    self.aniso16 = [NSButton checkboxWithTitle:@"Force 16x anisotropic filtering" target:self action:@selector(displaySettingsChanged:)];
    self.aniso16.frame = NSMakeRect(12, y, 246, 20);
    title_color(self.aniso16, NSColor.whiteColor);
    self.aniso16.toolTip = @"Boosts 3D mipmapped texture samplers to 16x anisotropic filtering for sharper distant floors and roads. "
                           @"Applies to newly created samplers (or after restart).";
    [v addSubview:self.aniso16];
    self.vrrHint = label(@"", 268, y + 1, W - 280, NO);
    self.vrrHint.font = [NSFont systemFontOfSize:11];
    self.vrrHint.textColor = NSColor.lightGrayColor;
    self.vrrHint.alignment = NSTextAlignmentRight;
    self.vrrHint.accessibilityLabel = @"Display sync hint";
    [v addSubview:self.vrrHint]; y -= 34;

    float sharp, strength; bool rc, fix; int profile;
    read_settings(sharp, rc, profile, fix, strength);
    [v addSubview:label(g_managed ? @"Upscaler" : @"FSR mode", 12, y, 74, YES)];
    self.modeValue = label(@"", 90, y, W - 102, YES);
    self.modeValue.alignment = NSTextAlignmentRight;
    [v addSubview:self.modeValue]; y -= 28;
    if (g_managed) {
        self.globalPicker = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(12, y - 12, W - 24, 30) pullsDown:NO];
        self.globalPicker.target = self;
        self.globalPicker.action = @selector(changed:);
        self.globalPicker.autoenablesItems = NO;
        self.globalPicker.accessibilityLabel = @"Global upscaler";
        for (auto mode : globalModes) {
            [self.globalPicker addItemWithTitle:@(mode.title)];
            NSMenuItem *item = self.globalPicker.lastItem;
            item.tag = mode.profile;
            if (mode.profile >= -1) continue;
            // Use the launcher's isolated hardware check, off the main thread.
            item.enabled = NO;
            NSString *variant = @(mode.key);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                NSTask *probe = [NSTask new];
                probe.executableURL = [NSBundle.mainBundle.bundleURL URLByAppendingPathComponent:@"Contents/Helpers/TemporalProbe"];
                probe.arguments = @[variant];
                probe.standardOutput = NSFileHandle.fileHandleWithNullDevice;
                if (![probe launchAndReturnError:NULL]) return;
                [probe waitUntilExit];
                dispatch_async(dispatch_get_main_queue(), ^{ item.enabled = probe.terminationStatus == 0; });
            });
        }
        [v addSubview:self.globalPicker];
        y -= 80;
    } else {
        g_has402 = has_fsr402();
        g_has_lossy2 = has_lossy2();
        g_has_lite_lossy = has_lite_lossy();
        int modes[8], count = panel_modes(modes);
        self.savedProfile = profile;
        [v addSubview:label(@"Quality", 18, y, 100, YES)];
        NSTextField *performance = label(@"Performance", W - 138, y, 120, YES);
        performance.alignment = NSTextAlignmentRight;
        [v addSubview:performance]; y -= 30;
        NSInteger stop = stop_for_profile(profile);
        self.modeSlider = [NSSlider sliderWithValue:stop >= 0 ? stop : stop_for_profile(5)
            minValue:0 maxValue:count - 1 target:self action:@selector(changed:)];
        self.modeSlider.frame = NSMakeRect(64, y - 4, W - 128, 28);
        self.modeSlider.numberOfTickMarks = count;
        self.modeSlider.allowsTickMarkValuesOnly = YES;
        self.modeSlider.tickMarkPosition = NSTickMarkPositionBelow;
        // One change on release avoids recompiling every mode crossed while dragging.
        self.modeSlider.continuous = NO;
        self.modeSlider.toolTip = kModeExplanation;
        self.modeSlider.accessibilityLabel = @"FSR processing mode, quality to performance";
        [v addSubview:self.modeSlider];
        y -= 50;
    }
    self.modeExplanation = [NSTextField wrappingLabelWithString:g_managed ? @"Upscaling and frame generation are shared with FSR4Mac. Changing either setting affects all games using the launcher’s settings." : kModeExplanation];
    self.modeExplanation.frame = NSMakeRect(12, y - 48, W - 24, 48);
    self.modeExplanation.font = [NSFont systemFontOfSize:11];
    self.modeExplanation.textColor = NSColor.lightGrayColor;
    self.modeExplanation.maximumNumberOfLines = 3;
    [v addSubview:self.modeExplanation]; y -= 72;
    [v addSubview:label(@"Sharpness", 12, y, 70, NO)];
    self.slider = [NSSlider sliderWithValue:sharp minValue:0.0 maxValue:1.0 target:self action:@selector(changed:)];
    self.slider.frame = NSMakeRect(84, y - 2, W - 84 - 12 - 50, 22);
    self.slider.continuous = YES;
    [v addSubview:self.slider];
    self.sharpVal = label(@"", W - 12 - 46, y, 46, NO);
    self.sharpVal.alignment = NSTextAlignmentRight;
    [v addSubview:self.sharpVal]; y -= 28;
    self.rcas = [NSButton checkboxWithTitle:@"RCAS (FSR sharpening)" target:self action:@selector(changed:)];
    self.rcas.frame = NSMakeRect(12, y, W / 2 - 24, 18);
    self.rcas.state = rc ? NSControlStateValueOn : NSControlStateValueOff;
    title_color(self.rcas, NSColor.whiteColor);
    [v addSubview:self.rcas];
    self.pixelFix = [NSButton checkboxWithTitle:@"Pixelization fix" target:self action:@selector(changed:)];
    self.pixelFix.frame = NSMakeRect(W / 2, y, 140, 18);
    self.pixelFix.state = fix ? NSControlStateValueOn : NSControlStateValueOff;
    title_color(self.pixelFix, NSColor.whiteColor);
    self.pixelFix.toolTip = @"Smooths blocky hair and thin edges in FSR 4.1.2 Lite. Turning it on or off resets history.";
    [v addSubview:self.pixelFix];
    // Strength applies on the next frame; no shader rebuild or history reset.
    self.fixStrength = [NSSlider sliderWithValue:strength minValue:0.0 maxValue:1.0 target:self action:@selector(changed:)];
    self.fixStrength.frame = NSMakeRect(W / 2 + 146, y - 2, W / 2 - 146 - 12 - 50, 22);
    self.fixStrength.continuous = YES;
    self.fixStrength.toolTip = @"0 = standard Lite filter, 0.5 = default smoothing, 1.0 = strongest smoothing (softer).";
    self.fixStrength.accessibilityLabel = @"Pixelization fix strength";
    [v addSubview:self.fixStrength];
    self.fixVal = label(@"", W - 12 - 46, y, 46, NO);
    self.fixVal.alignment = NSTextAlignmentRight;
    [v addSubview:self.fixVal]; y -= 32;
    self.lossyGrid = [NSButton checkboxWithTitle:@"Fast Beta mode" target:self action:@selector(changed:)];
    self.lossyGrid.frame = NSMakeRect(12, y, 180, 20);
    title_color(self.lossyGrid, NSColor.systemOrangeColor);
    [v addSubview:self.lossyGrid];
    self.newLook = [NSButton checkboxWithTitle:@"Preserve fine details" target:self action:@selector(changed:)];
    self.newLook.frame = NSMakeRect(202, y, 220, 20);
    title_color(self.newLook, NSColor.whiteColor);
    [v addSubview:self.newLook];
    self.fastHistory = [NSButton checkboxWithTitle:@"Lower VRAM (10-bit)" target:self action:@selector(changed:)];
    self.fastHistory.frame = NSMakeRect(202, y, 220, 20);
    title_color(self.fastHistory, NSColor.whiteColor);
    self.fastHistory.toolTip = @"Recommended default: uses half the memory for frame history and runs a bit faster. "
                               @"Uncheck only if you notice subtle color banding in dark scenes.";
    [v addSubview:self.fastHistory];
    y -= 36;
    self.gridLabel = label(@"Beta grid", 12, y + 4, 180, NO);
    [v addSubview:self.gridLabel];
    self.gridPreset = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(202, y, W - 214, 26)];
    self.gridPreset.segmentCount = 4;
    self.gridPreset.segmentDistribution = NSSegmentDistributionFillEqually;
    [self.gridPreset setLabel:@"Quality (/2.5)" forSegment:0];
    [self.gridPreset setLabel:@"Auto" forSegment:1];
    [self.gridPreset setLabel:@"Fast (/3.5)" forSegment:2];
    [self.gridPreset setLabel:@"Max (/5)" forSegment:3];
    self.gridPreset.trackingMode = NSSegmentSwitchTrackingSelectOne;
    self.gridPreset.target = self; self.gridPreset.action = @selector(changed:);
    self.gridPreset.accessibilityLabel = @"Beta network grid";
    self.gridPreset.toolTip = @"Controls how fine the neural grid is in Fast Beta (Beta 3). "
                              @"Auto uses /2.75 at 1080p Lite and /3 elsewhere. Fast (/3.5) and Max (/5) give more FPS with softer detail.";
    [v addSubview:self.gridPreset];
    y -= 36;
    self.frameSkipLabel = label(@"Frame skip", 12, y + 4, 72, NO);
    [v addSubview:self.frameSkipLabel];
    self.frameSkip = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(86, y, 272, 26)];
    self.frameSkip.segmentCount = 4;
    self.frameSkip.segmentDistribution = NSSegmentDistributionFillEqually;
    [self.frameSkip setLabel:@"Off" forSegment:0];
    [self.frameSkip setLabel:@"1 of 4" forSegment:1];
    [self.frameSkip setLabel:@"1 of 3" forSegment:2];
    [self.frameSkip setLabel:@"1 of 2" forSegment:3];
    self.frameSkip.trackingMode = NSSegmentSwitchTrackingSelectOne;
    self.frameSkip.target = self; self.frameSkip.action = @selector(changed:);
    self.frameSkip.accessibilityLabel = @"Frame skip";
    self.frameSkip.toolTip = @"Skips neural upscaling on some frames for extra FPS. "
                             @"1 of 4 = subtle boost, 1 of 3 = balanced, 1 of 2 = maximum FPS.";
    [v addSubview:self.frameSkip];
    self.skipRulesLabel = label(@"Skip quality", 374, y + 4, 76, NO);
    [v addSubview:self.skipRulesLabel];
    self.skipRules = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(452, y, W - 464, 26)];
    self.skipRules.segmentCount = 3;
    self.skipRules.segmentDistribution = NSSegmentDistributionFillEqually;
    [self.skipRules setLabel:@"Auto" forSegment:0];
    [self.skipRules setLabel:@"High" forSegment:1];
    [self.skipRules setLabel:@"Fast" forSegment:2];
    self.skipRules.trackingMode = NSSegmentSwitchTrackingSelectOne;
    self.skipRules.target = self; self.skipRules.action = @selector(changed:);
    self.skipRules.accessibilityLabel = @"Skipped-frame quality";
    self.skipRules.toolTip = @"Cleanup on skipped frames. Auto picks High on M5 and Fast on M1-M4. "
                             @"High cleans both motion trails and bright sparks; Fast cleans motion trails with less GPU work.";
    [v addSubview:self.skipRules];
    self.profileHint = [NSTextField wrappingLabelWithString:@""];
    self.profileHint.frame = NSMakeRect(12, 104, W - 24, 32);
    self.profileHint.font = [NSFont systemFontOfSize:11];
    self.profileHint.textColor = NSColor.lightGrayColor;
    self.profileHint.maximumNumberOfLines = 2;
    [v addSubview:self.profileHint];

    self.captureButton = [NSButton buttonWithTitle:@"Record diagnostics"
        target:self action:@selector(requestCapture:)];
    self.captureButton.bezelStyle = NSBezelStyleRounded;
    self.captureButton.frame = NSMakeRect(12, 64, W - 24, 30);
    self.captureButton.toolTip = @"Record 8 frames 1.5 seconds after clicking.";
    [v addSubview:self.captureButton];
    self.captureMessage = [NSTextField wrappingLabelWithString:@"In 1.5 s: move the camera"];
    self.captureMessage.frame = NSMakeRect(12, 12, W - 24, 44);
    self.captureMessage.font = [NSFont systemFontOfSize:11];
    self.captureMessage.textColor = NSColor.lightGrayColor;
    self.captureMessage.maximumNumberOfLines = 3;
    self.captureMessage.accessibilityLabel = @"Diagnostics recording status";
    [v addSubview:self.captureMessage];

    self.panel = p;
    [self refresh];
    [p orderFrontRegardless];
    self.timer = [NSTimer scheduledTimerWithTimeInterval:0.5 target:self selector:@selector(tick) userInfo:nil repeats:YES];
    [[NSRunLoop mainRunLoop] addTimer:self.timer forMode:NSRunLoopCommonModes];
}

- (void)changed:(id)sender {
    if (g_managed && sender == self.globalPicker) {
        self.settingsError = set_global_profile((int)self.globalPicker.selectedTag) ? nil : @"Could not save the global upscaler.";
        if (!self.settingsError) notify_launcher();
        [self refresh];
        return;
    }
    const bool fix = self.pixelFix.state == NSControlStateValueOn;
    const int profile = profile_after_change(self.savedProfile, (NSInteger)llround(self.modeSlider.doubleValue),
                                              sender == self.modeSlider, fix);
    const int newLook = sender == self.newLook ? (self.newLook.state == NSControlStateValueOn) : -1;
    const int lossyGrid = sender == self.lossyGrid ? (self.lossyGrid.state == NSControlStateValueOn) : -1;
    const float gridDiv = sender == self.gridPreset ? grid_from_segment(self.gridPreset.selectedSegment) : -1.f;
    const int frameSkip = sender == self.frameSkip ? skip_from_menu_index(self.frameSkip.selectedSegment) : -1;
    const int fastHistory = sender == self.fastHistory ? (self.fastHistory.state == NSControlStateValueOn) : -1;
    const int skipRules = sender == self.skipRules ? (int)self.skipRules.selectedSegment : -1;
    const bool saved = write_settings((float)self.slider.doubleValue, self.rcas.state == NSControlStateValueOn,
                                     profile, fix, (float)self.fixStrength.doubleValue, newLook, lossyGrid,
                                     gridDiv, -1.f, frameSkip, fastHistory, skipRules);
    self.settingsError = saved ? nil : @"Could not save panel settings.";
    [self refresh];
}

- (void)frameGenerationChanged:(id)sender {
    const NSInteger selected = self.frameGeneration.selectedSegment;
    if (selected < 0 || selected > 2) return;
    const auto mode = selected == 2 ? fsr4_fg::Mode::ANR3x
                    : selected == 1 ? fsr4_fg::Mode::ANR
                                    : fsr4_fg::Mode::MetalFX;
    self.fgSettingsError = write_frame_generation(mode) ? nil : @"! Could not save the frame generation mode.";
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
        ? nil : @"Could not save display settings.";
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
    title_color(self.aniso16, editable ? NSColor.whiteColor : NSColor.grayColor);

    auto ds = read_kv(dist_path("display-status.conf"));
    const double age = ds.empty() ? 1e9 : (double)time(NULL) - atof(ds["t"].c_str());
    double hz = panel_display_refresh_hz();
    if (!ds.empty() && age <= 5.0 && atof(ds["hz"].c_str()) >= 30.0) hz = atof(ds["hz"].c_str());
    const auto effSync = fsr4_display::effective_vsync(s.vsync, s.fpsLimit);
    const int effCap = fsr4_display::effective_fps_cap(s.fpsLimit, hz);
    const char *syncText = effSync == fsr4_display::VSyncMode::ForceOn ? "VSync On"
                         : effSync == fsr4_display::VSyncMode::ForceOff ? "VSync Off" : "VSync Game";
    NSMutableArray<NSString *> *parts = [NSMutableArray array];
    [parts addObject:[NSString stringWithFormat:@"%.0f Hz", hz]];
    [parts addObject:[NSString stringWithUTF8String:syncText]];
    if (s.fpsLimit == fsr4_display::kFpsAutoVrr) {
        [parts addObject:[NSString stringWithFormat:@"Auto VRR (%d fps)", effCap]];
    } else if (effCap > 0) {
        [parts addObject:[NSString stringWithFormat:@"Cap %d fps", effCap]];
    } else {
        [parts addObject:@"Uncapped"];
    }
    if (s.anisotropy > 0) [parts addObject:[NSString stringWithFormat:@"%dx AF", s.anisotropy]];
    if (!ds.empty() && age <= 3.0 && atof(ds["measured_fps"].c_str()) > 1.0) {
        [parts addObject:[NSString stringWithFormat:@"live %.0f fps", atof(ds["measured_fps"].c_str())]];
    }
    self.displayStatus.stringValue = [NSString stringWithFormat:@"Display: %@", [parts componentsJoinedByString:@" · "]];
    if (self.displaySettingsError) {
        self.vrrHint.stringValue = self.displaySettingsError;
        self.vrrHint.textColor = NSColor.systemRedColor;
    } else if (s.fpsLimit == fsr4_display::kFpsAutoVrr) {
        self.vrrHint.stringValue = [NSString stringWithFormat:@"ProMotion/FreeSync target: %d fps (%s)", effCap, syncText];
        self.vrrHint.textColor = NSColor.lightGrayColor;
    } else if (effCap > 0 && fps_segment_for_limit(s.fpsLimit) < 0) {
        self.vrrHint.stringValue = [NSString stringWithFormat:@"Custom FPS limit: %d fps", effCap];
        self.vrrHint.textColor = NSColor.lightGrayColor;
    } else {
        self.vrrHint.stringValue = @"Live VSync & FPS pacing (no game restart)";
        self.vrrHint.textColor = NSColor.lightGrayColor;
    }
}

- (void)refreshFrameGeneration {
    if (g_managed && access((g_root + "/ANR/current/manifest.json").c_str(), R_OK)) {
        self.frameGeneration.enabled = NO;
        self.frameGeneration.selectedSegment = 0;
        self.fgWarning.stringValue = @"";
        self.fgStatus.stringValue = @"Set up ANR in FSR4Mac to change frame generation.";
        return;
    }
    auto fg = read_kv(dist_path("fg-status.conf"));
    const auto requested = read_frame_generation();
    self.frameGeneration.selectedSegment = requested == fsr4_fg::Mode::ANR3x ? 2
                                         : requested == fsr4_fg::Mode::ANR ? 1 : 0;
    self.frameGeneration.enabled = !fsr4_fg::settings_path(g_root.c_str(), getenv("FSR4_FG_SETTINGS")).empty();
    self.fgWarning.stringValue = self.fgSettingsError ?: frame_generation_warning();
    self.fgWarning.textColor = self.fgSettingsError ? NSColor.systemRedColor : NSColor.systemOrangeColor;
    const double fgAge = fg.empty() ? 1e9 : (double)time(NULL) - atof(fg["t"].c_str());
    if (!fg.empty() && fg.count("selected_mode") && fg["selected_mode"] != fsr4_fg::name(requested))
        self.fgStatus.stringValue = @"FG: switching mode...";
    else if (requested == fsr4_fg::Mode::MetalFX)
        self.fgStatus.stringValue = @"FG: MetalFX selected (original encode, no ANR)";
    else if (fg.empty()) self.fgStatus.stringValue = @"FG: no data (enable DLSS FG in the game)";
    else if (fgAge > 3) self.fgStatus.stringValue = @"FG: no recent frames";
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
            self.fgStatus.stringValue = [NSString stringWithFormat:@"FG: ANR active (%s), %s (+%s extra)%s",
                meta.c_str(), fg["generated"].c_str(), fg["generated_extra_3x"].c_str(), ui];
        } else {
            self.fgStatus.stringValue = [NSString stringWithFormat:@"FG: ANR active (%s), generated %s%s",
                meta.c_str(), fg["generated"].c_str(), ui];
        }
    } else
        self.fgStatus.stringValue = [NSString stringWithFormat:@"FG: original MetalFX, %s", fg["reason"].c_str()];
    self.fgStatus.toolTip = [NSString stringWithFormat:@"Release: %s, encoding: %s, extra 3x: %s, UI: %s (%s/%s)",
        fg["release"].c_str(), fg["encoding"].c_str(), fg["generated_extra_3x"].c_str(),
        fg["ui_mode"].c_str(), fg["ui_composited"].c_str(), fg["ui_overlay"].c_str()];
}

- (void)requestCapture:(id)sender {
    self.captureStatusBaseline = capture_status_stamp();
    NSString *reason = nil;
    if (!write_capture_request(&reason)) {
        self.captureRequestError = reason ?: @"Could not create the recording request.";
        self.captureMessage.stringValue = @"Could not request diagnostics.";
        self.captureMessage.textColor = NSColor.systemRedColor;
        self.captureMessage.toolTip = self.captureRequestError;
        return;
    }
    self.captureRequestError = nil;
    self.awaitingCaptureStatus = YES;
    self.captureMessage.stringValue = @"In 1.5 s: move the camera";
    self.captureMessage.textColor = NSColor.lightGrayColor;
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
    self.captureMessage.stringValue = message;
    self.captureMessage.textColor = state == "error" ? NSColor.systemRedColor : NSColor.lightGrayColor;
    NSString *directory = [NSString stringWithUTF8String:kv["directory"].c_str()];
    self.captureMessage.toolTip = directory.isAbsolutePath
        ? [NSString stringWithFormat:@"%@\n%@", message, directory] : message;
}

- (void)tick {
    if (self.panel.visible) [self refresh];
}

- (void)refresh {
    [self refreshFrameGeneration];
    [self refreshDisplay];
    Status st = read_status();
    const double age = st.ok ? (double)time(NULL) - st.t : 1e9;
    if (!st.ok)
        self.status.stringValue = @"Status: no data, the game has not run with the hook yet";
    else if (age > 3.0)
        self.status.stringValue = [NSString stringWithFormat:@"Status: no frames for %.0f s (game closed or not upscaling)", age];
    else if (st.active)
        self.status.stringValue = [NSString stringWithFormat:@"Status: FSR %s active (%s, %s)",
                                   st.version.c_str(), st.model.c_str(), st.preset.c_str()];
    else
        self.status.stringValue = [NSString stringWithFormat:@"Status: inactive, %@",
                                   st.reason.empty() ? @"no frames yet" : [NSString stringWithUTF8String:st.reason.c_str()]];
    if (st.ok && st.rw)
        self.res.stringValue = [NSString stringWithFormat:@"Upscale: %u×%u → %u×%u  (frames %llu, stubs %llu)",
                                st.rw, st.rh, st.uw, st.uh, st.replaced, st.stubs];
    else
        self.res.stringValue = @"Upscale: —";
    if (st.ok && st.frameMs > 0 && age <= 3.0)
        self.frame.stringValue = [NSString stringWithFormat:@"Game frame: %.1f ms (%.0f fps, average)", st.frameMs, 1000.0 / st.frameMs];
    else
        self.frame.stringValue = @"Game frame: —";
    float s, strength; bool rc, fix; int profile;
    read_settings(s, rc, profile, fix, strength, st.ok && age <= 3.0 ? st.profile : -1);
    self.savedProfile = profile;
    if (g_managed) {
        [self.globalPicker selectItemWithTag:(profile == 6 ? 5 : profile)];
        self.modeValue.hidden = YES;
        if (profile < 0) self.status.stringValue = @"MetalFX selected in FSR4Mac";
    } else [self refreshModeStops];
    const NSInteger stop = stop_for_profile(profile);
    if (!self.modeSlider.highlighted)
        self.modeSlider.doubleValue = stop >= 0 ? stop : stop_for_profile(5);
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
            [parts addObject:[NSString stringWithFormat:@"skip 1/%d", grid.frameSkip]];
        suffix = [NSString stringWithFormat:@" (%@)", [parts componentsJoinedByString:@", "]];
    } else if (profile == 7 && newLook) {
        suffix = @" + fine details";
    }
    self.modeValue.stringValue = [NSString stringWithFormat:@"%s%@%@", mode_title(profile),
                                  suffix,
                                  stop < 0 ? @" - not selectable" : @""];
    self.modeSlider.accessibilityValueDescription = self.modeValue.stringValue;
    self.modeSlider.alphaValue = stop >= 0 ? 1.0 : 0.5;
    // FSR4_VERSION=4.0.2 in the bottle pins the old model; the modes then do nothing.
    const bool pinned = st.ok && st.active && age <= 3.0 && st.version == "4.0.2" && profile != 3;
    self.modeSlider.enabled = !pinned;
    const int gridPin = fsr4_settings::environment_flag("FSR4_LOSSY_GRID");
    const int lookPin = fsr4_settings::environment_flag("FSR4_NEW_LOOK");
    NSString *betaTip = @"Faster Lossy engine (Beta 3): higher FPS, half history memory, and fixed dark screen edges. "
                         @"Supports any upscale ratio (including Native AA), display-res & jittered motion vectors, "
                         @"non-linear SDR, Lite Ultra Performance, coarser grids up to /5, and up to 5K.";
    const bool showBeta = lossyProfile && !pinned;
    const bool showBetaControls = showBeta && reducedGrid;
    const bool showNewLook = profile == 7 && g_has_lite_lossy && !pinned && !reducedGrid;
    const bool showSkipQuality = showBetaControls && grid.frameSkip > 0;

    self.lossyGrid.hidden = g_managed || !showBeta;
    self.lossyGrid.enabled = !g_managed && showBeta && gridPin < 0;
    self.lossyGrid.state = reducedGrid ? NSControlStateValueOn : NSControlStateValueOff;
    title_color(self.lossyGrid, self.lossyGrid.enabled ? NSColor.systemOrangeColor : NSColor.grayColor);
    self.lossyGrid.toolTip = gridPin < 0 ? betaTip : [NSString stringWithFormat:@"Set by FSR4_LOSSY_GRID=%d. %@", gridPin, betaTip];

    self.newLook.hidden = !showNewLook;
    self.newLook.state = showNewLook && newLook ? NSControlStateValueOn : NSControlStateValueOff;
    self.newLook.enabled = showNewLook && lookPin < 0;
    title_color(self.newLook, self.newLook.enabled ? NSColor.whiteColor : NSColor.grayColor);
    self.newLook.toolTip = lookPin >= 0 ? [NSString stringWithFormat:@"Set by FSR4_NEW_LOOK=%d.", lookPin]
        : @"Default for Lite Lossy: keeps thin lines, wires, and small particles sharper.";

    self.fastHistory.hidden = !showBetaControls;
    self.fastHistory.state = grid.fastHistory ? NSControlStateValueOn : NSControlStateValueOff;
    self.fastHistory.enabled = showBetaControls;
    title_color(self.fastHistory, self.fastHistory.enabled ? NSColor.whiteColor : NSColor.grayColor);

    self.gridLabel.hidden = !showBetaControls;
    self.gridPreset.hidden = !showBetaControls;
    self.gridPreset.selectedSegment = segment_for_grid(grid.gridDiv);
    self.gridPreset.enabled = showBetaControls;
    self.gridLabel.textColor = self.gridPreset.enabled ? NSColor.whiteColor : NSColor.grayColor;

    self.frameSkipLabel.hidden = !showBetaControls;
    self.frameSkip.hidden = !showBetaControls;
    self.frameSkip.selectedSegment = menu_index_for_skip(grid.frameSkip);
    self.frameSkip.enabled = showBetaControls;
    self.frameSkipLabel.textColor = self.frameSkip.enabled ? NSColor.whiteColor : NSColor.grayColor;

    self.skipRulesLabel.hidden = !showSkipQuality;
    self.skipRules.hidden = !showSkipQuality;
    self.skipRules.selectedSegment = (grid.skipRules >= 0 && grid.skipRules <= 2 ? grid.skipRules : 0);
    self.skipRules.enabled = showSkipQuality;
    self.skipRulesLabel.textColor = self.skipRules.enabled ? NSColor.whiteColor : NSColor.grayColor;

    const bool lite = profile == 5 || profile == 6;
    self.pixelFix.hidden = !lite || pinned;
    NSControlStateValue wantFix = profile == 6 || (!lite && fix) ? NSControlStateValueOn : NSControlStateValueOff;
    if (self.pixelFix.state != wantFix) self.pixelFix.state = wantFix;
    self.fixStrength.hidden = self.fixVal.hidden = self.pixelFix.hidden;
    self.fixStrength.enabled = profile == 6;
    self.fixVal.textColor = profile == 6 ? NSColor.whiteColor : NSColor.grayColor;
    self.fixVal.stringValue = [NSString stringWithFormat:@"%.2f", strength];
    if (!self.fixStrength.highlighted && fabs(self.fixStrength.doubleValue - strength) > 1e-3)
        self.fixStrength.doubleValue = strength;

    const CGFloat hintY = showBetaControls ? 104 : showBeta ? 176 : 208;
    NSRect hintFrame = self.profileHint.frame;
    if (fabs(hintFrame.origin.y - hintY) > 0.5) {
        hintFrame.origin.y = hintY;
        self.profileHint.frame = hintFrame;
    }

    NSString *rgHint = nil;
    if (reducedGrid) {
        if (grid.frameSkip > 0) {
            NSString *cleanup = grid.skipRules == 2 ? @"fast motion cleanup" : @"motion and spark cleanup";
            rgHint = [NSString stringWithFormat:@"Fast Beta + Frame skip (1 of %d): skips upscaling every %d%s frame for extra FPS, with %@.",
                      grid.frameSkip, grid.frameSkip, grid.frameSkip == 2 ? "nd" : grid.frameSkip == 3 ? "rd" : "th", cleanup];
        } else if (profile == 4) {
            rgHint = @"Fast Beta (Full): higher FPS and half history memory, with slightly softer details. Pick Frame skip for more FPS.";
        } else {
            rgHint = @"Fast Beta (Lite): highest FPS and half history memory, with slightly softer details. Pick Frame skip for more FPS.";
        }
    }
    self.profileHint.stringValue = self.settingsError ?: (pinned
        ? @"The bottle pins FSR 4.0.2 (FSR4_VERSION)."
        : g_managed && !reducedGrid ? @""
        : reducedGrid ? rgHint
        : (profile == 7 || profile == 8) && !g_has_lite_lossy
            ? @"Lite Lossy weights are missing. Run make lite-lossy-weights, or switch to another mode."
        : profile == 7 && newLook
            ? @"High FPS with crisp thin lines and particles (default). Turn on Fast Beta mode for extra FPS and Frame skip."
        : profile == 4 && !g_has_lossy2
            ? @"Full Lossy weights are missing. Install them or turn on Fast Beta mode."
        : profile == 7
            ? @"High FPS mode without extra detail preservation. Turn on Fast Beta mode for extra FPS and Frame skip."
        : profile == 8 ? @"Tiled is no longer offered in the panel. Choose another mode; your saved setting is kept until then."
        : profile == 5 ? @"Balanced speed and quality. Runs AMD's lighter FSR 4.1.2 model on every frame."
        : profile == 6 ? @"Lighter FSR 4.1.2 model with extra smoothing for blocky hair and thin edges."
        : profile == 3 ? @"Previous FSR 4.0.2 model."
        : profile == 2 ? @"Best image quality. Runs the full FSR 4.1.2 model on every frame."
        : profile == 4
            ? @"Faster full-size model. Turn on Fast Beta mode for extra FPS and Frame skip."
        : profile == 1 ? @"This saved mode was removed. Select FSR 4.1.2 Lossy or FSR 4.1.2 Lite."
        : @"FSR 4.1.1 reference mode, set by FSR4_PROFILE.");
    self.sharpVal.stringValue = [NSString stringWithFormat:@"%.2f", s];
    if (!self.slider.highlighted && fabs(self.slider.doubleValue - s) > 1e-3) self.slider.doubleValue = s;
    NSControlStateValue want = rc ? NSControlStateValueOn : NSControlStateValueOff;
    if (self.rcas.state != want) self.rcas.state = want;
    [self refreshCapture];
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
        [appMenu addItemWithTitle:@"Quit FSR 4" action:@selector(terminate:) keyEquivalent:@"q"];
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

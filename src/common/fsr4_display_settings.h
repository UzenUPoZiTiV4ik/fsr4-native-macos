// SPDX-License-Identifier: MIT
#pragma once
#ifdef __cplusplus
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// Separate from panel.conf and fg-settings.conf: display sync, FPS limiting,
// and anisotropic filtering can be toggled live without resetting FSR 4 or ANR.
namespace fsr4_display {

enum class VSyncMode { Game = 0, ForceOn = 1, ForceOff = 2 };

// fpsLimit: 0 = Off, -1 = Auto VRR (ProMotion / FreeSync Reflex curve), 20..360 = fixed FPS cap.
constexpr int kFpsOff = 0;
constexpr int kFpsAutoVrr = -1;
constexpr int kFpsMin = 20;
constexpr int kFpsMax = 360;

inline const char *vsync_name(VSyncMode mode) {
    if (mode == VSyncMode::ForceOn) return "on";
    if (mode == VSyncMode::ForceOff) return "off";
    return "game";
}

inline bool parse_vsync(const std::string &value, VSyncMode &mode) {
    if (value == "game" || value == "default" || value == "auto") { mode = VSyncMode::Game; return true; }
    if (value == "on" || value == "force_on" || value == "1" || value == "true") { mode = VSyncMode::ForceOn; return true; }
    if (value == "off" || value == "force_off" || value == "0" || value == "false") { mode = VSyncMode::ForceOff; return true; }
    return false;
}

inline bool parse_fps_limit(const std::string &value, int &fps) {
    if (value == "off" || value == "0" || value == "none") { fps = kFpsOff; return true; }
    if (value == "auto" || value == "vrr" || value == "auto_vrr" || value == "-1") { fps = kFpsAutoVrr; return true; }
    char *end = nullptr;
    long parsed = std::strtol(value.c_str(), &end, 10);
    if (!end || *end != '\0' || parsed < kFpsMin || parsed > kFpsMax) return false;
    fps = (int)parsed;
    return true;
}

inline std::string fps_limit_name(int fps) {
    if (fps == kFpsAutoVrr) return "auto_vrr";
    if (fps <= 0) return "off";
    return std::to_string(std::clamp(fps, kFpsMin, kFpsMax));
}

inline bool parse_anisotropy(const std::string &value, int &aniso) {
    if (value == "0" || value == "off" || value == "game") { aniso = 0; return true; }
    if (value == "1" || value == "on" || value == "true" || value == "16") { aniso = 16; return true; }
    if (value == "2" || value == "4" || value == "8") { aniso = std::atoi(value.c_str()); return true; }
    return false;
}

// Reflex / Blur Busters VRR target: R - max(2, R^2 / 3600), floored.
// 60 Hz -> 58, 75 Hz -> 73, 120 Hz -> 116, 144 Hz -> 138, 165 Hz -> 157, 240 Hz -> 224.
inline int auto_vrr_fps(double refreshHz) {
    if (!std::isfinite(refreshHz) || refreshHz < 30.0 || refreshHz > 480.0) refreshHz = 60.0;
    const double margin = std::max(2.0, (refreshHz * refreshHz) / 3600.0);
    return std::clamp((int)std::floor(refreshHz - margin), kFpsMin, kFpsMax);
}

inline int effective_fps_cap(int fpsLimit, double refreshHz) {
    if (fpsLimit == kFpsAutoVrr) return auto_vrr_fps(refreshHz);
    if (fpsLimit >= kFpsMin && fpsLimit <= kFpsMax) return fpsLimit;
    return 0;
}

// Auto VRR engages VSync automatically unless the user explicitly forced VSync Off.
inline VSyncMode effective_vsync(VSyncMode vsync, int fpsLimit) {
    if (vsync == VSyncMode::Game && fpsLimit == kFpsAutoVrr) return VSyncMode::ForceOn;
    return vsync;
}

inline std::string trim(std::string value) {
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    return value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
}

struct Settings {
    bool exists = false;
    bool valid = false;
    VSyncMode vsync = VSyncMode::Game;
    int fpsLimit = kFpsOff;
    int anisotropy = 0;
};

inline Settings parse_settings(const std::string &text) {
    Settings result;
    result.exists = true;
    bool sawSchema = false;
    bool sawAny = false;
    size_t begin = 0;
    while (begin < text.size()) {
        size_t end = text.find('\n', begin);
        if (end == std::string::npos) end = text.size();
        auto line = trim(text.substr(begin, end - begin));
        begin = end + 1;
        if (line.empty() || line[0] == '#') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) return result;
        const auto key = trim(line.substr(0, eq));
        const auto value = trim(line.substr(eq + 1));
        if (key == "schema") {
            if (value != "fsr4.display.settings.v1") return result;
            sawSchema = true;
        } else if (key == "vsync") {
            if (!parse_vsync(value, result.vsync)) return result;
            sawAny = true;
        } else if (key == "fps_limit") {
            if (!parse_fps_limit(value, result.fpsLimit)) return result;
            sawAny = true;
        } else if (key == "anisotropy") {
            if (!parse_anisotropy(value, result.anisotropy)) return result;
            sawAny = true;
        } else {
            return result;
        }
    }
    result.valid = sawSchema || sawAny;
    return result;
}

inline Settings read_settings(const std::string &path) {
    Settings result;
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return result;
    result.exists = true;
    struct stat st = {};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 4096) {
        close(fd);
        return result;
    }
    std::string text(size_t(st.st_size), '\0');
    size_t done = 0;
    while (done < text.size()) {
        ssize_t n = read(fd, text.data() + done, text.size() - done);
        if (n <= 0) { close(fd); return result; }
        done += size_t(n);
    }
    close(fd);
    if (text.find('\0') != std::string::npos) return result;
    return parse_settings(text);
}

inline bool write_settings(const std::string &path, VSyncMode vsync, int fpsLimit, int anisotropy) {
    if (vsync != VSyncMode::Game && vsync != VSyncMode::ForceOn && vsync != VSyncMode::ForceOff) return false;
    if (fpsLimit != kFpsOff && fpsLimit != kFpsAutoVrr && (fpsLimit < kFpsMin || fpsLimit > kFpsMax)) return false;
    if (anisotropy != 0 && anisotropy != 2 && anisotropy != 4 && anisotropy != 8 && anisotropy != 16) return false;
    const std::string temporary = path + ".tmp." + std::to_string(getpid());
    int fd = open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    FILE *file = fdopen(fd, "w");
    if (!file) { close(fd); unlink(temporary.c_str()); return false; }
    bool ok = std::fprintf(file,
                           "schema=fsr4.display.settings.v1\nvsync=%s\nfps_limit=%s\nanisotropy=%d\n",
                           vsync_name(vsync), fps_limit_name(fpsLimit).c_str(), anisotropy) > 0;
    if (fclose(file)) ok = false;
    if (!ok || rename(temporary.c_str(), path.c_str())) {
        unlink(temporary.c_str());
        return false;
    }
    return true;
}

// Steam and its overlay draw their own frames in the same bottle as the game.
inline bool is_steam_helper(std::string process) {
    std::transform(process.begin(), process.end(), process.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    for (const char *helper : {"steam.exe", "steamwebhelper.exe", "steamservice.exe",
                               "gameoverlayui.exe", "gameoverlayui64.exe"}) {
        if (process == helper) return true;
    }
    return false;
}

// Every process in a bottle shares one status file. Only the one drawing the
// game may write it, and only while its measured FPS is still current.
constexpr uint64_t kPresentingWindowNs = 2000000000ULL;

inline bool owns_display_status(const std::string &process, uint64_t lastPresentNs, uint64_t nowNs) {
    if (lastPresentNs == 0 || is_steam_helper(process)) return false;
    return nowNs <= lastPresentNs || nowNs - lastPresentNs <= kPresentingWindowNs;
}

inline std::string settings_path(const char *root, const char *overridePath) {
    if (overridePath && *overridePath) return !std::strcmp(overridePath, "none") ? "" : overridePath;
    return root && *root ? std::string(root) + "/dist/crossover/display-settings.conf" : "";
}

} // namespace fsr4_display

extern "C" {
#endif
void fsr4_display_refresh_settings(void);
void fsr4_display_attach_device(void *device);
double fsr4_display_refresh_hz(void);
#ifdef __cplusplus
}
#endif

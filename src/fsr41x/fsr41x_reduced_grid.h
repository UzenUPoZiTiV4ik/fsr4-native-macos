// SPDX-License-Identifier: MIT
// Host policy and GPU constants shared by the reduced-grid paths.
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>

namespace fsr41x_rg {

constexpr float kMinGridDiv = 2.25f;
constexpr float kMaxGridDiv = 3.5f;
constexpr float kDefaultGridDiv = 3.0f;
constexpr float kDefaultLite1080GridDiv = 2.75f;
constexpr float kMinFilterWidth = 1.0f;
constexpr float kMaxFilterWidth = 1.6f;
constexpr float kDefaultFilterWidth = 1.2f;
constexpr float kCoarseFilterWidth = 1.35f;
constexpr float kDefaultMotionClampGate = 0.08f;

struct Config {
    bool enabled = false;
    float gridDiv = 0.0f;      // 0 = auto
    float filterWidth = 0.0f;  // 0 = auto
    uint32_t frameSkip = 0;    // 0 = off; 2, 3 or 4 = skip one in N
    bool depth5Tap = true;     // Center + 4 corners instead of 3x3
    bool history5Tap = true;   // Catmull-Rom cross instead of 9 taps
    bool useColorTile = false; // Threadgroup color cache in the final pass
};

inline bool valid_grid_div(float value) {
    return value == 0.0f || (value >= kMinGridDiv && value <= kMaxGridDiv);
}

inline bool valid_filter_width(float value) {
    return value == 0.0f || (value >= kMinFilterWidth && value <= kMaxFilterWidth);
}

inline bool valid_frame_skip(uint32_t value) {
    return value == 0 || (value >= 2 && value <= 4);
}

inline float clamp_grid_div(float value) {
    if (value == 0.0f || !std::isfinite(value)) return 0.0f;
    return std::clamp(value, kMinGridDiv, kMaxGridDiv);
}

inline float clamp_filter_width(float value) {
    if (value == 0.0f || !std::isfinite(value)) return 0.0f;
    return std::clamp(value, kMinFilterWidth, kMaxFilterWidth);
}

inline uint32_t sanitize_frame_skip(int value) {
    return value >= 2 && value <= 4 ? uint32_t(value) : 0u;
}

namespace detail {
// Consume the whole CLI/env value, leaving the caller's setting intact on failure.
template <typename T>
inline bool parse_setting(const std::string &text, T &out, bool (*valid)(T)) {
    T value{};
    const char *end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !valid(value)) return false;
    out = value;
    return true;
}
} // namespace detail

inline bool parse_grid_div(const std::string &text, float &out) {
    return detail::parse_setting(text, out, valid_grid_div);
}

inline bool parse_filter_width(const std::string &text, float &out) {
    return detail::parse_setting(text, out, valid_filter_width);
}

inline bool parse_frame_skip(const std::string &text, uint32_t &out) {
    return detail::parse_setting(text, out, valid_frame_skip);
}

struct Geometry {
    bool active = false;
    bool ultraPerformance = false;
    uint32_t gw = 0, gh = 0; // Neural half-resolution cells, in groups of four
    uint32_t iw = 0, ih = 0; // Virtual PRE/network output, 2x the cell dimensions
    int netTier = 0;
    float effectiveDiv = 0.0f;
    float effectiveKu = 1.0f;
    const char *fallbackReason = "";
};

inline bool eligible(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                     int colorspace, bool modelLite, const char **reason = nullptr, bool lowResMV = true) {
    const char *failure = nullptr;
    if (!rw || !rh || ow < 8 || oh < 8) {
        failure = "invalid render or output dimensions";
    } else if (!lowResMV) {
        // Stock PRE would index the output-resolution vectors with its virtual grid coordinates.
        failure = "output-resolution motion vectors";
    } else if (colorspace != 0) {
        failure = "non-linear colorspace";
    } else if (ow > 3840 || oh > 2160) {
        failure = "output above 3840x2160";
    } else if (float(ow) < 1.499f * float(rw) || float(oh) < 1.499f * float(rh)) {
        failure = "render size above two thirds of output (native AA)";
    } else if (modelLite && float(ow) >= 2.986f * float(rw)) {
        failure = "Ultra Performance with Lite model";
    }
    if (reason) *reason = failure ? failure : "";
    return !failure;
}

inline uint32_t round_to_4(float value) {
    return uint32_t(std::max<long>(4L, std::lround(value / 4.0f) * 4L));
}

inline Geometry compute(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                        int colorspace, bool modelLite, const Config &cfg, bool lowResMV = true) {
    Geometry geom;
    if (!cfg.enabled || !eligible(rw, rh, ow, oh, colorspace, modelLite, &geom.fallbackReason, lowResMV)) {
        return geom;
    }

    const bool lite1080 = modelLite && ow <= 1920;
    const float autoDiv = lite1080 ? kDefaultLite1080GridDiv : kDefaultGridDiv;
    const bool manualDiv = cfg.gridDiv >= kMinGridDiv && cfg.gridDiv <= kMaxGridDiv;
    const float div = manualDiv ? cfg.gridDiv : autoDiv;
    geom.active = true;
    geom.ultraPerformance = !modelLite && float(ow) >= 2.986f * float(rw);
    geom.effectiveDiv = div;

    if (geom.ultraPerformance) {
        geom.gw = std::max(4u, (rw + 2u) & ~3u);
        geom.gh = std::max(4u, (rh + 2u) & ~3u);
        geom.effectiveKu = 1.0f;
    } else {
        geom.gw = round_to_4(float(ow) / div);
        geom.gh = round_to_4(float(oh) / div);
        const bool wide = div > 3.01f || (lite1080 && div >= 2.95f);
        const bool manualKu = cfg.filterWidth >= kMinFilterWidth && cfg.filterWidth <= kMaxFilterWidth;
        const float autoKu = wide ? kCoarseFilterWidth : kDefaultFilterWidth;
        geom.effectiveKu = manualKu ? cfg.filterWidth : autoKu;
    }

    // Bound the cells before doubling. The eligible output already fits the 2160 tier.
    geom.gw = std::min(geom.gw, std::max(4u, (ow / 2u) & ~3u));
    geom.gh = std::min(geom.gh, std::max(4u, (oh / 2u) & ~3u));
    geom.iw = 2u * geom.gw;
    geom.ih = 2u * geom.gh;
    geom.netTier = geom.iw <= 1920 && geom.ih <= 1080 ? 1080 : 2160;
    return geom;
}

inline bool should_skip(const Config &cfg, const Geometry &geom, bool reset,
                        uint32_t rw, uint32_t rh, uint32_t prevRw, uint32_t prevRh,
                        uint32_t ow, uint32_t oh, uint32_t framesSinceReset, bool exposureStable) {
    if (!geom.active || geom.ultraPerformance || cfg.frameSkip < 2 || cfg.frameSkip > 4) return false;
    if (reset || !exposureStable || rw != prevRw || rh != prevRh) return false;
    if (ow > 2ull * rw && oh > 2ull * rh) return false;
    return framesSinceReset % cfg.frameSkip == cfg.frameSkip - 1u;
}

struct RgPrepareConstants {
    uint32_t renderWidth, renderHeight;
    float preExposure;
    uint32_t autoExposure;
};

struct RgHeadsConstants {
    uint32_t gridWidth, gridHeight, scratchBaseByte, scratchRowBytes;
};

// Scalar arrays mirror Metal float4/float2 storage; retain the vector alignment.
struct alignas(16) RgHeadsTable {
    float weights[128 * 4];
    int32_t biases[32];
    float scaleLog2E;
    uint32_t pad[3];
};

struct alignas(8) RgFinalConstants {
    uint32_t outputWidth, outputHeight, renderWidth, renderHeight;
    float jitter[2];
    float mvScale[2];
    float kuScale[2];
    float preExposure, previousPreExposure, motionClampGate;
    uint32_t reset;
    float jitterCancel[2];
    uint32_t mvWidth, mvHeight, pad[2];
};

struct alignas(8) RgWarpConstants {
    uint32_t gridOutWidth, gridOutHeight, renderWidth, renderHeight;
    float mvScale[2];
    float jitterCancel[2];
    uint32_t mvWidth, mvHeight, pad[2];
};

static_assert(sizeof(RgPrepareConstants) == 16 && alignof(RgPrepareConstants) == 4);
static_assert(sizeof(RgHeadsConstants) == 16 && alignof(RgHeadsConstants) == 4);
static_assert(sizeof(RgHeadsTable) == 2192 && alignof(RgHeadsTable) == 16);
static_assert(sizeof(RgFinalConstants) == 80 && alignof(RgFinalConstants) == 8);
static_assert(sizeof(RgWarpConstants) == 48 && alignof(RgWarpConstants) == 8);

} // namespace fsr41x_rg

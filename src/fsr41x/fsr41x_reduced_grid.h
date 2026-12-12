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
constexpr float kMaxGridDiv = 5.0f;
constexpr float kDefaultGridDiv = 3.0f;
constexpr float kDefaultLite1080GridDiv = 2.75f;
constexpr float kDefaultNativeAAGridDiv = 2.5f;
constexpr float kMinFilterWidth = 1.0f;
constexpr float kMaxFilterWidth = 1.6f;
constexpr float kDefaultFilterWidth = 1.2f;
constexpr float kCoarseFilterWidth = 1.35f;
constexpr float kDefaultMotionClampGate = 0.08f;
constexpr float kFastHistoryStoreBias = 0.00034f;
constexpr uint32_t kMaxOutputWidth = 5760u;
constexpr uint32_t kMaxOutputHeight = 3240u;
constexpr uint32_t kMaxGridWidth = 1916u;
constexpr uint32_t kMaxGridHeight = 1080u;
constexpr uint32_t kSkipRuleGhost = 1u;
constexpr uint32_t kSkipRuleParticle = 2u;
constexpr uint32_t kSkipRuleLightMask = kSkipRuleGhost;
constexpr uint32_t kSkipRuleFullMask = kSkipRuleGhost | kSkipRuleParticle;

struct Config {
    bool enabled = false;
    float gridDiv = 0.0f;      // 0 = auto
    float filterWidth = 0.0f;  // 0 = auto
    uint32_t frameSkip = 0;    // 0 = off; 2, 3 or 4 = skip one in N
    bool fastHistory = true;   // 10-bit RGB10A2 history (beta 2 default)
    uint32_t skipRules = 0;    // 0 = auto, 1 = full (ghost+particle), 2 = light (ghost only)
    bool depth5Tap = true;     // Center + 4 corners instead of 3x3
    bool history5Tap = false;  // Opt in to the cross instead of the shipping 9 taps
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

inline bool valid_skip_rules(uint32_t value) {
    return value <= 2u;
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

inline uint32_t sanitize_skip_rules(int value) {
    return value >= 0 && value <= 2 ? uint32_t(value) : 0u;
}

inline uint32_t resolve_skip_rule_mask(uint32_t skipRules, bool preferLight) {
    const bool light = skipRules == 2u || (skipRules == 0u && preferLight);
    return light ? kSkipRuleLightMask : kSkipRuleFullMask;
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

inline bool parse_skip_rules(const std::string &text, uint32_t &out) {
    if (text == "auto") { out = 0u; return true; }
    if (text == "full") { out = 1u; return true; }
    if (text == "light") { out = 2u; return true; }
    return detail::parse_setting(text, out, valid_skip_rules);
}

struct Geometry {
    bool active = false;
    bool ultraPerformance = false;
    bool nativeAA = false;
    bool coarsenedAbove4K = false;
    bool nonLinear = false;
    bool fastHistory = false;
    bool usePreTonemapped = false;
    uint32_t gw = 0, gh = 0; // Logical neural cells, including partial deep-level tiles
    uint32_t iw = 0, ih = 0; // Virtual PRE/network output, 2x the cell dimensions
    int netTier = 0;
    float effectiveDiv = 0.0f;
    float effectiveKu = 1.0f;
    const char *fallbackReason = "";
};

inline bool eligible(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                     int colorspace, bool modelLite, const char **reason = nullptr,
                     bool lowResMV = true, uint32_t frameSkip = 0u, bool jitteredMV = false) {
    (void)modelLite;
    (void)frameSkip;
    const char *failure = nullptr;
    const bool ultraPerformance = rw > 0u && float(ow) >= 2.986f * float(rw);
    if (!rw || !rh || ow < 8 || oh < 8 || rw > ow || rh > oh) {
        failure = "invalid render or output dimensions";
    } else if (!lowResMV && jitteredMV) {
        failure = "display-resolution motion vectors with jitter cancellation";
    } else if (colorspace != 0 && colorspace != 1) {
        failure = "non-linear color input (sRGB / PQ)";
    } else if (ow > kMaxOutputWidth || oh > kMaxOutputHeight) {
        failure = "output above 5760x3240";
    } else if (ultraPerformance && (rw > kMaxGridWidth || rh > kMaxGridHeight)) {
        failure = "Ultra Performance render above 1916x1080";
    }
    if (reason) *reason = failure ? failure : "";
    return !failure;
}

inline uint32_t round_to_4(float value) {
    return uint32_t(std::max<long>(4L, std::lround(value / 4.0f) * 4L));
}

inline bool use_pretonemapped(uint32_t uw, uint32_t uh, uint32_t rw, uint32_t rh, int colorspace = 0) {
    if (colorspace != 0 || (uw == rw && uh == rh)) return false;
    return uw <= 2560u && !(uw > 2ull * rw && uh > 2ull * rh);
}

inline Geometry compute(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                        int colorspace, bool modelLite, const Config &cfg,
                        bool lowResMV = true, bool jitteredMV = false) {
    Geometry geom;
    if (!cfg.enabled || !eligible(rw, rh, ow, oh, colorspace, modelLite, &geom.fallbackReason,
                                  lowResMV, cfg.frameSkip, jitteredMV)) {
        return geom;
    }

    const bool nativeAA = rw == ow && rh == oh;
    const bool lite1080 = modelLite && ow <= 1920;
    const float autoDiv = nativeAA ? kDefaultNativeAAGridDiv : lite1080 ? kDefaultLite1080GridDiv : kDefaultGridDiv;
    const bool manualDiv = cfg.gridDiv >= kMinGridDiv && cfg.gridDiv <= kMaxGridDiv;
    const float div = manualDiv ? cfg.gridDiv : autoDiv;
    geom.active = true;
    geom.ultraPerformance = float(ow) >= 2.986f * float(rw);
    geom.nativeAA = nativeAA;
    geom.nonLinear = colorspace == 1;
    geom.fastHistory = cfg.fastHistory;
    geom.usePreTonemapped = use_pretonemapped(ow, oh, rw, rh, colorspace);
    geom.effectiveDiv = div;

    if (geom.ultraPerformance) {
        geom.gw = rw;
        geom.gh = rh;
        geom.effectiveKu = 1.0f;
    } else {
        geom.gw = div == 3.0f ? (ow + 1u) / 3u : round_to_4(float(ow) / div);
        geom.gh = div == 3.0f ? (oh + 1u) / 3u : round_to_4(float(oh) / div);
        if (geom.gw > kMaxGridWidth || geom.gh > kMaxGridHeight) {
            // Above 4K (or fine manual grid): coarsen until it fits the 4K tier scratch buffers.
            const float dd = std::max(float(ow) / float(kMaxGridWidth), float(oh) / float(kMaxGridHeight));
            geom.gw = std::max(4u, uint32_t(float(ow) / dd / 4.0f) * 4u);
            geom.gh = std::max(4u, uint32_t(float(oh) / dd / 4.0f) * 4u);
            geom.coarsenedAbove4K = true;
            geom.effectiveDiv = float(ow) / float(geom.gw);
        }
        const bool wide = div > 3.01f || (lite1080 && div >= 2.95f);
        const bool manualKu = cfg.filterWidth >= kMinFilterWidth && cfg.filterWidth <= kMaxFilterWidth;
        const float autoKu = wide ? kCoarseFilterWidth : kDefaultFilterWidth;
        geom.effectiveKu = manualKu ? cfg.filterWidth : autoKu;
    }

    // PRE works in 2x2 quads; deeper tensor levels round up independently.
    geom.iw = 2u * geom.gw;
    geom.ih = 2u * geom.gh;
    geom.netTier = geom.iw <= 1920 && geom.ih <= 1080 ? 1080 : 2160;
    return geom;
}

// Seven output steps span at most 4 2/3 render pixels at Quality.
// Rounding adds at most one, so an 8-wide tile covers all centers plus
// a one-pixel halo on each side. Keep the measured grid and filter defaults.
inline bool inline_resolve(const Config &cfg, const Geometry &g, uint32_t rw, uint32_t rh,
                           uint32_t ow, uint32_t oh) {
    auto quality = [](uint32_t input, uint32_t output) {
        return 3ull * input <= 2ull * output && 2ull * output - 3ull * input <= 3;
    };
    return g.active && g.usePreTonemapped && !cfg.frameSkip && !cfg.useColorTile &&
           !cfg.history5Tap && cfg.gridDiv == 0 && cfg.filterWidth == 0 &&
           // Bound the positive cross-term exponent even on tiny grids.
           g.iw * g.effectiveKu <= 1.5f * rw && g.ih * g.effectiveKu <= 1.5f * rh &&
           quality(rw, ow) && quality(rh, oh);
}

inline bool should_skip(const Config &cfg, const Geometry &geom, bool reset,
                        uint32_t rw, uint32_t rh, uint32_t prevRw, uint32_t prevRh,
                        uint32_t ow, uint32_t oh, uint32_t framesSinceReset, bool exposureStable) {
    (void)ow;
    (void)oh;
    if (!geom.active || cfg.frameSkip < 2 || cfg.frameSkip > 4) return false;
    if (reset || !exposureStable || rw != prevRw || rh != prevRh) return false;
    return framesSinceReset % cfg.frameSkip == cfg.frameSkip - 1u;
}

struct RgMotionDisplayConstants {
    uint32_t renderWidth, renderHeight, outputWidth, outputHeight;
};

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

struct alignas(16) RgHeadsMppTable {
    int8_t weights[16][32];
    int32_t biases[32];
    float scaleLog2E;
    uint32_t pad[3];
};

static_assert(sizeof(RgHeadsMppTable) == 656 && alignof(RgHeadsMppTable) == 16);

// Repack the existing stock table in memory. The stock float dot products
// are exact when every input, weight, bias and partial sum is an exact int.
inline bool pack_mpp_heads(const RgHeadsTable &source, RgHeadsMppTable &out) {
    if (!std::isfinite(source.scaleLog2E) || source.scaleLog2E <= 0.0f) return false;
    RgHeadsMppTable packed{};
    for (unsigned channel = 0; channel < 32; ++channel) {
        const int64_t bias = source.biases[channel];
        int64_t bound = bias < 0 ? -bias : bias;
        for (unsigned input = 0; input < 16; ++input) {
            const float value = source.weights[channel * 16u + input];
            if (!(value >= -128.0f && value <= 127.0f) || value != std::trunc(value)) return false;
            const int32_t weight = int32_t(value);
            bound += 128 * (weight < 0 ? -weight : weight);
            packed.weights[input][channel] = int8_t(weight);
        }
        if (bound > (1 << 24)) return false;
        packed.biases[channel] = source.biases[channel];
    }
    packed.scaleLog2E = source.scaleLog2E;
    out = packed;
    return true;
}

struct alignas(8) RgFinalConstants {
    uint32_t outputWidth, outputHeight, renderWidth, renderHeight;
    float jitter[2];
    float mvScale[2];
    float kuScale[2];
    float preExposure, previousPreExposure, motionClampGate;
    uint32_t reset;
    float jitterCancel[2];
    uint32_t mvWidth, mvHeight;
    float historyStoreBias;
    uint32_t skipRuleMask;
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

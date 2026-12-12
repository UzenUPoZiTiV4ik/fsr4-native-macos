// SPDX-License-Identifier: MIT
#include "fsr41x_reduced_grid.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string_view>

namespace {
using namespace fsr41x_rg;

static_assert(sizeof(RgMotionDisplayConstants) == 16 && alignof(RgMotionDisplayConstants) == 4);
static_assert(sizeof(RgPrepareConstants) == 16 && alignof(RgPrepareConstants) == 4);
static_assert(sizeof(RgHeadsConstants) == 16 && alignof(RgHeadsConstants) == 4);
static_assert(sizeof(RgHeadsTable) == 2192 && alignof(RgHeadsTable) == 16);
static_assert(sizeof(RgFinalConstants) == 80 && alignof(RgFinalConstants) == 8);
static_assert(sizeof(RgWarpConstants) == 48 && alignof(RgWarpConstants) == 8);
static_assert(offsetof(RgPrepareConstants, preExposure) == 8);
static_assert(offsetof(RgHeadsConstants, scratchBaseByte) == 8);
static_assert(offsetof(RgHeadsTable, biases) == 2048);
static_assert(offsetof(RgHeadsTable, scaleLog2E) == 2176);
static_assert(offsetof(RgFinalConstants, jitter) == 16);
static_assert(offsetof(RgFinalConstants, mvScale) == 24);
static_assert(offsetof(RgFinalConstants, kuScale) == 32);
static_assert(offsetof(RgFinalConstants, preExposure) == 40);
static_assert(offsetof(RgFinalConstants, motionClampGate) == 48);
static_assert(offsetof(RgFinalConstants, reset) == 52);
static_assert(offsetof(RgFinalConstants, jitterCancel) == 56);
static_assert(offsetof(RgFinalConstants, mvWidth) == 64);
static_assert(offsetof(RgFinalConstants, historyStoreBias) == 72);
static_assert(offsetof(RgFinalConstants, skipRuleMask) == 76);
static_assert(offsetof(RgWarpConstants, mvScale) == 16);
static_assert(offsetof(RgWarpConstants, jitterCancel) == 24);
static_assert(offsetof(RgWarpConstants, mvWidth) == 32);

void check(bool passed, const char *what) {
    if (!passed) {
        std::fprintf(stderr, "Reduced-grid test failed: %s\n", what);
        std::exit(1);
    }
}

void test_mpp_heads_table() {
    RgHeadsTable original{};
    original.scaleLog2E = 0.001f;
    for (unsigned channel = 0; channel < 32; ++channel) {
        original.biases[channel] = int32_t(channel) - 16;
        for (unsigned input = 0; input < 16; ++input)
            original.weights[channel * 16 + input] = float(int32_t((channel * 17 + input) & 255u) - 128);
    }
    RgHeadsMppTable packed{};
    check(pack_mpp_heads(original, packed), "pack exact signed CT2D weights");
    check(packed.scaleLog2E == original.scaleLog2E, "keep CT2D scale");
    for (unsigned channel = 0; channel < 32; ++channel) {
        check(packed.biases[channel] == original.biases[channel], "keep phase and channel biases");
        for (unsigned input = 0; input < 16; ++input)
            check(packed.weights[input][channel] == original.weights[channel * 16 + input], "transpose CT2D rows");
    }
    original.weights[0] = 0.5f;
    check(!pack_mpp_heads(original, packed), "reject fractional weights");
    original.weights[0] = -128.0f;
    original.biases[0] = std::numeric_limits<int32_t>::min();
    check(!pack_mpp_heads(original, packed), "reject dot product outside exact FP32 range");
}

void test_settings() {
    const Config cfg;
    check(!cfg.enabled && cfg.gridDiv == 0 && cfg.filterWidth == 0 && cfg.frameSkip == 0, "default settings");
    check(cfg.fastHistory && cfg.skipRules == 0, "beta 2 fast history and skip rules defaults");
    check(cfg.depth5Tap && !cfg.history5Tap && !cfg.useColorTile, "shipping D5/H9 sampling");
    check(kDefaultMotionClampGate == 0.08f && kFastHistoryStoreBias == 0.00034f, "motion clamp & fast history bias");

    auto check_range = [](float min, float mid, float max, auto valid, auto clamp, auto parse) {
        const float below = std::nextafter(min, 0.0f);
        const float above = std::nextafter(max, 10.0f);
        for (float value : {0.0f, min, mid, max}) {
            check(valid(value) && clamp(value) == value, "valid setting changed");
            float result = -1.0f;
            check(parse(std::to_string(value), result) && result == value, "valid float parse");
        }
        check(!valid(below) && clamp(below) == min, "lower range limit");
        check(!valid(above) && clamp(above) == max, "upper range limit");
        for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            check(!valid(value) && clamp(value) == 0.0f, "non-finite float");
        }
        for (const char *text : {"", " ", " 0", "0 ", "0x", "-1", "0.5", "6", "nan", "inf", "1e99", "1e-99"}) {
            float result = mid;
            check(!parse(text, result) && result == mid, "bad float parse changed setting");
        }
        float result = mid;
        check(!parse(std::string("0\0x", 3), result) && result == mid, "embedded NUL in float");
    };
    check_range(2.25f, 3.0f, 5.0f, valid_grid_div, clamp_grid_div, parse_grid_div);
    check_range(1.0f, 1.2f, 1.6f, valid_filter_width, clamp_filter_width, parse_filter_width);

    for (uint32_t skip : {0u, 2u, 3u, 4u}) {
        check(valid_frame_skip(skip) && sanitize_frame_skip(int(skip)) == skip, "valid frame skip");
        uint32_t result = 99;
        check(parse_frame_skip(std::to_string(skip), result) && result == skip, "valid frame skip parse");
    }
    for (int skip : {-1, 1, 5, 200}) {
        check(!valid_frame_skip(uint32_t(skip)) && sanitize_frame_skip(skip) == 0, "invalid frame skip");
    }
    for (const char *text : {"", "1", "5", "-2", "2.0", "3x", "2 ", "4294967296"}) {
        uint32_t result = 3;
        check(!parse_frame_skip(text, result) && result == 3, "bad frame skip parse changed setting");
    }

    for (uint32_t rules : {0u, 1u, 2u}) {
        check(valid_skip_rules(rules) && sanitize_skip_rules(int(rules)) == rules, "valid skip rules");
        uint32_t result = 99;
        check(parse_skip_rules(std::to_string(rules), result) && result == rules, "numeric skip rules parse");
    }
    {
        uint32_t parsed = 99;
        check(parse_skip_rules("auto", parsed) && parsed == 0u, "auto skip rules");
        check(parse_skip_rules("full", parsed) && parsed == 1u, "full skip rules");
        check(parse_skip_rules("light", parsed) && parsed == 2u, "light skip rules");
        for (const char *bad : {"", "3", "-1", "FULL", "auto ", "other"}) {
            uint32_t keep = 1u;
            check(!parse_skip_rules(bad, keep) && keep == 1u, "bad skip rules parse");
        }
        check(!valid_skip_rules(3u) && sanitize_skip_rules(9) == 0u && sanitize_skip_rules(-1) == 0u, "invalid skip rules");
        check(resolve_skip_rule_mask(0u, false) == kSkipRuleFullMask, "auto full mask");
        check(resolve_skip_rule_mask(0u, true) == kSkipRuleLightMask, "auto light mask");
        check(resolve_skip_rule_mask(1u, true) == kSkipRuleFullMask, "explicit full mask");
        check(resolve_skip_rule_mask(2u, false) == kSkipRuleLightMask, "explicit light mask");
    }
}

void test_eligibility() {
    Config cfg;
    const Geometry disabled = compute(960, 540, 1920, 1080, 0, true, cfg);
    check(!disabled.active && disabled.netTier == 0 && !*disabled.fallbackReason, "opt-in only");
    cfg.enabled = true;

    auto reject = [&](uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, int colorspace,
                      bool lite, std::string_view expectedReason, bool lowResMV = true,
                      uint32_t frameSkip = 0u, bool jitteredMV = false) {
        const char *reason = nullptr;
        check(!eligible(rw, rh, ow, oh, colorspace, lite, &reason, lowResMV, frameSkip, jitteredMV), "unexpectedly eligible");
        check(reason && reason == expectedReason, "eligibility reason");
        Config local = cfg;
        local.frameSkip = frameSkip;
        const Geometry geom = compute(rw, rh, ow, oh, colorspace, lite, local, lowResMV, jitteredMV);
        check(!geom.active && geom.netTier == 0 && geom.iw == 0 && geom.ih == 0, "fallback geometry");
        check(geom.fallbackReason == expectedReason, "compute lost fallback reason");
    };
    const char *invalid = "invalid render or output dimensions";
    reject(0, 4, 8, 8, 0, false, invalid);
    reject(4, 0, 8, 8, 0, false, invalid);
    reject(4, 4, 7, 8, 0, false, invalid);
    reject(4, 4, 8, 7, 0, false, invalid);
    reject(1921, 1080, 1920, 1080, 0, true, invalid);
    reject(1920, 1081, 1920, 1080, 0, false, invalid);
    for (bool lite : {false, true}) {
        check(eligible(1280, 720, 1920, 1080, 0, lite, nullptr, false, 0u, false),
              "beta 3 display-resolution MV eligible");
        check(eligible(1280, 720, 1920, 1080, 0, lite, nullptr, true, 0u, true),
              "beta 3 jittered MV eligible");
        reject(1280, 720, 1920, 1080, 0, lite,
               "display-resolution motion vectors with jitter cancellation", false, 0u, true);
    }
    check(eligible(960, 540, 1920, 1080, 1, true), "beta 2 non-linear colorspace eligible");
    check(eligible(960, 540, 1920, 1080, 1, false), "beta 2 non-linear Full eligible");
    reject(960, 540, 1920, 1080, 2, true, "non-linear color input (sRGB / PQ)");
    reject(960, 540, 1920, 1080, 3, false, "non-linear color input (sRGB / PQ)");
    check(eligible(2560, 1440, 5120, 2880, 0, false), "beta 2 5K output eligible");
    check(eligible(3840, 2160, 5760, 3240, 0, true), "beta 2 5760x3240 output eligible");
    reject(1920, 1080, 5761, 3240, 0, true, "output above 5760x3240");
    reject(1920, 1080, 5760, 3241, 0, false, "output above 5760x3240");
    reject(1920, 1080, 5760, 3240, 0, true, "Ultra Performance render above 1916x1080");
    reject(1917, 1080, 5751, 3240, 0, false, "Ultra Performance render above 1916x1080");

    // Beta 3 ANYR: any upscale ratio from Native AA (1.0x) upward works on both Lite and Full.
    check(eligible(1400, 788, 1920, 1080, 0, true), "beta 3 intermediate 1.37x Lite eligible");
    check(eligible(1000, 500, 1498, 750, 0, false), "beta 3 intermediate 1.49x Full eligible");
    check(eligible(1920, 1080, 1920, 1080, 0, false, nullptr, true, 0u), "beta 3 native AA Full eligible");
    check(eligible(1920, 1080, 1920, 1080, 0, true, nullptr, true, 0u), "beta 3 native AA Lite without skip eligible");
    check(eligible(1920, 1080, 1920, 1080, 0, true, nullptr, true, 2u), "beta 3 native AA Lite with skip eligible");
    check(eligible(640, 360, 1920, 1080, 0, true), "beta 2 Lite Ultra Performance eligible");
    check(eligible(1000, 500, 2986, 750, 0, true), "inclusive Lite UP cutoff");
    check(!compute(1000, 500, 2985, 750, 0, true, cfg).ultraPerformance, "below Lite UP cutoff");
    check(compute(1000, 500, 2986, 750, 0, true, cfg).ultraPerformance, "inclusive Lite UP flag");
    check(!compute(1000, 500, 2985, 750, 0, false, cfg).ultraPerformance, "below Full UP cutoff");
    check(compute(1000, 500, 2986, 750, 0, false, cfg).ultraPerformance, "inclusive Full UP cutoff");
}

void test_geometry() {
    struct Case {
        const char *name;
        uint32_t rw, rh, ow, oh;
        bool lite;
        uint32_t gw, gh, iw, ih;
        int tier;
        float div, ku;
        bool up = false;
    };
    const Case cases[] = {
        {"1080p Lite", 960, 540, 1920, 1080, true, 700, 392, 1400, 784, 1080, 2.75f, 1.2f},
        {"1080p Full", 960, 540, 1920, 1080, false, 640, 360, 1280, 720, 1080, 3.0f, 1.2f},
        {"1440p Lite", 1280, 720, 2560, 1440, true, 853, 480, 1706, 960, 1080, 3.0f, 1.2f},
        {"1440p Full", 1280, 720, 2560, 1440, false, 853, 480, 1706, 960, 1080, 3.0f, 1.2f},
        {"4K Lite", 1920, 1080, 3840, 2160, true, 1280, 720, 2560, 1440, 2160, 3.0f, 1.2f},
        {"4K Full", 1920, 1080, 3840, 2160, false, 1280, 720, 2560, 1440, 2160, 3.0f, 1.2f},
        {"small Lite", 64, 40, 128, 80, true, 48, 28, 96, 56, 1080, 2.75f, 1.2f},
        {"odd input and output", 273, 151, 551, 307, false, 184, 102, 368, 204, 1080, 3.0f, 1.2f},
        {"Steam Deck Lite", 640, 400, 1280, 800, true, 464, 292, 928, 584, 1080, 2.75f, 1.2f},
        {"Full UP", 640, 360, 1920, 1080, false, 640, 360, 1280, 720, 1080, 3.0f, 1.0f, true},
        {"Lite UP", 640, 360, 1920, 1080, true, 640, 360, 1280, 720, 1080, 2.75f, 1.0f, true},
        {"Full UP no rounding", 642, 362, 1920, 1080, false, 642, 362, 1284, 724, 1080, 3.0f, 1.0f, true},
        {"Full UP no height clamp", 10, 16, 32, 24, false, 10, 16, 20, 32, 1080, 3.0f, 1.0f, true},
        {"5K Lite", 2560, 1440, 5120, 2880, true, 1707, 960, 3414, 1920, 2160, 3.0f, 1.2f},
    };
    Config cfg;
    cfg.enabled = true;
    for (const Case &test : cases) {
        const Geometry geom = compute(test.rw, test.rh, test.ow, test.oh, 0, test.lite, cfg);
        check(geom.active && !*geom.fallbackReason && geom.ultraPerformance == test.up, test.name);
        check(geom.gw == test.gw && geom.gh == test.gh && geom.iw == test.iw && geom.ih == test.ih, test.name);
        check(geom.netTier == test.tier && geom.effectiveDiv == test.div && geom.effectiveKu == test.ku, test.name);
        check(geom.usePreTonemapped == use_pretonemapped(test.ow, test.oh, test.rw, test.rh), test.name);
        check(geom.fastHistory && !geom.nonLinear && !geom.nativeAA && !geom.coarsenedAbove4K, test.name);
    }

    // Beta 2: above-4K coarsening caps gw<=1916, gh<=1080 to fit tier 2160 scratch buffers.
    {
        const Geometry maxOut = compute(3840, 2160, 5760, 3240, 0, true, cfg);
        check(maxOut.active && maxOut.coarsenedAbove4K && maxOut.gw <= 1916 && maxOut.gh <= 1080
              && maxOut.netTier == 2160 && !maxOut.usePreTonemapped, "5760x3240 coarsening");
        Config fine = cfg;
        fine.gridDiv = 2.25f;
        const Geometry fine5k = compute(2560, 1440, 5120, 2880, 0, false, fine);
        check(fine5k.active && fine5k.coarsenedAbove4K && fine5k.gw == 1916 && fine5k.gh == 1076
              && fine5k.netTier == 2160, "5K fine divisor coarsening");
        Config natCfg = cfg;
        natCfg.frameSkip = 2;
        const Geometry nat = compute(1920, 1080, 1920, 1080, 0, true, natCfg);
        check(nat.active && nat.nativeAA && nat.gw == 768 && nat.gh == 432 && nat.iw == 1536 && nat.ih == 864
              && nat.netTier == 1080 && nat.effectiveDiv == 2.5f && nat.effectiveKu == 1.2f
              && !nat.usePreTonemapped, "native AA Lite geometry");
        const Geometry nl = compute(960, 540, 1920, 1080, 1, true, cfg);
        check(nl.active && nl.nonLinear && !nl.usePreTonemapped, "non-linear disables pretonemap");
    }

    auto tier = [&](uint32_t ow, uint32_t oh) { return compute(ow / 2, oh / 2, ow, oh, 0, false, cfg).netTier; };
    check(tier(2880, 1620) == 1080, "virtual output exactly 1920x1080");
    check(tier(2886, 1620) == 2160, "virtual width above 1920");
    check(tier(2880, 1626) == 2160, "virtual height above 1080");

    // Exercise every sub-eight-pixel remainder independently on each axis, including beta 3 coarse grids.
    for (float div : {2.25f, 2.75f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f}) {
        cfg.gridDiv = div;
        for (uint32_t ow = 16; ow <= 128; ++ow) {
            for (uint32_t oh = 16; oh <= 80; ++oh) {
                const Geometry geom = compute(ow / 2, oh / 2, ow, oh, 0, false, cfg);
                auto cells = [div](uint32_t size) {
                    if (div == 3.0f) return (size + 1u) / 3u;
                    return uint32_t(std::max<long>(4L, std::lround(float(size) / div / 4.0f) * 4L));
                };
                check(geom.active && geom.gw == cells(ow) && geom.gh == cells(oh), "upstream grid size");
                check(geom.iw == geom.gw * 2 && geom.ih == geom.gh * 2, "virtual size");
            }
        }
    }
}

void test_reversed_depth_ties() {
    // Quantized depth combinations include center, column and diagonal ties.
    // A zero also represents an out-of-bounds tap.
    for (int code = 0; code < 1024; ++code) {
        int d[5];
        int best = 0;
        for (int i = 0; i < 5; ++i) {
            d[i] = (code >> (2*i)) & 3;
            if (d[i] > d[best]) best = i;
        }
        int left = d[2] > d[1] ? 2 : 1;
        int right = d[4] > d[3] ? 4 : 3;
        int corner = d[right] > d[left] ? right : left;
        check((d[corner] > d[0] ? corner : 0) == best, "reversed depth tie order");
    }
}

void test_inline_resolve() {
    Config cfg;
    cfg.enabled = true;
    for (bool lite : {false, true}) {
        auto fits = [&](unsigned rw, unsigned rh, unsigned ow, unsigned oh, int cs = 0) {
            auto g = compute(rw, rh, ow, oh, cs, lite, cfg);
            return inline_resolve(cfg, g, rw, rh, ow, oh);
        };
        check(fits(1280, 720, 1920, 1080), "1080p Quality");
        check(fits(1706, 960, 2560, 1440), "1440p Quality");
        check(!fits(1281, 720, 1920, 1080), "over tile scale");
        check(!fits(960, 540, 1920, 1080), "Performance retains prepared color");
        check(!fits(1280, 720, 1920, 1080, 1), "nonlinear");
        check(!fits(2560, 1440, 3840, 2160), "direct 4K");
        cfg.frameSkip = 2;
        check(!fits(1280, 720, 1920, 1080), "skip cadence");
        cfg.frameSkip = 0;
        cfg.useColorTile = true;
        check(!fits(1280, 720, 1920, 1080), "explicit 16x16 tile");
        cfg.useColorTile = false;
        cfg.filterWidth = 1.6f;
        check(!fits(1280, 720, 1920, 1080), "custom filter");
        cfg.filterWidth = 0;
    }
    for (unsigned width : {1919u, 1920u, 2560u}) {
        float scale = float(width * 2 / 3) / float(width);
        for (float jitter : {-1.f, -.5f, 0.f, .5f, 1.f}) {
            auto center = [&](unsigned x) {
                return std::rint((scale * .5f - .5f) + scale * float(x) + jitter);
            };
            for (unsigned x = 0; x < width; ++x) {
                float offset = center(x) - center(x & ~7u);
                check(offset >= 0 && offset + 2 < 8, "inline halo fits");
            }
        }
    }
}

void test_pretonemapped() {
    check(use_pretonemapped(2560, 1440, 1280, 720), "inclusive 1440p / 2x boundary");
    check(!use_pretonemapped(2561, 1440, 1600, 900), "width above 2560");
    check(!use_pretonemapped(3840, 2160, 1920, 1080), "4K direct");
    check(!use_pretonemapped(384, 240, 128, 80), "Ultra Performance direct");
    check(!use_pretonemapped(1921, 1081, 960, 540), "both axes just over 2x");
    check(use_pretonemapped(1921, 1080, 960, 540), "only width above 2x");
    check(use_pretonemapped(1920, 1081, 960, 540), "only height above 2x");
    check(!use_pretonemapped(1920, 1080, 1920, 1080), "native AA direct");
    check(!use_pretonemapped(1920, 1080, 960, 540, 1), "non-linear direct");
}

void test_overrides() {
    Config cfg;
    cfg.enabled = true;
    auto at1080 = [&](bool lite) { return compute(960, 540, 1920, 1080, 0, lite, cfg); };
    cfg.gridDiv = 5.0f;
    const Geometry maxCoarse = at1080(true);
    check(maxCoarse.gw == 384 && maxCoarse.gh == 216 && maxCoarse.effectiveDiv == 5.0f
          && maxCoarse.effectiveKu == 1.35f, "beta 3 /5 grid geometry and coarse filter");
    cfg.gridDiv = 3.25f;
    const Geometry coarse = at1080(false);
    check(coarse.gw == 592 && coarse.gh == 332 && coarse.effectiveDiv == 3.25f, "manual grid divisor");
    check(coarse.effectiveKu == 1.35f, "coarse Full filter");
    cfg.gridDiv = 3.01f;
    check(at1080(false).effectiveKu == 1.2f, "exclusive Full coarse cutoff");
    cfg.gridDiv = 3.0f;
    check(at1080(true).effectiveKu == 1.35f, "coarse Lite 1080p filter");
    cfg.gridDiv = 2.95f;
    check(at1080(true).effectiveKu == 1.35f, "inclusive Lite coarse cutoff");
    cfg.gridDiv = std::nextafter(2.95f, 0.0f);
    check(at1080(true).effectiveKu == 1.2f, "below Lite coarse cutoff");
    for (float width : {1.0f, 1.42f, 1.6f}) {
        cfg.filterWidth = width;
        check(at1080(true).effectiveKu == width, "manual filter width");
        check(compute(640, 360, 1920, 1080, 0, false, cfg).effectiveKu == 1.0f, "UP ignores filter width");
    }
    for (float invalid : {-1.0f, 9.0f, std::numeric_limits<float>::quiet_NaN()}) {
        cfg.gridDiv = invalid;
        cfg.filterWidth = invalid;
        const Geometry geom = at1080(true);
        check(geom.effectiveDiv == 2.75f && geom.effectiveKu == 1.2f, "invalid overrides use auto");
    }
}

void test_frame_skip() {
    Config cfg;
    cfg.enabled = true;
    Geometry geom = compute(960, 540, 1920, 1080, 0, true, cfg);
    // Expected cadence for the first twelve frames after reset (1 = skip).
    const char *patterns[] = {"000000000000", "000000000000", "010101010101",
                              "001001001001", "000100010001", "000000000000"};
    for (uint32_t period = 0; period <= 5; ++period) {
        cfg.frameSkip = period;
        for (uint32_t frame = 0; frame < 12; ++frame) {
            const bool skip = should_skip(cfg, geom, false, 960, 540, 960, 540, 1920, 1080, frame, true);
            check(skip == (patterns[period][frame] == '1'), "frame skip cadence");
        }
    }

    cfg.frameSkip = 2;
    auto on_skip_frame = [&](bool reset, bool stable, uint32_t prevRw, uint32_t prevRh, uint32_t ow, uint32_t oh) {
        return should_skip(cfg, geom, reset, 960, 540, prevRw, prevRh, ow, oh, 1, stable);
    };
    check(!on_skip_frame(true, true, 960, 540, 1920, 1080), "reset must infer");
    check(!on_skip_frame(false, false, 960, 540, 1920, 1080), "unstable exposure must infer");
    check(!on_skip_frame(false, true, 959, 540, 1920, 1080), "render width change must infer");
    check(!on_skip_frame(false, true, 960, 539, 1920, 1080), "render height change must infer");
    check(on_skip_frame(false, true, 960, 540, 1921, 1081), "beta 2 allows skip above 2x");
    check(on_skip_frame(false, true, 960, 540, 1921, 1080), "only width above 2x");
    check(on_skip_frame(false, true, 960, 540, 1920, 1081), "only height above 2x");
    geom.ultraPerformance = true;
    check(on_skip_frame(false, true, 960, 540, 1920, 1080), "beta 2 allows skip in Ultra Performance");
    geom.ultraPerformance = false;
    geom.active = false;
    check(!on_skip_frame(false, true, 960, 540, 1920, 1080), "inactive geometry cannot skip");
}
} // namespace

int main() {
    test_mpp_heads_table();
    test_settings();
    test_eligibility();
    test_geometry();
    test_reversed_depth_ties();
    test_inline_resolve();
    test_pretonemapped();
    test_overrides();
    test_frame_skip();
    std::puts("Reduced-grid CPU: settings, eligibility, geometry, cadence and ABI passed");
}

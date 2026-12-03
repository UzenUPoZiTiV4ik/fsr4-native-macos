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
static_assert(offsetof(RgWarpConstants, mvScale) == 16);
static_assert(offsetof(RgWarpConstants, jitterCancel) == 24);
static_assert(offsetof(RgWarpConstants, mvWidth) == 32);

void check(bool passed, const char *what) {
    if (!passed) {
        std::fprintf(stderr, "Reduced-grid test failed: %s\n", what);
        std::exit(1);
    }
}

void test_settings() {
    const Config cfg;
    check(!cfg.enabled && cfg.gridDiv == 0 && cfg.filterWidth == 0 && cfg.frameSkip == 0, "default settings");
    check(cfg.depth5Tap && cfg.history5Tap && !cfg.useColorTile, "default sampling");
    check(kDefaultMotionClampGate == 0.08f, "motion clamp gate");

    auto check_range = [](float min, float mid, float max, auto valid, auto clamp, auto parse) {
        const float below = std::nextafter(min, 0.0f);
        const float above = std::nextafter(max, 4.0f);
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
        for (const char *text : {"", " ", " 0", "0 ", "0x", "-1", "0.5", "4", "nan", "inf", "1e99", "1e-99"}) {
            float result = mid;
            check(!parse(text, result) && result == mid, "bad float parse changed setting");
        }
        float result = mid;
        check(!parse(std::string("0\0x", 3), result) && result == mid, "embedded NUL in float");
    };
    check_range(2.25f, 2.75f, 3.5f, valid_grid_div, clamp_grid_div, parse_grid_div);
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
}

void test_eligibility() {
    Config cfg;
    const Geometry disabled = compute(960, 540, 1920, 1080, 0, true, cfg);
    check(!disabled.active && disabled.netTier == 0 && !*disabled.fallbackReason, "opt-in only");
    cfg.enabled = true;

    auto reject = [&](uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, int colorspace,
                      bool lite, std::string_view expectedReason, bool lowResMV = true) {
        const char *reason = nullptr;
        check(!eligible(rw, rh, ow, oh, colorspace, lite, &reason, lowResMV), "unexpectedly eligible");
        check(reason && reason == expectedReason, "eligibility reason");
        const Geometry geom = compute(rw, rh, ow, oh, colorspace, lite, cfg, lowResMV);
        check(!geom.active && geom.netTier == 0 && geom.iw == 0 && geom.ih == 0, "fallback geometry");
        check(geom.fallbackReason == expectedReason, "compute lost fallback reason");
    };
    const char *invalid = "invalid render or output dimensions";
    reject(0, 4, 8, 8, 0, false, invalid);
    reject(4, 0, 8, 8, 0, false, invalid);
    reject(4, 4, 7, 8, 0, false, invalid);
    reject(4, 4, 8, 7, 0, false, invalid);
    for (bool lite : {false, true}) {
        reject(1280, 720, 1920, 1080, 0, lite, "output-resolution motion vectors", false);
    }
    reject(960, 540, 1920, 1080, 1, true, "non-linear colorspace");
    reject(2560, 1440, 5120, 2880, 0, false, "output above 3840x2160");
    reject(1920, 1080, 3841, 2160, 0, true, "output above 3840x2160");
    reject(1920, 1080, 3840, 2161, 0, false, "output above 3840x2160");

    const char *nativeAA = "render size above two thirds of output (native AA)";
    reject(1400, 788, 1920, 1080, 0, true, nativeAA);
    reject(1000, 500, 1498, 750, 0, false, nativeAA);
    reject(1000, 500, 1499, 749, 0, false, nativeAA);
    check(eligible(1000, 500, 1499, 750, 0, true), "inclusive 1.499 scale cutoff");
    reject(640, 360, 1920, 1080, 0, true, "Ultra Performance with Lite model");
    reject(1000, 500, 2986, 750, 0, true, "Ultra Performance with Lite model");
    check(eligible(1000, 500, 2985, 750, 0, true), "just below Lite Ultra Performance cutoff");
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
        {"1440p Lite", 1280, 720, 2560, 1440, true, 852, 480, 1704, 960, 1080, 3.0f, 1.2f},
        {"1440p Full", 1280, 720, 2560, 1440, false, 852, 480, 1704, 960, 1080, 3.0f, 1.2f},
        {"4K Lite", 1920, 1080, 3840, 2160, true, 1280, 720, 2560, 1440, 2160, 3.0f, 1.2f},
        {"4K Full", 1920, 1080, 3840, 2160, false, 1280, 720, 2560, 1440, 2160, 3.0f, 1.2f},
        {"small Lite", 64, 40, 128, 80, true, 48, 28, 96, 56, 1080, 2.75f, 1.2f},
        {"odd input and output", 273, 151, 551, 307, false, 184, 104, 368, 208, 1080, 3.0f, 1.2f},
        {"Steam Deck Lite", 640, 400, 1280, 800, true, 464, 292, 928, 584, 1080, 2.75f, 1.2f},
        {"Full UP", 640, 360, 1920, 1080, false, 640, 360, 1280, 720, 1080, 3.0f, 1.0f, true},
        {"Full UP rounding", 642, 362, 1920, 1080, false, 644, 364, 1288, 728, 1080, 3.0f, 1.0f, true},
        {"Full UP height clamp", 10, 16, 32, 24, false, 12, 12, 24, 24, 1080, 3.0f, 1.0f, true},
    };
    Config cfg;
    cfg.enabled = true;
    for (const Case &test : cases) {
        const Geometry geom = compute(test.rw, test.rh, test.ow, test.oh, 0, test.lite, cfg);
        check(geom.active && !*geom.fallbackReason && geom.ultraPerformance == test.up, test.name);
        check(geom.gw == test.gw && geom.gh == test.gh && geom.iw == test.iw && geom.ih == test.ih, test.name);
        check(geom.netTier == test.tier && geom.effectiveDiv == test.div && geom.effectiveKu == test.ku, test.name);
    }

    auto tier = [&](uint32_t ow, uint32_t oh) { return compute(ow / 2, oh / 2, ow, oh, 0, false, cfg).netTier; };
    check(tier(2880, 1620) == 1080, "virtual output exactly 1920x1080");
    check(tier(2886, 1620) == 2160, "virtual width above 1920");
    check(tier(2880, 1626) == 2160, "virtual height above 1080");

    // Exercise every sub-eight-pixel remainder independently on each axis.
    for (float div : {2.25f, 2.75f, 3.0f, 3.5f}) {
        cfg.gridDiv = div;
        for (uint32_t ow = 8; ow <= 128; ++ow) {
            for (uint32_t oh = 8; oh <= 80; ++oh) {
                const Geometry geom = compute(ow / 2, oh / 2, ow, oh, 0, false, cfg);
                check(geom.active && geom.gw >= 4 && geom.gh >= 4, "small grid minimum");
                check(geom.gw % 4 == 0 && geom.gh % 4 == 0, "small grid alignment");
                check(geom.iw == geom.gw * 2 && geom.ih == geom.gh * 2, "virtual size");
                check(geom.iw <= ow && geom.ih <= oh, "rounded grid exceeds output");
            }
        }
    }
}

void test_overrides() {
    Config cfg;
    cfg.enabled = true;
    auto at1080 = [&](bool lite) { return compute(960, 540, 1920, 1080, 0, lite, cfg); };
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
    check(!on_skip_frame(false, true, 960, 540, 1921, 1081), "both axes above 2x must infer");
    check(on_skip_frame(false, true, 960, 540, 1921, 1080), "only width above 2x");
    check(on_skip_frame(false, true, 960, 540, 1920, 1081), "only height above 2x");
    geom.ultraPerformance = true;
    check(!on_skip_frame(false, true, 960, 540, 1920, 1080), "Ultra Performance must infer");
    geom.ultraPerformance = false;
    geom.active = false;
    check(!on_skip_frame(false, true, 960, 540, 1920, 1080), "inactive geometry cannot skip");
}
} // namespace

int main() {
    test_settings();
    test_eligibility();
    test_geometry();
    test_overrides();
    test_frame_skip();
    std::puts("Reduced-grid CPU: settings, eligibility, geometry, cadence and ABI passed");
}

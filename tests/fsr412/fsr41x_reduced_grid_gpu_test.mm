// SPDX-License-Identifier: MIT
// Run against a real Metal device: fsr41x_reduced_grid_gpu_test ROOT [mtl4].
#include "../../src/fsr41x/fsr412_runtime.h"
#include "../../tools/bench/bench_gpu.h"
#include <array>
#include <limits>

namespace {
using bench::require;
using namespace fsr411;
using Bytes = std::vector<uint8_t>;

Options options(bool lite) {
    Options result;
    result.modelLite = lite;
    result.profile = lite ? Profile::Int8LiteLossy : Profile::Lossy2;
    result.reducedGrid.enabled = true;
    return result;
}

Frame fixture(id<MTLDevice> device, unsigned rw = 128, unsigned rh = 80,
              unsigned uw = 256, unsigned uh = 160, bool highResMV = false) {
    auto inputs = bench::inputs(device, rw, rh, 41, false);
    Frame frame;
    frame.color = inputs.color;
    frame.depth = inputs.depth;
    frame.motion = inputs.motion;
    frame.output = bench::texture(device, MTLPixelFormatRGBA16Float, uw, uh);
    auto &input = frame.input;
    input.rw = rw;
    input.rh = rh;
    input.uw = uw;
    input.uh = uh;
    input.geometry.color = input.geometry.depth = input.geometry.motion = {rw, rh, 0, 0};
    input.geometry.output = {uw, uh, 0, 0};
    input.depthReversed = 1;
    input.preExposure = 1.f;
    input.mvScaleX = input.mvScaleY = 1.f;
    if (highResMV) {
        input.outputResMV = 1;
        frame.motion = bench::texture(device, MTLPixelFormatRG16Float, uw, uh);
        input.geometry.motion = input.geometry.output;
        std::vector<_Float16> zeros(size_t(uw) * uh * 2, 0);
        [frame.motion replaceRegion:MTLRegionMake2D(0, 0, uw, uh) mipmapLevel:0
                          withBytes:zeros.data() bytesPerRow:uw * 4];
    }
    return frame;
}

float half_at(const Bytes &data, size_t component) {
    _Float16 value;
    std::memcpy(&value, data.data() + 2 * component, sizeof(value));
    return float(value);
}

struct GPU {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Runtime runtime;
    bench::Mtl4 m4;

    GPU(const std::string &root, bool metal4)
        : queue(bench::device_queue(device, MTLGPUFamilyApple7, "an Apple7+ GPU is required")),
          runtime(device, root, root + "/build") {
        if (metal4) bench::mtl4_open(m4, device);
    }

    Bytes run(View &view, Frame frame, const Options &opts, unsigned index) {
        @autoreleasepool {
            frame.input.reset = index == 0;
            bench::jitter(index, frame.input.jitterX, frame.input.jitterY);
            // Poison output, including boundary pixels: a missing write must not
            // appear to pass just because the previous backend drew here.
            const auto width = frame.output.width;
            const auto height = frame.output.height;
            std::vector<uint16_t> poison(width * height * 4, 0x7e00);
            [frame.output replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0
                              withBytes:poison.data() bytesPerRow:width * 8];
            std::string error;
            if (m4.queue) {
                const bool ok = bench::mtl4_encode(m4, device, [&](id<MTL4CommandBuffer> cb) {
                    return runtime.encode(cb, view, frame, opts, error);
                });
                require(ok, error);
            } else {
                auto cb = [queue commandBuffer];
                require(runtime.encode(cb, view, frame, opts, error), error);
                bench::commit_timed(cb);
            }
            auto data = bench::readback(queue, frame.output, 8);
            double rgbSum = 0;
            for (size_t i = 0; i < data.size()/2; ++i) {
                const float value = half_at(data, i);
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite output component " + std::to_string(i));
                if (i % 4 != 3) rgbSum += value;
            }
            require(rgbSum / (width * height * 3) > .01, "black RGB output");
            return data;
        }
    }
};

double psnr(const Bytes &output, const Bytes &reference) {
    require(!output.empty() && output.size() == reference.size(), "PSNR dimensions differ");
    double squaredError = 0.;
    for (size_t i = 0; i < output.size()/2; ++i) {
        if (i % 4 == 3) continue;
        const double diff = half_at(output, i) - half_at(reference, i);
        squaredError += diff * diff;
    }
    const double mse = squaredError / (output.size()/8 * 3);
    return mse == 0 ? std::numeric_limits<double>::infinity() : -10. * std::log10(mse);
}

void backend_parity(GPU &gpu, bool lite) {
    constexpr std::array backends{Backend::Auto, Backend::Simd, Backend::Scalar};
    View views[backends.size()];
    auto frame = fixture(gpu.device);
    auto opts = options(lite);
    for (unsigned index = 0; index < 4; ++index) {
        Bytes output, heads, recurrent;
        for (size_t backend = 0; backend < backends.size(); ++backend) {
            auto &view = views[backend];
            opts.backend = backends[backend];
            auto rgb = gpu.run(view, frame, opts, index);
            require(view.rgActive && view.rgFullFrames == index + 1 && !view.rgSkippedFrames, "parity frame did not infer");
            const bool apple10 = [gpu.device supportsFamily:MTLGPUFamilyApple10];
            const auto expected = backend == 2 ? Kernels::Scalar : (backend == 0 && apple10 ? Kernels::Mpp : Kernels::Simd);
            require(view.backendLabel == kernels_label(expected), "wrong backend: " + view.backendLabel);
            auto logits = bench::readback(gpu.queue, view.rgHeads, 8, true);
            auto features = bench::readback(gpu.queue, view.rgRecurrent[view.rgParity], 4);
            if (backend == 0) {
                output = std::move(rgb);
                heads = std::move(logits);
                recurrent = std::move(features);
            } else {
                const auto label = view.backendLabel + " frame " + std::to_string(index);
                require(output == rgb, label + ": output differs from Auto");
                require(heads == logits, label + ": heads differ from Auto");
                require(recurrent == features, label + ": recurrent differs from Auto");
            }
        }
    }
    std::printf("  parity: %s vs SIMD vs Scalar, 4 frames\n", views[0].backendLabel.c_str());
}

void check_warp(const Bytes &before, const Bytes &after, unsigned width, unsigned height) {
    require(before.size() == size_t(width) * height * 4 && after.size() == before.size(), "warp dimensions differ");
    require(before != after, "warp did not change the recurrent features");
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            const size_t base = (size_t(y) * width + x) * 4;
            for (unsigned ch = 0; ch < 4; ++ch) {
                const int expected = x + 1 < width ? before[base + 4 + ch] : 0;
                // Linear filtering + an RGBA8Unorm store may round by one LSB.
                if (std::abs(after[base + ch] - expected) > 1)
                    throw std::runtime_error("wrong recurrent feature after one-pixel warp");
            }
        }
    }
}

void set_motion_x(Frame &frame, float dx) {
    const auto rw = frame.input.rw;
    const auto rh = frame.input.rh;
    std::vector<_Float16> motion(size_t(rw) * rh * 2, 0);
    for (size_t i = 0; i < motion.size(); i += 2) motion[i] = (_Float16)dx;
    [frame.motion replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:motion.data() bytesPerRow:rw * 4];
}

void cadence_and_quality(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device);
    const auto rw = frame.input.rw;
    set_motion_x(frame, 1.0f);
    View baseline;
    auto exact = options(lite);
    exact.reducedGrid.enabled = false;
    exact.profile = lite ? Profile::Int8Lite : Profile::Exact;
    std::array<Bytes, 8> reference;
    auto opts = options(lite);
    for (unsigned period : {0u, 4u, 3u, 2u}) {
        View view;
        Bytes previousHeads, previousFeatures;
        opts.reducedGrid.frameSkip = period;
        double worstPSNR = std::numeric_limits<double>::infinity();
        for (unsigned index = 0; index < reference.size(); ++index) {
            // Exactly one virtual pixel of motion makes the warp's result observable.
            frame.input.mvScaleX = index ? float(rw) / view.rgIW : 1.f;
            if (!period) reference[index] = gpu.run(baseline, frame, exact, index);
            auto output = gpu.run(view, frame, opts, index);
            const unsigned skipped = period ? (index + 1) / period : 0;
            const bool skipNow = period && (index + 1) % period == 0;
            require(view.rgActive && view.skippedInference == skipNow && view.rgSkippedFrames == skipped
                    && view.rgFullFrames == index + 1 - skipped && !view.rgFallbackFrames, "wrong RG cadence");
            auto heads = bench::readback(gpu.queue, view.rgHeads, 8, true);
            auto features = bench::readback(gpu.queue, view.rgRecurrent[view.rgParity], 4);
            if (skipNow) {
                require(previousHeads == heads, "warp overwrote cached heads");
                check_warp(previousFeatures, features, view.rgIW, view.rgIH);
            }
            previousFeatures = std::move(features);
            previousHeads = std::move(heads);
            worstPSNR = std::min(worstPSNR, psnr(output, reference[index]));
        }
        std::printf("  skip%u: %llu full / %llu skipped, worst RGB PSNR %.2f dB\n",
                    period, view.rgFullFrames, view.rgSkippedFrames, worstPSNR);
        // At skip2 the first frame after reset reuses unseasoned heads.
        const double floorDB = period == 2 ? 24. : 28.;
        require(worstPSNR >= floorDB, "RG quality below " + std::to_string(floorDB) + " dB on textured SDR fixture");
    }
}

void color_tiles(GPU &gpu, bool lite) {
    for (unsigned width : {256u, 260u}) {
        const unsigned height = width == 256 ? 160 : 164;
        auto frame = fixture(gpu.device, width/2, height/2, width, height);
        for (bool history5 : {false, true}) for (bool depth5 : {false, true}) {
            View plain, tiled;
            auto opts = options(lite);
            opts.reducedGrid.history5Tap = history5;
            opts.reducedGrid.depth5Tap = depth5;
            for (unsigned index = 0; index < 3; ++index) {
                opts.reducedGrid.useColorTile = false;
                const auto expected = gpu.run(plain, frame, opts, index);
                opts.reducedGrid.useColorTile = true;
                const auto actual = gpu.run(tiled, frame, opts, index);
                require(plain.rgActive && tiled.rgActive, "color tile test took fallback");
                for (size_t i = 0; i < actual.size()/2; ++i) {
                    if (std::abs(half_at(expected, i) - half_at(actual, i)) >= 1e-3f)
                        throw std::runtime_error("color tile output differs at width " + std::to_string(width));
                }
            }
        }
    }
}

void history_sampling(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device);
    auto defaults = options(lite);
    auto h9 = defaults;
    auto h5 = defaults;
    h9.reducedGrid.history5Tap = false;
    h5.reducedGrid.history5Tap = true;
    View defaultView, h9View, h5View;
    for (unsigned index = 0; index < 2; ++index) {
        auto baseline = gpu.run(defaultView, frame, defaults, index);
        auto nine = gpu.run(h9View, frame, h9, index);
        auto five = gpu.run(h5View, frame, h5, index);
        require(baseline == nine, "default history is not H9");
        require((five == nine) == (index == 0), "H5 should diverge only after reset");
    }
}

void tiny_feature_motion(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device);
    auto opts = options(lite);
    opts.reducedGrid.frameSkip = 2;
    View view;
    gpu.run(view, frame, opts, 0);
    auto previous = bench::readback(gpu.queue, view.rgRecurrent[view.rgParity], 4);
    constexpr float fraction = 1.0f / 64.0f;
    set_motion_x(frame, 1.0f);
    frame.input.mvScaleX = fraction * float(frame.input.rw) / float(view.rgIW);
    gpu.run(view, frame, opts, 1);
    auto warped = bench::readback(gpu.queue, view.rgRecurrent[view.rgParity], 4);
    require(view.skippedInference && previous != warped, "sub-deadzone feature warp was discarded");
    for (size_t i = 0; i < warped.size(); ++i) {
        const bool lastColumn = (i / 4 + 1) % view.rgIW == 0;
        const float expected = lastColumn ? 0.0f : previous[i] + fraction * (previous[i + 4] - previous[i]);
        require(std::abs(warped[i] - expected) <= 1.0f, "incorrect subpixel feature or offscreen border");
    }
}

void direct_gradient(GPU &gpu, bool lite) {
    constexpr uint32_t rw = 128;
    constexpr uint32_t ow = 320;
    constexpr uint32_t oh = 192;
    constexpr float red = 0.678912f;
    for (bool tile : {false, true}) {
        Bytes preparedOutput;
        View view;
        auto opts = options(lite);
        opts.reducedGrid.useColorTile = tile;
        // Removing one render row crosses the 2x threshold without changing
        // the X gradient, output size, network size or PSO cache owner.
        for (uint32_t rh : {96u, 95u}) {
            bool prepared = rh == 96u;
            auto frame = fixture(gpu.device, rw, rh, ow, oh);
            frame.color = bench::texture(gpu.device, MTLPixelFormatRGBA32Float, rw, rh);
            frame.exposure = bench::texture(gpu.device, MTLPixelFormatR32Float, 1, 1);
            const float exposure = 2.0f;
            [frame.exposure replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&exposure bytesPerRow:4];
            frame.input.hasExposureTexture = 1;
            frame.input.preExposure = 1.5f;
            std::vector<std::array<float, 4>> colors(size_t(rw) * rh);
            for (size_t i = 0; i < colors.size(); ++i) {
                float x = float(i % rw) / float(rw - 1);
                colors[i] = {red, 0.1f + 0.8f * x, 0.75f - 0.5f * x, 1.0f};
            }
            [frame.color replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:colors.data() bytesPerRow:rw * 16];
            auto output = gpu.run(view, frame, opts, 0);
            require(view.rgActive && bool(view.rgPreparedColor) == prepared, "wrong final color route");
            if (lite) {
                const bool direct = prepared && [gpu.device supportsFamily:MTLGPUFamilyApple10];
                if (direct) require(!view.preparedColor, "unexpected Lite PRE cache");
                else require(view.preparedColor.pixelFormat == MTLPixelFormatRGBA32Float, "Lite PRE lost its FP32 input");
            }
            const float gain = exposure / frame.input.preExposure;
            float expectedRed = red;
            if (prepared) {
                // The texture unit's half conversion need not match a CPU half cast.
                auto cache = bench::readback(gpu.queue, view.rgPreparedColor, 8, true);
                expectedRed = (std::exp2(half_at(cache, 0) * 12.2887039185f) - 1.0f) / (150.0f * gain);
                require(std::abs(expectedRed - red) > 0.0005f, "fixture cannot distinguish the two color paths");
            }
            for (size_t i = 0; i < output.size() / 2; i += 4) {
                float actual = half_at(output, i);
                if (std::abs(actual - expectedRed) >= 0.0005f) {
                    throw std::runtime_error(std::string(prepared ? "prepared" : "raw") + " red=" + std::to_string(actual) +
                        " expected=" + std::to_string(expectedRed) + " pixel=" + std::to_string(i / 4));
                }
            }
            if (prepared) preparedOutput = std::move(output);
            else require(psnr(output, preparedOutput) > 56.0, "raw/prepared gradient mismatch");
        }
    }
}

// Forced on for a small >2x frame: the shipping policy needs a >2560 wide output.
void inline_color_parity(GPU &gpu) {
    if (![gpu.device supportsFamily:MTLGPUFamilyApple10]) return;
    auto opts = options(true);
    opts.reducedGrid.frameSkip = 4;
    for (bool rcas : {false, true}) {
        opts.rcas = rcas;
        opts.sharpness = .303f;
        View inlined, prepared;
        for (unsigned index = 0; index < 9; ++index) {
            auto frame = fixture(gpu.device, 151, 95, 320, 200);
            frame.input.autoExposure = true;
            setenv("FSR4_RG_INLINE_COLOR", "1", 1);
            const auto actual = gpu.run(inlined, frame, opts, index);
            setenv("FSR4_RG_INLINE_COLOR", "0", 1);
            const auto expected = gpu.run(prepared, frame, opts, index);
            unsetenv("FSR4_RG_INLINE_COLOR");
            require(!inlined.preparedColor && prepared.preparedColor, "wrong RG color route");
            require(actual == expected, "inline RG color changed output");
        }
        require(inlined.rgSkippedFrames > 0, "inline RG color test skipped no frames");
    }
    std::puts("  inline RG color parity ok");
}

void direct_pre_parity(GPU &gpu, const std::string &root) {
    if (![gpu.device supportsFamily:MTLGPUFamilyApple10]) return;

    GPU reference(root, gpu.m4.queue != nil);
    auto opts = options(true);
    opts.reducedGrid.frameSkip = 4;
    opts.sharpness = .303f;
    for (bool automatic : {false, true}) {
        opts.reducedGrid.fastHistory = automatic;
        opts.rcas = automatic;
        View direct, cached;
        for (unsigned index = 0; index < 10; ++index) {
            // Cross the threshold for the separate final color cache and back.
            const unsigned width = index == 5 ? 151 : 192;
            const unsigned height = index == 5 ? 95 : 120;
            auto frame = fixture(gpu.device, width, height, 320, 200);
            frame.input.autoExposure = automatic;
            frame.input.preExposure = index < 4 ? .8f : 1.5f;

            setenv("FSR4_LITE_DIRECT_COLOR", "1", 1);
            auto actual = gpu.run(direct, frame, opts, index);
            setenv("FSR4_LITE_DIRECT_COLOR", "0", 1);
            auto expected = reference.run(cached, frame, opts, index);
            require(actual == expected, "direct RG PRE changed output");
            require(direct.rgActive && cached.rgActive && cached.preparedColor && cached.rgPreReproj,
                    "missing baseline RG textures");
            require(bool(direct.preparedColor) == (index == 5) && bool(direct.rgPreReproj) == (index == 5),
                    "direct RG PRE did not release and restore its temporary textures");
            require(direct.skippedInference == cached.skippedInference && direct.rgParity == cached.rgParity,
                    "direct RG PRE changed cadence");
            auto actualHistory = direct.rgParity ? direct.reprojected : direct.history;
            auto expectedHistory = cached.rgParity ? cached.reprojected : cached.history;
            const unsigned historyBytes = opts.reducedGrid.fastHistory ? 4 : 8;
            require(bench::readback(gpu.queue, actualHistory, historyBytes)
                    == bench::readback(reference.queue, expectedHistory, historyBytes),
                    "direct RG PRE changed history");
            require(bench::readback(gpu.queue, direct.rgHeads, 8) == bench::readback(reference.queue, cached.rgHeads, 8),
                    "direct RG PRE changed network output");
            require(bench::readback(gpu.queue, direct.rgRecurrent[direct.rgParity], 4)
                    == bench::readback(reference.queue, cached.rgRecurrent[cached.rgParity], 4),
                    "direct RG PRE changed recurrent features");
        }
        require(direct.rgSkippedFrames > 0, "direct RG test did not cover skipped inference");
    }
    setenv("FSR4_LITE_DIRECT_COLOR", "1", 1);
    std::puts("  direct RG PRE matches cached output, heads and recurrent features");
}

void sharpening_and_exposure(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device);
    frame.input.autoExposure = 1;
    auto opts = options(lite);
    opts.sharpness = .5f;
    View plain, sharp;
    for (unsigned index = 0; index < 4; ++index) {
        opts.rcas = false;
        const auto baseline = gpu.run(plain, frame, opts, index);
        opts.rcas = true;
        const auto result = gpu.run(sharp, frame, opts, index);
        require(sharp.rgActive && !sharp.rcasTemp && sharp.rgFullFrames == index + 1, "RG RCAS should reuse history");
        require(result != baseline, "enabling RCAS did not sharpen output");
        const auto data = bench::readback(gpu.queue, sharp.autoExposure, 4);
        std::array<float, 2> exposure;
        require(data.size() == sizeof(exposure), "auto-exposure dimensions differ");
        std::memcpy(exposure.data(), data.data(), data.size());
        require(std::isfinite(exposure[0]) && exposure[0] > 0 && std::isfinite(exposure[1])
                && sharp.prepared.autoExposure && sharp.luma, "invalid auto-exposure result");
    }
}

void fallback_and_recovery(GPU &gpu, bool lite) {
    auto opts = options(lite);
    View view;
    unsigned index = 0, full = 0, fallback = 0;
    auto step = [&](Frame frame, bool active, bool reset) {
        auto result = gpu.run(view, frame, opts, index++);
        if (active) ++full;
        else ++fallback;
        require(view.rgActive == active && view.rgFallbackFrames == fallback && view.rgFullFrames == full
                && !view.rgSkippedFrames, "wrong dynamic route at frame " + std::to_string(index));
        require(bool(view.prepared.reset) == reset, "wrong reset on dynamic transition");
        return result;
    };
    auto normal = fixture(gpu.device);
    step(normal, true, true);
    step(normal, true, false);
    opts.colorspace = 2; // sRGB falls back cleanly; non-linear (1) is supported.
    step(normal, false, true);
    opts.colorspace = 3; // PQ falls back cleanly.
    step(normal, false, true);
    opts.colorspace = 0;
    // Beta 3 supports display-res MV and jittered MV separately, but falls back when both are set.
    auto bothMv = fixture(gpu.device, 128, 80, 256, 160, true);
    bothMv.input.jitteredMV = 1;
    step(bothMv, false, true);
    const auto recovered = step(normal, true, true);
    View fresh;
    const auto clean = gpu.run(fresh, normal, opts, index - 1);
    require(recovered == clean, "recovered output retained stale history");
    step(normal, true, false);
}

void fast_history_and_toggle(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device);
    auto opts10 = options(lite);
    auto opts16 = options(lite);
    opts16.reducedGrid.fastHistory = false;
    View v10, v16, vSwitch;
    for (unsigned index = 0; index < 4; ++index) {
        auto out10 = gpu.run(v10, frame, opts10, index);
        auto out16 = gpu.run(v16, frame, opts16, index);
        require(v10.rgActive && v10.rgFastHistory && v10.history.pixelFormat == MTLPixelFormatRGB10A2Unorm,
                "default beta 2 history is not RGB10A2Unorm");
        require(v16.rgActive && !v16.rgFastHistory && v16.history.pixelFormat == MTLPixelFormatRGBA16Float,
                "fastHistory=false did not allocate RGBA16Float");
        const double db = psnr(out10, out16);
        require(db > 42.0, "10-bit fast history diverged from 16-bit: " + std::to_string(db) + " dB");
    }
    // Dynamic 10-bit -> 16-bit -> 10-bit switch must reset and reallocate cleanly.
    gpu.run(vSwitch, frame, opts10, 0);
    require(vSwitch.history.pixelFormat == MTLPixelFormatRGB10A2Unorm, "initial fast history format wrong");
    gpu.run(vSwitch, frame, opts16, 1);
    require(vSwitch.history.pixelFormat == MTLPixelFormatRGBA16Float && vSwitch.prepared.reset,
            "fastHistory toggle did not reallocate and reset");
    gpu.run(vSwitch, frame, opts10, 2);
    require(vSwitch.history.pixelFormat == MTLPixelFormatRGB10A2Unorm && vSwitch.prepared.reset,
            "fastHistory re-enable did not reallocate and reset");
    std::printf("  fast_history: 10-bit vs 16-bit parity + dynamic toggle ok\n");
}

void beta2_modes_and_rules(GPU &gpu, bool lite) {
    // 1. Non-linear colorspace (NL) with and without RCAS.
    {
        auto frame = fixture(gpu.device);
        auto opts = options(lite);
        opts.colorspace = 1;
        opts.sharpness = 0.4f;
        View plain, sharp;
        for (unsigned index = 0; index < 3; ++index) {
            opts.rcas = false;
            auto a = gpu.run(plain, frame, opts, index);
            opts.rcas = true;
            auto b = gpu.run(sharp, frame, opts, index);
            require(plain.rgActive && !plain.rgPreparedColor && sharp.rgActive, "NL colorspace fell back or pre-tonemapped");
            require(a != b, "NL RCAS had no effect");
        }
    }
    // 2. Ultra Performance + frame skip (beta 2 supports Lite UP and UP skipping).
    {
        auto frame = fixture(gpu.device, 80, 50, 256, 160);
        auto opts = options(lite);
        opts.reducedGrid.frameSkip = 2;
        View view;
        for (unsigned index = 0; index < 4; ++index) {
            gpu.run(view, frame, opts, index);
            const bool skipNow = (index + 1) % 2 == 0;
            require(view.rgActive && view.rgIW == 160 && view.rgIH == 100 && view.skippedInference == skipNow,
                    "UP + skip failed for " + std::string(lite ? "Lite" : "Full"));
        }
    }
    // 3. Beta 3 ANYR: Native AA (Lite & Full, with and without skip) and intermediate ratios (1.25x).
    {
        auto natFrame = fixture(gpu.device, 160, 100, 160, 100);
        auto opts = options(lite);
        for (uint32_t skip : {0u, 2u}) {
            opts.reducedGrid.frameSkip = skip;
            View view;
            for (unsigned index = 0; index < 3; ++index) {
                gpu.run(view, natFrame, opts, index);
                require(view.rgActive && view.rgNativeAA && view.rgIW == 128 && view.rgIH == 80 && !view.rgPreparedColor,
                        "beta 3 native AA failed");
            }
        }
        auto midFrame = fixture(gpu.device, 204, 128, 256, 160); // ~1.25x ratio (was rejected in beta 2)
        View midView;
        opts.reducedGrid.frameSkip = 0;
        gpu.run(midView, midFrame, opts, 0);
        gpu.run(midView, midFrame, opts, 1);
        require(midView.rgActive && !midView.rgNativeAA && !midView.rgFallbackFrames,
                "beta 3 intermediate 1.25x ratio fell back");
    }
    // 4. Skipped-frame beta 2 rules (U1+G1/G1H ghost fix, SMP particle rule, UF+UFF feature warp).
    {
        constexpr unsigned rw = 128, rh = 80, uw = 256, uh = 160;
        auto makeScene = [&](unsigned fgX0, bool brightSpark) {
            auto frame = fixture(gpu.device, rw, rh, uw, uh);
            std::vector<_Float16> col(size_t(rw) * rh * 4, 0);
            std::vector<float> dep(size_t(rw) * rh, 0.2f); // far background (inverted depth)
            std::vector<_Float16> mv(size_t(rw) * rh * 2, 0);
            for (unsigned y = 0; y < rh; ++y) {
                for (unsigned x = 0; x < rw; ++x) {
                    const size_t p = size_t(y) * rw + x;
                    const bool fg = x >= fgX0 && x < fgX0 + 24 && y >= 20 && y < 60;
                    const bool spark = brightSpark && x >= 10 && x <= 14 && y >= 10 && y <= 14;
                    float r = fg ? 0.9f : spark ? 3.0f : 0.1f;
                    float g = fg ? 0.1f : spark ? 3.0f : 0.15f;
                    float b = fg ? 0.1f : spark ? 3.0f : 0.2f;
                    col[p * 4 + 0] = (_Float16)r;
                    col[p * 4 + 1] = (_Float16)g;
                    col[p * 4 + 2] = (_Float16)b;
                    col[p * 4 + 3] = (_Float16)1.0f;
                    if (fg) {
                        dep[p] = 0.8f; // nearer surface (inverted depth)
                        mv[p * 2 + 0] = (_Float16)(-10.0f / float(rw)); // moved right by +10 render px
                    }
                }
            }
            [frame.color replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:col.data() bytesPerRow:rw * 8];
            [frame.depth replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:dep.data() bytesPerRow:rw * 4];
            [frame.motion replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:mv.data() bytesPerRow:rw * 4];
            frame.input.mvScaleX = float(rw);
            frame.input.mvScaleY = float(rh);
            return frame;
        };
        auto f0 = makeScene(40, false);
        auto f1 = makeScene(50, true); // occluder moved right 10 px -> [40..50) uncovered; spark appears at [10..14]
        auto fullOpts = options(lite);
        fullOpts.reducedGrid.frameSkip = 3; // frame 0 reset, frame 1 seasoned steady heads, frame 2 skipped
        fullOpts.reducedGrid.skipRules = 1; // Full (ghost + particle)
        auto lightOpts = fullOpts;
        lightOpts.reducedGrid.skipRules = 2; // Light (ghost only)
        View vFull, vLight;
        gpu.run(vFull, f0, fullOpts, 0);
        gpu.run(vFull, f0, fullOpts, 1);
        auto outFull = gpu.run(vFull, f1, fullOpts, 2);
        gpu.run(vLight, f0, lightOpts, 0);
        gpu.run(vLight, f0, lightOpts, 1);
        auto outLight = gpu.run(vLight, f1, lightOpts, 2);
        require(vFull.skippedInference && vFull.rgSkipRuleMask == fsr41x_rg::kSkipRuleFullMask, "Full skip rules inactive");
        require(vLight.skippedInference && vLight.rgSkipRuleMask == fsr41x_rg::kSkipRuleLightMask, "Light skip rules inactive");
        // In the spark patch [22..26, 22..26], Full (SMP) must pull brighter toward the new spark than Light.
        double fullSpark = 0, lightSpark = 0;
        for (unsigned y = 22; y <= 26; ++y) for (unsigned x = 22; x <= 26; ++x) {
            const size_t base = (size_t(y) * uw + x) * 4;
            fullSpark += half_at(outFull, base);
            lightSpark += half_at(outLight, base);
        }
        require(fullSpark > lightSpark + 0.5, "beta 2 SMP particle rule did not brighten new spark");
        // In the disoccluded wake [84..96, 50..110], red ghosting must be suppressed near background 0.1.
        double wakeRed = 0;
        unsigned wakeN = 0;
        for (unsigned y = 50; y < 110; ++y) for (unsigned x = 84; x < 96; ++x) {
            wakeRed += half_at(outFull, (size_t(y) * uw + x) * 4);
            ++wakeN;
        }
        wakeRed /= wakeN;
        require(wakeRed < 0.25, "beta 2 U1+G1 ghost fix failed to clear disoccluded wake: red=" + std::to_string(wakeRed));
    }
    // 5. Above-4K coarsening: 5120x2880 with fine gridDiv=2.25 stays inside tier 2160.
    if (lite) {
        auto frame = fixture(gpu.device, 2560, 1440, 5120, 2880);
        auto opts = options(lite);
        opts.reducedGrid.gridDiv = 2.25f;
        View view;
        gpu.run(view, frame, opts, 0);
        require(view.rgActive && view.rgCoarsenedAbove4K && view.rgIW <= 3832 && view.rgIH <= 2160,
                "5K coarsening failed");
    }
    // 6. Beta 3 EDGEH dark edge line fix: off-screen pan samples nearest edge history, not black.
    {
        constexpr unsigned rw = 128, rh = 80, uw = 256, uh = 160;
        auto frame = fixture(gpu.device, rw, rh, uw, uh);
        std::vector<_Float16> col(size_t(rw) * rh * 4, (_Float16)0.5f);
        std::vector<float> dep(size_t(rw) * rh, 0.5f);
        // Move history lookup 10 output pixels off the left and top edges (hp < 0).
        std::vector<_Float16> mv(size_t(rw) * rh * 2);
        for (size_t i = 0; i < size_t(rw) * rh; ++i) {
            mv[i * 2 + 0] = (_Float16)(-10.0f / float(uw));
            mv[i * 2 + 1] = (_Float16)(-10.0f / float(uh));
        }
        [frame.color replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:col.data() bytesPerRow:rw * 8];
        [frame.depth replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:dep.data() bytesPerRow:rw * 4];
        [frame.motion replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:mv.data() bytesPerRow:rw * 4];
        frame.input.mvScaleX = float(rw);
        frame.input.mvScaleY = float(rh);
        auto opts = options(lite);
        opts.reducedGrid.frameSkip = 2;
        View view;
        gpu.run(view, frame, opts, 0);
        auto outFull = gpu.run(view, frame, opts, 1); // skipped frame (odd index)
        auto outNext = gpu.run(view, frame, opts, 2); // full frame
        for (const auto &out : {outFull, outNext}) {
            double edgeMean = 0;
            unsigned count = 0;
            for (unsigned y = 0; y < 4; ++y) for (unsigned x = 0; x < 4; ++x) {
                edgeMean += half_at(out, (size_t(y) * uw + x) * 4);
                ++count;
            }
            edgeMean /= count;
            require(edgeMean > 0.35, "beta 3 EDGEH dark edge regression: corner mean=" + std::to_string(edgeMean));
        }
    }
    // 7. Beta 3 display-resolution MV (Stellar Blade DLSS input) & jittered MV (Death Stranding 2).
    {
        constexpr unsigned rw = 128, rh = 80, uw = 256, uh = 160;
        auto lowFrame = fixture(gpu.device, rw, rh, uw, uh, false);
        auto dispFrame = fixture(gpu.device, rw, rh, uw, uh, true);
        dispFrame.color = lowFrame.color;
        dispFrame.depth = lowFrame.depth;
        std::vector<_Float16> mvLow(size_t(rw) * rh * 2);
        std::vector<_Float16> mvDisp(size_t(uw) * uh * 2);
        for (size_t i = 0; i < size_t(rw) * rh; ++i) {
            mvLow[i * 2 + 0] = (_Float16)(2.0f / float(rw));
            mvLow[i * 2 + 1] = (_Float16)(-1.0f / float(rh));
        }
        for (size_t i = 0; i < size_t(uw) * uh; ++i) {
            mvDisp[i * 2 + 0] = (_Float16)(4.0f / float(uw));
            mvDisp[i * 2 + 1] = (_Float16)(-2.0f / float(uh));
        }
        [lowFrame.motion replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:mvLow.data() bytesPerRow:rw * 4];
        [dispFrame.motion replaceRegion:MTLRegionMake2D(0, 0, uw, uh) mipmapLevel:0 withBytes:mvDisp.data() bytesPerRow:uw * 4];
        lowFrame.input.mvScaleX = float(rw); lowFrame.input.mvScaleY = float(rh);
        dispFrame.input.mvScaleX = float(uw); dispFrame.input.mvScaleY = float(uh);
        auto opts = options(lite);
        opts.reducedGrid.frameSkip = 2;
        View vLow, vDisp;
        for (unsigned index = 0; index < 4; ++index) {
            auto a = gpu.run(vLow, lowFrame, opts, index);
            auto b = gpu.run(vDisp, dispFrame, opts, index);
            require(vDisp.rgActive && vDisp.rgMotionRender != nil, "display-res MV did not run RG");
            const double db = psnr(b, a);
            require(db > 38.0, "display-res MV diverged from equivalent render-res MV: " + std::to_string(db) + " dB");
        }
        // Jittered MV (flag 4): supply raw = clean + (prevJ - J) and verify parity with unjittered MV.
        auto jitFrame = lowFrame;
        jitFrame.input.jitteredMV = 1;
        jitFrame.motion = bench::texture(gpu.device, MTLPixelFormatRG16Float, rw, rh);
        View vClean, vJit;
        float prevJx = 0.f, prevJy = 0.f;
        for (unsigned index = 0; index < 4; ++index) {
            float jx = 0.f, jy = 0.f;
            bench::jitter(index, jx, jy);
            std::vector<_Float16> mvJit(size_t(rw) * rh * 2);
            const float dx = (2.0f + (index ? prevJx : 0.f) - jx) / float(rw);
            const float dy = (-1.0f + (index ? prevJy : 0.f) - jy) / float(rh);
            for (size_t i = 0; i < size_t(rw) * rh; ++i) {
                mvJit[i * 2 + 0] = (_Float16)dx;
                mvJit[i * 2 + 1] = (_Float16)dy;
            }
            [jitFrame.motion replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:mvJit.data() bytesPerRow:rw * 4];
            auto a = gpu.run(vClean, lowFrame, opts, index);
            auto b = gpu.run(vJit, jitFrame, opts, index);
            require(vJit.rgActive && vJit.prepared.jitteredMV, "jittered MV did not run RG");
            const double db = psnr(b, a);
            require(db > 38.0, "jittered MV diverged from equivalent unjittered MV: " + std::to_string(db) + " dB");
            prevJx = jx; prevJy = jy;
        }
    }
    // 8. Beta 3 coarser grids (/3.5, /4.0, /5.0).
    {
        auto frame = fixture(gpu.device, 160, 100, 320, 200);
        for (float div : {3.5f, 4.0f, 5.0f}) {
            auto opts = options(lite);
            opts.reducedGrid.gridDiv = div;
            View view;
            gpu.run(view, frame, opts, 0);
            gpu.run(view, frame, opts, 1);
            require(view.rgActive && view.rgIW <= 192 && view.rgIH <= 120, "beta 3 coarse grid failed");
        }
    }
    std::printf("  beta2+3 modes: NL+RCAS, UP+skip, ANYR+NativeAA, U1+G1+SMP+UFF, EDGEH, DispMV, JitMV, /5%s ok\n", lite ? ", 5K" : "");
}

void tier_downshift(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device, 1504, 846, 2560, 1440);
    View view;
    for (unsigned index = 0; index < 2; ++index) {
        gpu.run(view, frame, options(lite), index);
        require(view.rgActive && view.rgFullFrames == index + 1 && view.rgIW == 1706 && view.rgIH == 960,
                "1440p did not use a 1706x960 network");
        require(view.scratch && view.scratch.length > 0 && view.scratch.length < 30'000'000,
                "1440p exceeded tier 1080 scratch budget");
    }
    std::printf("  1440p: %ux%u, %zu scratch bytes\n", view.rgIW, view.rgIH, size_t(view.scratch.length));
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool { try {
        require(argc == 2 || (argc == 3 && !std::strcmp(argv[2], "mtl4")), "usage: fsr41x_reduced_grid_gpu_test ROOT [mtl4]");
        GPU gpu(argv[1], argc == 3);
        inline_color_parity(gpu);
        direct_pre_parity(gpu, argv[1]);
        for (bool lite : {true, false}) { @autoreleasepool {
            std::printf("%s / %s RG on %s\n", argc == 3 ? "Metal 4" : "classic", lite ? "Lite" : "Full", gpu.device.name.UTF8String);
            backend_parity(gpu, lite);
            cadence_and_quality(gpu, lite);
            color_tiles(gpu, lite);
            history_sampling(gpu, lite);
            tiny_feature_motion(gpu, lite);
            direct_gradient(gpu, lite);
            sharpening_and_exposure(gpu, lite);
            fallback_and_recovery(gpu, lite);
            fast_history_and_toggle(gpu, lite);
            beta2_modes_and_rules(gpu, lite);
            tier_downshift(gpu, lite);
        }}
        std::puts("All reduced-grid GPU checks passed");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Reduced-grid GPU test: %s\n", error.what());
        return 1;
    }}
}

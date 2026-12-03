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

void cadence_and_quality(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device);
    const auto rw = frame.input.rw;
    const auto rh = frame.input.rh;
    std::vector<_Float16> motion(size_t(rw) * rh * 2, 0);
    for (size_t i = 0; i < motion.size(); i += 2) motion[i] = 1;
    [frame.motion replaceRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0 withBytes:motion.data() bytesPerRow:rw * 4];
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
        require(sharp.rgActive && sharp.rcasTemp && sharp.rgFullFrames == index + 1, "RCAS took fallback");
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
    step(fixture(gpu.device, 220, 140), false, true);
    if (lite) {
        opts.ultraPerformance = true;
        step(fixture(gpu.device, 80, 50), false, true);
        opts.ultraPerformance = false;
    }
    step(fixture(gpu.device, 128, 80, 256, 160, true), false, true);
    const auto recovered = step(normal, true, true);
    View fresh;
    const auto clean = gpu.run(fresh, normal, opts, index - 1);
    require(recovered == clean, "recovered output retained stale history");
    step(normal, true, false);
}

void tier_downshift(GPU &gpu, bool lite) {
    auto frame = fixture(gpu.device, 1504, 846, 2560, 1440);
    View view;
    for (unsigned index = 0; index < 2; ++index) {
        gpu.run(view, frame, options(lite), index);
        require(view.rgActive && view.rgFullFrames == index + 1 && view.rgIW == 1704 && view.rgIH == 960,
                "1440p did not use a 1704x960 network");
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
        for (bool lite : {true, false}) { @autoreleasepool {
            std::printf("%s / %s RG on %s\n", argc == 3 ? "Metal 4" : "classic", lite ? "Lite" : "Full", gpu.device.name.UTF8String);
            backend_parity(gpu, lite);
            cadence_and_quality(gpu, lite);
            color_tiles(gpu, lite);
            sharpening_and_exposure(gpu, lite);
            fallback_and_recovery(gpu, lite);
            tier_downshift(gpu, lite);
        }}
        std::puts("All reduced-grid GPU checks passed");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Reduced-grid GPU test: %s\n", error.what());
        return 1;
    }}
}

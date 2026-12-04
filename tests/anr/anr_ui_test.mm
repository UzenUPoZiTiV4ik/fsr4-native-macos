// SPDX-License-Identifier: MIT
// No network weights: the generated world is deliberately unrelated to the
// real world, so copying the real frame cannot pass these tests.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../../src/anr/anr_live.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using Pixel = std::array<float, 4>;
constexpr unsigned width = 96, height = 64, outputWidth = width + 7, outputHeight = height + 5;
constexpr unsigned tileCount = (width / 16) * (height / 16);

enum class Scene { None, Opaque, Panel, Exposure, Transfer, Noise, Overlay };

void need(bool value, const char *reason) {
    if (!value) throw std::runtime_error(reason);
}

id<MTLTexture> texture(id<MTLDevice> device, size_t w, size_t h, MTLPixelFormat format) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto result = [device newTextureWithDescriptor:desc];
    need(result != nil, "texture allocation failed");
    return result;
}

float linear(float code) {
    return code <= .04045f ? code / 12.92f : powf((code + .055f) / 1.055f, 2.4f);
}

void store(uint8_t *dst, MTLPixelFormat format, const Pixel &pixel) {
    if (format == MTLPixelFormatRGBA16Float) {
        _Float16 values[4];
        for (unsigned i = 0; i < 4; ++i) values[i] = (_Float16)pixel[i];
        memcpy(dst, values, sizeof values);
    } else if (format == MTLPixelFormatRGB10A2Unorm) {
        uint32_t word = 0;
        for (unsigned i = 0; i < 4; ++i) word |= uint32_t(lroundf(std::clamp(pixel[i], 0.f, 1.f) * (i == 3 ? 3 : 1023))) << (10 * i);
        memcpy(dst, &word, 4);
    } else {
        for (unsigned i = 0; i < 4; ++i) dst[i] = uint8_t(lroundf(std::clamp(pixel[i], 0.f, 1.f) * 255.f));
    }
}

float channel(const uint8_t *src, MTLPixelFormat format, unsigned i) {
    if (format == MTLPixelFormatRGBA16Float) {
        _Float16 value;
        memcpy(&value, src + 2 * i, 2);
        return float(value);
    }
    if (format == MTLPixelFormatRGB10A2Unorm) {
        uint32_t word;
        memcpy(&word, src, 4);
        return float((word >> (10 * i)) & 1023u) / 1023.f;
    }
    return float(src[i]) / 255.f;
}

struct GPU {
    bool metal4;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTL4CommandQueue> queue4 = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTLSharedEvent> event = [device newSharedEvent];
    uint64_t ticket = 0;
    id<MTLComputePipelineState> pipeline[5];

    GPU(bool modern, NSString *root) : metal4(modern) {
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:[root stringByAppendingPathComponent:@"build/anr_helpers_ui_v2.metallib"]];
        auto library = [device newLibraryWithURL:url error:&error];
        need(library != nil, "missing helper library");
        NSString *names[] = {@"anr_hudless_match", @"anr_hudless_convert", @"anr_ui_fit", @"anr_ui_history", @"anr_export"};
        for (unsigned i = 0; i < 5; ++i) {
            pipeline[i] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:names[i]] error:&error];
            need(pipeline[i] != nil, "missing helper pipeline");
        }
    }

    void dispatch(id<MTLBuffer> const (&buffers)[7], id<MTLTexture> const (&textures)[5], bool precomposited) {
        id<MTL4CommandBuffer> cb4 = nil;
        id<MTLCommandBuffer> cb = nil;
        id<MTL4ComputeCommandEncoder> modern = nil;
        id<MTLComputeCommandEncoder> classic = nil;
        id<MTLResidencySet> residency = nil;
        id<MTL4ArgumentTable> args = nil;
        if (metal4) {
            cb4 = [device newCommandBuffer];
            [allocator reset];
            [cb4 beginCommandBufferWithAllocator:allocator];
            residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
            auto desc = [MTL4ArgumentTableDescriptor new];
            desc.maxBufferBindCount = 7;
            desc.maxTextureBindCount = 5;
            args = [device newArgumentTableWithDescriptor:desc error:nil];
            for (unsigned i = 0; i < 7; ++i) {
                [args setAddress:buffers[i].gpuAddress atIndex:i];
                [residency addAllocation:buffers[i]];
            }
            for (unsigned i = 0; i < 5; ++i) {
                [args setTexture:textures[i].gpuResourceID atIndex:i];
                [residency addAllocation:textures[i]];
            }
            [residency commit];
            [cb4 useResidencySet:residency];
            modern = [cb4 computeCommandEncoder];
            [modern setArgumentTable:args];
        } else {
            cb = [queue commandBuffer];
            classic = [cb computeCommandEncoder];
            for (unsigned i = 0; i < 7; ++i) [classic setBuffer:buffers[i] offset:0 atIndex:i];
            for (unsigned i = 0; i < 5; ++i) [classic setTexture:textures[i] atIndex:i];
        }
        for (unsigned pass = precomposited ? 0 : 4; pass < 5; ++pass) {
            MTLSize groups = pass == 0 ? MTLSizeMake((width + 63) / 64, (height + 63) / 64, 1)
                                       : MTLSizeMake(width / 16, height / 16, 1);
            MTLSize threads = pass == 2 ? MTLSizeMake(8, 8, 1) : MTLSizeMake(16, 16, 1);
            if (metal4) {
                if (pass) [modern barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                [modern setComputePipelineState:pipeline[pass]];
                [modern dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            } else {
                if (pass) [classic memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [classic setComputePipelineState:pipeline[pass]];
                [classic dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            }
        }
        if (metal4) {
            [modern endEncoding];
            [cb4 endCommandBuffer];
            [queue4 commit:&cb4 count:1];
            [queue4 signalEvent:event value:++ticket];
            need([event waitUntilSignaledValue:ticket timeoutMS:10000], "Metal4 timeout");
        } else {
            [classic endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            need(cb.status == MTLCommandBufferStatusCompleted, "Metal3 helper error");
        }
    }
};

void run(GPU &gpu, Scene scene, MTLPixelFormat format) {
    bool hdr = format == MTLPixelFormatRGBA16Float;
    bool pq = format == MTLPixelFormatRGB10A2Unorm;
    bool srgb = format == MTLPixelFormatRGBA8Unorm_sRGB;
    bool precomp = scene != Scene::None && scene != Scene::Overlay;
    size_t bytes = hdr ? 8 : 4;
    constexpr unsigned pixels = width * height;
    Fsr4AnrConvert p = {};
    p.width = p.rw = width;
    p.height = p.rh = height;
    p.encoding = 8u | (hdr ? 0u : pq ? 2u : 1u);
    p.whiteNits = 80.f;
    p.uiMode = precomp ? 256u | FSR4_ANR_UI_PRECOMPOSITED : scene == Scene::None ? FSR4_ANR_UI_NONE : FSR4_ANR_UI_OVERLAY;
    p.uiNoiseFloor = hdr ? 2.5f / 1024.f : 2.5f / (pq ? 1023.f : 255.f);
    p.outputSrgb = p.uiSrgb = srgb;
    p.outputX = 3;
    p.outputY = 2;
    p.qMax = hdr ? 0 : pq ? 1023 : 255;
    const NSUInteger sizes[] = {sizeof p, 20, 16, tileCount * 32, pixels * 12 + tileCount * 32, pixels * 2, 4};
    id<MTLBuffer> buffers[7];
    for (unsigned i = 0; i < 7; ++i) buffers[i] = [gpu.device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
    id<MTLTexture> textures[] = {texture(gpu.device, width, height, MTLPixelFormatRGBA32Float),
        texture(gpu.device, outputWidth, outputHeight, format), texture(gpu.device, width, height, MTLPixelFormatRGBA32Float),
        texture(gpu.device, width, height, format), texture(gpu.device, width, height, MTLPixelFormatRGBA32Float)};
    std::vector<Pixel> clean(pixels), generated(pixels), expected(pixels);
    std::vector<uint8_t> hud(pixels * bytes), output(outputWidth * outputHeight * bytes, 0xa5);
    auto outputRect = MTLRegionMake2D(0, 0, outputWidth, outputHeight);
    auto rect = MTLRegionMake2D(0, 0, width, height);
    [textures[1] replaceRegion:outputRect mipmapLevel:0 withBytes:output.data() bytesPerRow:outputWidth * bytes];
    for (unsigned frame = 0; frame < 2; ++frame) {
        for (unsigned y = 0; y < height; ++y) for (unsigned x = 0; x < width; ++x) {
            size_t i = y * width + x;
            Pixel ui = {0, 0, 0, 0};
            bool panel = x >= 16 && x < 80 && y >= 16 && y < 48;
            for (unsigned ch = 0; ch < 3; ++ch) {
                float world = .12f + .62f * float((x * 13 + y * 7 + frame * 53 + ch * 19) % 101) / 100.f;
                float gen = .17f + .21f * ch;
                float foreground = ch == 0 ? .94f : .07f;
                float alpha = panel ? (scene == Scene::Opaque ? 1.f : scene == Scene::Panel || scene == Scene::Overlay ? .5f : 0.f) : 0.f;
                clean[i][ch] = scene == Scene::Transfer ? linear(world) : world;
                generated[i][ch] = gen;
                ui[ch] = alpha * foreground + (1.f - alpha) * world;
                expected[i][ch] = alpha * foreground + (1.f - alpha) * gen;
                if (scene == Scene::Exposure) {
                    ui[ch] = .96f * world + .045f;
                    expected[i][ch] = .96f * gen + .045f;
                }
                if (scene == Scene::Noise) ui[ch] += .4f * p.uiNoiseFloor;
                if (scene == Scene::Overlay) {
                    ui[ch] = panel ? alpha * foreground : .8f;
                    ui[3] = alpha;
                    // RGB10A2 only represents thirds: premultiply and predict in the stored domain.
                    if (pq && panel) {
                        ui[3] = 2.f / 3.f;
                        ui[ch] = ui[3] * foreground;
                        expected[i][ch] = ui[ch] + (1.f - ui[3]) * gen;
                    }
                }
            }
            generated[i][3] = clean[i][3] = 1;
            if (hdr && x == 1 && y == 1) ui[0] = NAN;
            store(hud.data() + i * bytes, format, ui);
        }
        p.historyValid = frame;
        memcpy(buffers[0].contents, &p, sizeof p);
        memset(buffers[1].contents, 0, 20);
        memset(buffers[2].contents, 0, 16);
        memset(buffers[6].contents, 0, 4);
        [textures[0] replaceRegion:rect mipmapLevel:0 withBytes:generated.data() bytesPerRow:width * sizeof(Pixel)];
        [textures[2] replaceRegion:rect mipmapLevel:0 withBytes:clean.data() bytesPerRow:width * sizeof(Pixel)];
        [textures[3] replaceRegion:rect mipmapLevel:0 withBytes:hud.data() bytesPerRow:width * bytes];
        gpu.dispatch(buffers, textures, precomp);
    }
    [textures[1] getBytes:output.data() bytesPerRow:outputWidth * bytes fromRegion:outputRect mipmapLevel:0];
    double error = 0;
    size_t samples = 0;
    for (unsigned y = 0; y < outputHeight; ++y) for (unsigned x = 0; x < outputWidth; ++x) {
        const uint8_t *pixel = output.data() + bytes * (y * outputWidth + x);
        if (x < p.outputX || x >= width + p.outputX || y < p.outputY || y >= height + p.outputY) {
            need(std::all_of(pixel, pixel + bytes, [](uint8_t value) { return value == 0xa5; }), "export overwrote atlas margin");
            continue;
        }
        const Pixel &want = expected[(y - p.outputY) * width + x - p.outputX];
        for (unsigned ch = 0; ch < 3; ++ch) {
            float difference = fabsf(channel(pixel, format, ch) - want[ch]);
            need(std::isfinite(difference), "nonfinite output");
            error += difference;
            ++samples;
        }
    }
    double mae = error / samples;
    if (mae > .008) fprintf(stderr, "scene=%u format=%lu MAE=%.6f\n", unsigned(scene), (unsigned long)format, mae);
    need(mae <= .008, "HUD or generated world mismatch");
    auto stats = static_cast<const uint32_t *>(buffers[1].contents);
    if (precomp) need(stats[0] == 6, "wrong stats sample count");
    if (scene == Scene::Exposure || scene == Scene::Transfer) need(stats[4] < .12 * 4096 * stats[0], "full scene classified as HUD");
    if (scene == Scene::Panel) {
        auto slopes = static_cast<const _Float16 *>(buffers[5].contents);
        need(fabsf(float(slopes[32 * width + 48]) - .5f) < .045f, "50% panel opacity not recovered");
    }
    if (scene == Scene::Transfer) {
        auto votes = static_cast<const uint32_t *>(buffers[2].contents);
        need(votes[3] > votes[2] && votes[3] > votes[0] / 2, "linear hudless transfer not detected");
        Pixel converted;
        [textures[4] getBytes:&converted bytesPerRow:sizeof(Pixel) fromRegion:MTLRegionMake2D(19, 11, 1, 1) mipmapLevel:0];
        need(fabsf(converted[0] - channel(hud.data() + bytes * (11 * width + 19), format, 0)) < .008f, "pair received wrong transfer");
    }
}
} // namespace

int main(int argc, char **argv) { @autoreleasepool { try {
    need(argc >= 2, "usage: anr_ui_test <root> [classic|metal4]");
    GPU gpu(argc > 2 && !strcmp(argv[2], "metal4"), [NSString stringWithUTF8String:argv[1]]);
    unsigned count = 0;
    for (auto format : {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGB10A2Unorm, MTLPixelFormatRGBA16Float}) {
        for (Scene scene : {Scene::None, Scene::Opaque, Scene::Panel, Scene::Exposure, Scene::Noise, Scene::Overlay, Scene::Transfer}) {
            if (scene == Scene::Transfer && format != MTLPixelFormatRGBA8Unorm_sRGB) continue;
            @autoreleasepool { run(gpu, scene, format); }
            ++count;
        }
    }
    printf("ANR HUD: %u two-frame scenarios passed on %s\n", count, gpu.metal4 ? "Metal4" : "Metal3");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "ANR HUD: %s\n", e.what());
    return 1;
} } }

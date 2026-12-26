// SPDX-License-Identifier: MIT
// Load the CrossOver hook in a scratch root and switch modes through panel.conf
// while one game-facing scaler keeps rendering, on classic Metal and Metal 4.
#import <MetalFX/MetalFX.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unistd.h>
#include <vector>

static constexpr int kRenderWidth = 1280, kRenderHeight = 720, kOutputWidth = 1920, kOutputHeight = 1080;

static void require(bool ok, const std::string &message) { if (!ok) throw std::runtime_error(message); }
static double seconds() { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1e9; }
static float halton(int index, int base) {
    float fraction = 1, result = 0;
    for (; index; index /= base) { fraction /= base; result += fraction * (index % base); }
    return result;
}
// Soft waves plus a hard circle, sampled in 0..1 coordinates.
static float scene(float u, float v) {
    const float dx = (u - .7f) * 1.777f, dy = v - .4f;
    return dx * dx + dy * dy < .03f ? .15f : .45f + .2f * sinf(40 * u) * cosf(30 * v);
}

struct Harness {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTL4CommandQueue> queue4 = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTLSharedEvent> event = [device newSharedEvent];
    id<MTLFence> fence = [device newFence];
    id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:nil];
    id<MTLTexture> color, depth, motion, output;
    id<MTLFXTemporalScalerBase> scaler;
    bool metal4;
    uint64_t submitted = 0;
    int frame = 0;
    std::vector<float> truth = std::vector<float>(kOutputWidth * kOutputHeight);

    id<MTLTexture> texture(MTLPixelFormat format, int width, int height, MTLTextureUsage usage, bool shared) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
        d.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;
        d.usage = usage | MTLTextureUsageShaderRead;
        return [device newTextureWithDescriptor:d];
    }

    explicit Harness(bool useMetal4) : metal4(useMetal4) {
        MTLFXTemporalScalerDescriptor *d = [MTLFXTemporalScalerDescriptor new];
        d.inputWidth = kRenderWidth; d.inputHeight = kRenderHeight;
        d.outputWidth = kOutputWidth; d.outputHeight = kOutputHeight;
        d.colorTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA16Float;
        d.depthTextureFormat = MTLPixelFormatR32Float; d.motionTextureFormat = MTLPixelFormatRG16Float;
        scaler = metal4 ? (id)[d newTemporalScalerWithDevice:device compiler:compiler] : (id)[d newTemporalScalerWithDevice:device];
        require(scaler != nil, "no system scaler");
        color = texture(d.colorTextureFormat, kRenderWidth, kRenderHeight, scaler.colorTextureUsage, true);
        depth = texture(d.depthTextureFormat, kRenderWidth, kRenderHeight, scaler.depthTextureUsage, true);
        motion = texture(d.motionTextureFormat, kRenderWidth, kRenderHeight, scaler.motionTextureUsage, true);
        output = texture(d.outputTextureFormat, kOutputWidth, kOutputHeight, scaler.outputTextureUsage | MTLTextureUsageShaderWrite, false);
        const std::vector<float> depths(kRenderWidth * kRenderHeight, .5f);
        const std::vector<uint32_t> still(kRenderWidth * kRenderHeight, 0);
        const MTLRegion region = MTLRegionMake2D(0, 0, kRenderWidth, kRenderHeight);
        [depth replaceRegion:region mipmapLevel:0 withBytes:depths.data() bytesPerRow:kRenderWidth * 4];
        [motion replaceRegion:region mipmapLevel:0 withBytes:still.data() bytesPerRow:kRenderWidth * 4];
        id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        for (id<MTLAllocation> item in @[color, depth, motion, output]) [set addAllocation:item];
        [set commit];
        [queue4 addResidencySet:set];
        for (int y = 0; y < kOutputHeight; ++y)
            for (int x = 0; x < kOutputWidth; ++x)
                truth[y * kOutputWidth + x] = scene((x + .5f) / kOutputWidth, (y + .5f) / kOutputHeight);
    }

    // Returns the wall time of one frame. The game never asks for a reset after the first one.
    double render() {
        const float jx = halton(frame % 8 + 1, 2) - .5f, jy = halton(frame % 8 + 1, 3) - .5f;
        std::vector<_Float16> pixels(kRenderWidth * kRenderHeight * 4);
        for (int y = 0; y < kRenderHeight; ++y)
            for (int x = 0; x < kRenderWidth; ++x) {
                _Float16 *pixel = &pixels[(y * kRenderWidth + x) * 4];
                pixel[0] = pixel[1] = pixel[2] = scene((x + .5f + jx) / kRenderWidth, (y + .5f + jy) / kRenderHeight);
                pixel[3] = 1;
            }
        [color replaceRegion:MTLRegionMake2D(0, 0, kRenderWidth, kRenderHeight) mipmapLevel:0
                   withBytes:pixels.data() bytesPerRow:kRenderWidth * 8];
        const double start = seconds();
        scaler.inputContentWidth = kRenderWidth; scaler.inputContentHeight = kRenderHeight;
        scaler.colorTexture = color; scaler.depthTexture = depth; scaler.motionTexture = motion; scaler.outputTexture = output;
        scaler.jitterOffsetX = -jx; scaler.jitterOffsetY = -jy;
        scaler.motionVectorScaleX = scaler.motionVectorScaleY = 1;
        scaler.preExposure = 1; scaler.depthReversed = YES; scaler.reset = frame == 0;
        ++frame;
        if (!metal4) {
            id<MTLCommandBuffer> command = [queue commandBuffer];
            [(id<MTLFXTemporalScaler>)scaler encodeToCommandBuffer:command];
            [command commit]; [command waitUntilCompleted];
            require(!command.error, "GPU error");
            return seconds() - start;
        }
        scaler.fence = fence;
        id<MTL4CommandBuffer> command = [device newCommandBuffer];
        [allocator reset];
        [command beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder updateFence:fence afterEncoderStages:MTLStageDispatch];
        [encoder endEncoding];
        [(id<MTL4FXTemporalScaler>)scaler encodeToCommandBuffer:command];
        [command endCommandBuffer];
        [queue4 commit:&command count:1];
        [queue4 signalEvent:event value:++submitted];
        require([event waitUntilSignaledValue:submitted timeoutMS:10000], "Metal 4 frame did not finish");
        return seconds() - start;
    }

    double psnr() {
        const NSUInteger rowBytes = kOutputWidth * 8;
        id<MTLBuffer> buffer = [device newBufferWithLength:rowBytes * kOutputHeight options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(kOutputWidth, kOutputHeight, 1) toBuffer:buffer destinationOffset:0
        destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes * kOutputHeight];
        [blit endEncoding]; [command commit]; [command waitUntilCompleted];
        const _Float16 *pixels = (const _Float16 *)buffer.contents;
        double error = 0;
        for (size_t i = 0; i < truth.size(); ++i) {
            const double difference = (double)pixels[i * 4] - truth[i];
            error += std::isfinite(difference) ? difference * difference : 1;
        }
        return 10 * log10(truth.size() / error);
    }
};

static std::string root;
static void select_mode(const char *profile) {
    const std::string path = root + "/dist/crossover/panel.conf", temporary = path + ".tmp";
    FILE *file = fopen(temporary.c_str(), "w");
    require(file && fprintf(file, "sharpness=0\nrcas=0\nprofile=%s\n", profile) > 0 && !fclose(file)
            && !rename(temporary.c_str(), path.c_str()), "cannot save the mode");
}
static std::map<std::string, std::string> status() {
    std::map<std::string, std::string> values;
    NSString *text = [NSString stringWithContentsOfFile:@((root + "/dist/crossover/status.conf").c_str())
                                               encoding:NSUTF8StringEncoding error:nil];
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        const NSRange equals = [line rangeOfString:@"="];
        if (equals.length) values[[line substringToIndex:equals.location].UTF8String] = [line substringFromIndex:NSMaxRange(equals)].UTF8String;
    }
    return values;
}

int main(int argc, char **argv) { @autoreleasepool { try {
    require(argc == 3, "usage: panel_modes_test <repo> <hook.dylib>");
    char temporary[] = "/tmp/fsr4-panel-modes-XXXXXX";
    require(mkdtemp(temporary), "cannot create a scratch root");
    root = temporary;
    NSFileManager *files = NSFileManager.defaultManager;
    for (NSString *name in @[@"build", @"src", @"third_party", @"assets", @"tools", @"patches"])
        [files createSymbolicLinkAtPath:[@(temporary) stringByAppendingPathComponent:name]
                    withDestinationPath:[@(argv[1]) stringByAppendingPathComponent:name] error:nil];
    require([files createDirectoryAtPath:@((root + "/dist/crossover").c_str()) withIntermediateDirectories:YES attributes:nil error:nil],
            "cannot create the settings folder");
    for (const char *key : {"FSR4_PROFILE", "FSR4_VERSION", "FSR4_SETTINGS", "FSR4_GLOBAL_MODE", "FSR4_PANEL", "FSR4_REPLACE", "FSR4_FG"})
        unsetenv(key);
    setenv("FSR4_ROOT", temporary, 1);
    select_mode("int8-lite");
    require(dlopen(argv[2], RTLD_NOW | RTLD_LOCAL), std::string("cannot load the hook: ") + (dlerror() ?: ""));

    for (bool metal4 : {false, true}) {
        Harness game(metal4);
        const std::string prefix = metal4 ? "_M4FXTemporalScalingEffect" : "_MFXTemporalScalingEffect";
        struct Step { const char *profile, *version; std::string variant; };
        for (const Step &step : {Step{"int8-lite", "4.1.2", ""}, Step{"metalfx-v4", "metalfx", prefix + "V4"},
                                 Step{"metalfx-bbr", "metalfx", prefix + "BBR"}, Step{"int8-lite", "4.1.2", ""},
                                 Step{"metalfx-bbr", "metalfx", prefix + "BBR"}, Step{"metalfx-v4", "metalfx", prefix + "V4"}}) {
            select_mode(step.profile);
            double slowest = 0;
            std::map<std::string, std::string> now;
            bool selected = false;
            const double start = seconds();
            // FSR may compile shaders on its first frame, so only MetalFX has a frame time limit.
            while (!selected && seconds() - start < 60) {
                slowest = fmax(slowest, game.render());
                now = status();
                selected = now["active"] == "1" && now["profile"] == step.profile && now["fsr_version"] == step.version
                        && now["reason"].empty() && (step.variant.empty() || now["variant"] == step.variant);
                usleep(5000);
            }
            const double waited = seconds() - start;
            require(selected, std::string(step.profile) + " did not start: variant=" + now["variant"] + " reason=" + now["reason"]);
            // The hook publishes its status twice a second.
            for (const double settled = seconds() + .8; seconds() < settled;) slowest = fmax(slowest, game.render());
            now = status();
            const double quality = game.psnr();
            printf("%-7s %-11s %-32s %.2f dB, ready in %.1f s, slowest frame %.0f ms\n", metal4 ? "Metal 4" : "classic",
                   step.profile, now["variant"].c_str(), quality, waited, slowest * 1000);
            fflush(stdout);
            require(quality > 35, "the picture is wrong");
            require(now["rw"] == "1280" && now["uw"] == "1920" && atof(now["frame_ms"].c_str()) > 0, "wrong status");
            require(step.variant.empty() || slowest < 1.5, "a MetalFX mode froze the game");
        }
    }
    [files removeItemAtPath:@(temporary) error:nil];
    puts("panel MetalFX modes passed");
    return 0;
} catch (const std::exception &error) { fprintf(stderr, "panel modes: %s\n", error.what()); return 1; } } }

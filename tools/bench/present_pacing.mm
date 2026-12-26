// SPDX-License-Identifier: MIT
// Measures when generated frames really reach the display. Drives the real FG
// hook and ANR runtime through a CAMetalLayer window, like a game that presents
// an interpolated frame followed by the rendered one.
//
// Animation error is the difference between the time that passed on screen and
// the time that passed in the game between two neighbouring frames. Perfect
// pacing gives zero even when the frame rate changes.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include "../../src/anr/anr_live.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" int fsr4_anr_in_extra_present(void);
extern "C" int fsr4_anr_selected_mode(void);
extern "C" void fsr4_anr_refresh_settings(void);

namespace {

void need(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }

enum class Kind { FirstGenerated, SecondGenerated, Rendered };

struct Frame {
    unsigned cycle;
    Kind kind;
    double acquireWait;
    double contentTime = 0.0;
    double shown = -1.0;     // -1: no callback yet, 0: skipped by the display
    double called = 0.0;     // when the presented callback ran
    double target = 0.0;     // display time requested by the pacer, if any
    double queued = 0.0;     // when that request was made
};

struct Options {
    std::string root, runtime, mode = "anr3x", csv;
    double fps = 20.0, jitter = 0.0, seconds = 8.0, burnMs = 0.0, gpuMs = 0.0;
    int api = 4;
    bool sync = true, fullscreen = false;
    unsigned virtualHz = 0;
    unsigned width = 1280, height = 720;
};

// Private CoreGraphics classes, used only by this bench to test refresh rates
// the built-in display lacks. The display disappears with this process.
id g_virtualDisplay = nil;

NSScreen *addVirtualScreen(unsigned hz) {
    Class descriptorClass = NSClassFromString(@"CGVirtualDisplayDescriptor");
    Class modeClass = NSClassFromString(@"CGVirtualDisplayMode");
    Class settingsClass = NSClassFromString(@"CGVirtualDisplaySettings");
    Class displayClass = NSClassFromString(@"CGVirtualDisplay");
    if (!descriptorClass || !modeClass || !settingsClass || !displayClass) return nil;
    id descriptor = [descriptorClass new];
    [descriptor setValue:dispatch_get_main_queue() forKey:@"queue"];
    [descriptor setValue:@"FSR4 pacing bench" forKey:@"name"];
    [descriptor setValue:@1920 forKey:@"maxPixelsWide"];
    [descriptor setValue:@1080 forKey:@"maxPixelsHigh"];
    [descriptor setValue:[NSValue valueWithSize:NSMakeSize(530, 300)] forKey:@"sizeInMillimeters"];
    [descriptor setValue:@0x4653 forKey:@"vendorID"];
    [descriptor setValue:@0x5234 forKey:@"productID"];
    [descriptor setValue:@(hz) forKey:@"serialNum"];
    g_virtualDisplay = ((id(*)(id, SEL, id))objc_msgSend)([displayClass alloc], NSSelectorFromString(@"initWithDescriptor:"), descriptor);
    if (!g_virtualDisplay) return nil;
    id mode = ((id(*)(id, SEL, unsigned, unsigned, double))objc_msgSend)(
        [modeClass alloc], NSSelectorFromString(@"initWithWidth:height:refreshRate:"), 1920u, 1080u, (double)hz);
    id settings = [settingsClass new];
    [settings setValue:@[mode] forKey:@"modes"];
    if (!((BOOL(*)(id, SEL, id))objc_msgSend)(g_virtualDisplay, NSSelectorFromString(@"applySettings:"), settings)) return nil;
    const unsigned displayID = [[g_virtualDisplay valueForKey:@"displayID"] unsignedIntValue];
    fprintf(stderr, "virtual display id %u\n", displayID);
    const NSDate *limit = [NSDate dateWithTimeIntervalSinceNow:5];
    while (limit.timeIntervalSinceNow > 0) {
        // Screen changes arrive as application events.
        NSEvent *event = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:[NSDate dateWithTimeIntervalSinceNow:0.1]
                                               inMode:NSDefaultRunLoopMode dequeue:YES];
        if (event) [NSApp sendEvent:event];
        for (NSScreen *screen in NSScreen.screens)
            if ([screen.deviceDescription[@"NSScreenNumber"] unsignedIntValue] == displayID) return screen;
    }
    return nil;
}

std::mutex g_mutex;
std::deque<Frame> g_frames;  // References stay valid while frames are added.
thread_local unsigned g_cycle = 0;
thread_local Kind g_kind = Kind::FirstGenerated;
IMP g_nextDrawable = nullptr;

IMP g_presentAtTime = nullptr;
const char kFrameKey = 0;

// Metal 3 command buffers reach this method too.
void recordedPresentAtTime(id self, SEL selector, CFTimeInterval time) {
    if (NSValue *value = objc_getAssociatedObject(self, &kFrameKey)) {
        std::lock_guard<std::mutex> lock(g_mutex);
        Frame *frame = (Frame *)value.pointerValue;
        frame->target = time;
        frame->queued = CACurrentMediaTime();
    }
    ((void(*)(id, SEL, CFTimeInterval))g_presentAtTime)(self, selector, time);
}

id recordedNextDrawable(id self, SEL selector) {
    const double begin = CACurrentMediaTime();
    id<CAMetalDrawable> drawable = ((id(*)(id, SEL))g_nextDrawable)(self, selector);
    if (!drawable) return nil;
    const Kind kind = fsr4_anr_in_extra_present() ? Kind::SecondGenerated : g_kind;
    Frame *frame;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_frames.push_back({g_cycle, kind, CACurrentMediaTime() - begin});
        frame = &g_frames.back();
    }
    objc_setAssociatedObject(drawable, &kFrameKey, [NSValue valueWithPointer:frame], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    [drawable addPresentedHandler:^(id<MTLDrawable> done) {
        std::lock_guard<std::mutex> lock(g_mutex);
        frame->shown = done.presentedTime;
        frame->called = CACurrentMediaTime();
    }];
    return drawable;
}

id<MTLTexture> makeTexture(id<MTLDevice> device, unsigned w, unsigned h, MTLPixelFormat format) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    return [device newTextureWithDescriptor:d];
}

// Stands in for the game's own rendering, so frames finish on the GPU well
// after the CPU submitted them.
struct GpuLoad {
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> sink;
    id<MTL4ArgumentTable> arguments;
    id<MTLResidencySet> residency;
    NSUInteger threads = 0;

    GpuLoad(id<MTLDevice> device, id<MTLCommandQueue> queue, double milliseconds) {
        if (milliseconds <= 0) return;
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void load(device float *sink [[buffer(0)]],"
            "uint id [[thread_position_in_grid]]) { float v = id * 1e-6f;"
            "for (int i = 0; i < 4096; ++i) v = fma(v, 1.0000001f, 0.5f / (v + 1.0f)); sink[id & 1023] = v; }"
            options:nil error:&error];
        need(library != nil, "GPU load library failed");
        pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"load"] error:&error];
        need(pipeline != nil, "GPU load pipeline failed");
        sink = [device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        MTL4ArgumentTableDescriptor *table = [MTL4ArgumentTableDescriptor new];
        table.maxBufferBindCount = 1;
        arguments = [device newArgumentTableWithDescriptor:table error:&error];
        [arguments setAddress:sink.gpuAddress atIndex:0];
        residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        [residency addAllocation:sink];
        [residency commit];
        threads = 65536;
        for (int pass = 0; pass < 6; ++pass) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encode([cb computeCommandEncoder]);
            [cb commit];
            [cb waitUntilCompleted];
            const double took = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            threads = std::max<NSUInteger>(1024, NSUInteger(threads * std::clamp(milliseconds / std::max(took, 0.01), 0.1, 10.0)));
        }
    }
    // A game frame is many passes, which lets other queues in between.
    static constexpr unsigned kPasses = 32;
    void encode(id<MTLComputeCommandEncoder> encoder) const {
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:sink offset:0 atIndex:0];
        for (unsigned i = 0; i < kPasses; ++i)
            [encoder dispatchThreads:MTLSizeMake(threads / kPasses, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
    }
    void encode4(id<MTL4CommandBuffer> cb) const {
        [cb useResidencySet:residency];
        id<MTL4ComputeCommandEncoder> encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:arguments];
        for (unsigned i = 0; i < kPasses; ++i) {
            [encoder dispatchThreads:MTLSizeMake(threads / kPasses, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
        }
        // Interpolation reads what the game rendered.
        [encoder barrierAfterStages:MTLStageDispatch beforeQueueStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
        [encoder endEncoding];
    }
};

void sleepUntil(double deadline) {
    for (double left = deadline - CACurrentMediaTime(); left > 0; left = deadline - CACurrentMediaTime()) {
        if (left > 0.0015) std::this_thread::sleep_for(std::chrono::duration<double>(left - 0.001));
        else std::this_thread::yield();
    }
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[std::min(values.size() - 1, (size_t)(p * values.size()))];
}

void runGame(const Options &o, CAMetalLayer *layer, id<MTLDevice> device) {
    const bool metal4 = o.api == 4;
    const auto format = MTLPixelFormatRGB10A2Unorm;
    NSError *error = nil;
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.inputWidth = d.outputWidth = o.width;
    d.inputHeight = d.outputHeight = o.height;
    d.colorTextureFormat = d.outputTextureFormat = d.uiTextureFormat = format;
    d.depthTextureFormat = MTLPixelFormatR32Float;
    d.motionTextureFormat = MTLPixelFormatRG16Float;
    id fg = metal4
        ? (id)[d newFrameInterpolatorWithDevice:device
                                   compiler:[device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error]]
        : (id)[d newFrameInterpolatorWithDevice:device];
    need(fg != nil, "no MetalFX frame interpolator");
    id<MTLFXFrameInterpolatorBase> base = fg;
    base.colorTexture = makeTexture(device, o.width, o.height, format);
    base.prevColorTexture = makeTexture(device, o.width, o.height, format);
    base.depthTexture = makeTexture(device, o.width, o.height, MTLPixelFormatR32Float);
    base.motionTexture = makeTexture(device, o.width, o.height, MTLPixelFormatRG16Float);
    base.outputTexture = makeTexture(device, o.width, o.height, format);
    base.motionVectorScaleX = base.motionVectorScaleY = 1;
    base.nearPlane = 0.1f;
    base.farPlane = 1000;
    base.fieldOfView = 60;
    base.aspectRatio = float(o.width) / o.height;
    base.deltaTime = 1.0 / o.fps;
    base.shouldResetHistory = YES;

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTL4CommandQueue> queue4 = [device newMTL4CommandQueue];
    id<MTLSharedEvent> event = [device newSharedEvent];
    const GpuLoad load(device, queue, o.gpuMs);
    // Games let the CPU run at most this many frames ahead of the GPU.
    constexpr unsigned kInFlight = 2;
    constexpr unsigned kRing = 8;
    id<MTL4CommandAllocator> allocators[kRing];
    uint64_t signals[kRing] = {}, token = 0;
    for (auto &a : allocators) a = [device newCommandAllocator];

    auto clearPass = [](id<CAMetalDrawable> drawable, double shade) {
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(shade, 0.2, 0.3, 1);
        return pass;
    };
    auto present = [&](Kind kind, unsigned ring) {
        g_kind = kind;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        need(drawable != nil, "nextDrawable returned nil");
        const double shade = kind == Kind::Rendered ? 0.25 : 0.3;
        if (metal4) {
            auto cb = [device newCommandBuffer];
            [cb beginCommandBufferWithAllocator:allocators[ring]];
            [cb useResidencySet:layer.residencySet];
            MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
            pass.colorAttachments[0] = clearPass(drawable, shade).colorAttachments[0];
            [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
            [cb endCommandBuffer];
            id<MTL4CommandBuffer> buffers[] = {cb};
            [queue4 waitForDrawable:drawable];
            [queue4 commit:buffers count:1];
            [queue4 signalDrawable:drawable];
            [drawable present];
        } else {
            auto cb = [queue commandBuffer];
            [[cb renderCommandEncoderWithDescriptor:clearPass(drawable, shade)] endEncoding];
            [cb presentDrawable:drawable];
            [cb commit];
        }
    };

    const unsigned cycles = (unsigned)(o.fps * o.seconds);
    std::vector<double> gameTime(cycles);
    double next = CACurrentMediaTime() + 0.05;
    srand48(1);
    for (unsigned n = 0; n < cycles; ++n) { @autoreleasepool {
        sleepUntil(next);
        if (token >= kInFlight) need([event waitUntilSignaledValue:token + 1 - kInFlight timeoutMS:5000], "GPU timeout");
        gameTime[n] = CACurrentMediaTime();
        // A game that fell behind continues from now instead of rushing frames.
        next = std::max(next, gameTime[n] - 0.002) + (1.0 + o.jitter * (2 * drand48() - 1)) / o.fps;
        g_cycle = n;
        const unsigned ring = n % kRing;
        // CPU and GPU cost of the frame itself comes after its simulation time.
        if (o.burnMs > 0) sleepUntil(gameTime[n] + o.burnMs * 1e-3);
        if (metal4) {
            if (signals[ring]) need([event waitUntilSignaledValue:signals[ring] timeoutMS:5000], "GPU timeout");
            [allocators[ring] reset];
            auto cb = [device newCommandBuffer];
            [cb beginCommandBufferWithAllocator:allocators[ring]];
            if (load.threads) load.encode4(cb);
            [(id<MTL4FXFrameInterpolator>)fg encodeToCommandBuffer:cb];
            [cb endCommandBuffer];
            id<MTL4CommandBuffer> buffers[] = {cb};
            [queue4 commit:buffers count:1];
        } else {
            auto cb = [queue commandBuffer];
            if (load.threads) load.encode([cb computeCommandEncoder]);
            [(id<MTLFXFrameInterpolator>)fg encodeToCommandBuffer:cb];
            [cb commit];
        }
        base.shouldResetHistory = NO;
        present(Kind::FirstGenerated, ring);
        present(Kind::Rendered, ring);
        if (metal4) {
            [queue4 signalEvent:event value:++token];
            signals[ring] = token;
        } else {
            auto cb = [queue commandBuffer];
            [cb encodeSignalEvent:event value:++token];
            [cb commit];
        }
    }}
    std::this_thread::sleep_for(std::chrono::milliseconds(700));

    std::lock_guard<std::mutex> lock(g_mutex);
    const double phases = o.mode == "anr3x" ? 3.0 : 2.0;
    std::vector<double> gap[3], errors, wait, latency;
    unsigned skipped = 0, measured = 0, reversed = 0, extras = 0;
    const Frame *previous = nullptr;
    FILE *csv = o.csv.empty() ? nullptr : fopen(o.csv.c_str(), "w");
    if (csv) fprintf(csv, "cycle,kind,content_ms,shown_ms,gap_ms,wait_ms,queued_ms,target_ms\n");
    const unsigned warmup = std::min(cycles / 4, 40u);
    std::vector<double> callbackDelay;
    // The extra frame can be acquired on another thread. It belongs to the
    // generated frame that was on screen before it.
    std::vector<Frame *> shownOrder;
    for (auto &f : g_frames) {
        // Virtual displays report no presentation time. The callback is the
        // closest available moment; see the delay printed for real displays.
        if (f.shown <= 0 && o.virtualHz && f.called > 0) f.shown = f.called;
        shownOrder.push_back(&f);
    }
    std::stable_sort(shownOrder.begin(), shownOrder.end(), [](const Frame *a, const Frame *b) { return a->shown < b->shown; });
    unsigned currentCycle = 0;
    for (Frame *f : shownOrder) {
        if (f->kind == Kind::SecondGenerated) f->cycle = currentCycle;
        else if (f->shown > 0) currentCycle = f->cycle;
    }
    for (Frame *entry : shownOrder) {
        Frame &f = *entry;
        if (f.shown > 0) callbackDelay.push_back((f.called - f.shown) * 1e3);
        if (f.cycle < std::max(warmup, 1u)) continue;
        const double from = gameTime[f.cycle - 1], step = gameTime[f.cycle] - from;
        const double phase = f.kind == Kind::Rendered ? 1.0 : f.kind == Kind::FirstGenerated ? 1.0 / phases : 2.0 / phases;
        f.contentTime = from + step * phase;
        extras += f.kind == Kind::SecondGenerated;
        ++measured;
        wait.push_back(f.acquireWait * 1e3);
        if (f.shown <= 0) { ++skipped; continue; }
        if (f.kind == Kind::Rendered) latency.push_back((f.shown - gameTime[f.cycle]) * 1e3);
        if (previous) {
            const double shownGap = (f.shown - previous->shown) * 1e3;
            reversed += f.contentTime <= previous->contentTime;
            gap[(int)f.kind].push_back(shownGap);
            errors.push_back(std::fabs(shownGap - (f.contentTime - previous->contentTime) * 1e3));
            if (csv) fprintf(csv, "%u,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", f.cycle, (int)f.kind,
                             (f.contentTime - gameTime[0]) * 1e3, (f.shown - gameTime[0]) * 1e3, shownGap, f.acquireWait * 1e3,
                             (f.queued - gameTime[0]) * 1e3, (f.target - gameTime[0]) * 1e3);
        }
        previous = &f;
    }
    if (csv) fclose(csv);
    double sum = 0, total = 0;
    for (double e : errors) sum += e * e;
    for (auto &g : gap) for (double value : g) total += value;
    printf("mode=%s api=%d sync=%d fps=%.1f jitter=%.2f burn=%.1f gpu=%.1f | out=%.1f fps, game=%.1f fps, extras=%u, skipped=%u/%u, reversed=%u\n",
           o.mode.c_str(), o.api, o.sync, o.fps, o.jitter, o.burnMs, o.gpuMs, errors.size() / (total * 1e-3),
           (cycles - 1) / (gameTime.back() - gameTime.front()), extras, skipped, measured, reversed);
    if (!callbackDelay.empty()) fprintf(stderr, "callback delay after display ms: p5=%.2f median=%.2f p95=%.2f\n",
        percentile(callbackDelay, .05), percentile(callbackDelay, .5), percentile(callbackDelay, .95));
    printf("  gap median ms: first=%.2f second=%.2f rendered=%.2f | p95: %.2f %.2f %.2f\n",
           percentile(gap[0], .5), percentile(gap[1], .5), percentile(gap[2], .5),
           percentile(gap[0], .95), percentile(gap[1], .95), percentile(gap[2], .95));
    printf("  animation error ms: rms=%.3f median=%.3f p95=%.3f max=%.3f | latency median=%.2f p95=%.2f | nextDrawable p95=%.2f\n",
           std::sqrt(sum / std::max<size_t>(errors.size(), 1)), percentile(errors, .5), percentile(errors, .95),
           percentile(errors, 1), percentile(latency, .5), percentile(latency, .95), percentile(wait, .95));
}

}  // namespace

int main(int argc, char **argv) { @autoreleasepool {
    Options o;
    try {
        need(argc >= 3, "usage: present_pacing <root> <anr-runtime> [--mode anr3x|anr|metalfx] [--fps N] [--jitter 0..1] "
                        "[--burn cpu-ms] [--gpu gpu-ms] [--api 3|4] [--sync 0|1] [--seconds N] [--size WxH] [--fullscreen] [--virtual-hz N] [--csv path]");
        o.root = argv[1];
        o.runtime = argv[2];
        for (int i = 3; i < argc; ++i) {
            const std::string name = argv[i];
            if (name == "--fullscreen") { o.fullscreen = true; continue; }
            need(i + 1 < argc, "missing option value");
            const char *value = argv[++i];
            if (name == "--mode") o.mode = value;
            else if (name == "--fps") o.fps = atof(value);
            else if (name == "--jitter") o.jitter = atof(value);
            else if (name == "--burn") o.burnMs = atof(value);
            else if (name == "--gpu") o.gpuMs = atof(value);
            else if (name == "--api") o.api = atoi(value);
            else if (name == "--sync") o.sync = atoi(value) != 0;
            else if (name == "--seconds") o.seconds = atof(value);
            else if (name == "--virtual-hz") o.virtualHz = (unsigned)atoi(value);
            else if (name == "--csv") o.csv = value;
            else if (name == "--size") need(sscanf(value, "%ux%u", &o.width, &o.height) == 2, "bad size");
            else need(false, "unknown option");
        }
        need(!o.fullscreen || o.virtualHz, "--fullscreen would cover the user's screen; use it with --virtual-hz");
        need(o.fps >= 5 && o.fps <= 240 && o.seconds >= 2, "bad rate or duration");
        setenv("FSR4_ROOT", o.root.c_str(), 1);
        setenv("FSR4_ANR_RUNTIME", o.runtime.c_str(), 1);
        setenv("FSR4_FG_SETTINGS", "none", 1);
        setenv("FSR4_ANR_STATUS_DISABLED", "1", 1);
        setenv("FSR4_ANR_COLOR", "pq10", 1);
        setenv("FSR4_FG", o.mode.c_str(), 1);
        fsr4_anr_refresh_settings();
        need(fsr4_anr_selected_mode() == (o.mode == "anr3x" ? 2 : o.mode == "anr" ? 1 : 0), "mode was not selected");
    } catch (const std::exception &e) {
        fprintf(stderr, "present_pacing: %s\n", e.what());
        return 2;
    }

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    [NSApplication sharedApplication];
    NSApp.activationPolicy = NSApplicationActivationPolicyAccessory;
    [NSApp finishLaunching];
    NSScreen *target = o.virtualHz ? addVirtualScreen(o.virtualHz) : NSScreen.mainScreen;
    if (!target) {
        fprintf(stderr, "present_pacing: virtual display unavailable\n");
        return 2;
    }
    if (o.virtualHz) fprintf(stderr, "virtual display: %ld Hz\n", (long)target.maximumFramesPerSecond);
    const NSRect screen = target.frame;
    const NSRect frame = o.fullscreen ? screen : NSMakeRect(NSMaxX(screen) - 72, NSMinY(screen) + 8, 64, 36);
    NSWindow *window = [[NSWindow alloc] initWithContentRect:frame styleMask:NSWindowStyleMaskBorderless
                                                     backing:NSBackingStoreBuffered defer:NO];
    window.level = o.fullscreen ? NSScreenSaverWindowLevel : NSFloatingWindowLevel;
    window.ignoresMouseEvents = YES;
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.device = device;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.drawableSize = CGSizeMake(o.width, o.height);
    layer.maximumDrawableCount = 3;
    layer.displaySyncEnabled = o.sync;
    layer.opaque = YES;
    window.contentView.layer = layer;
    window.contentView.wantsLayer = YES;
    [window setFrame:frame display:NO];
    [window orderFrontRegardless];

    Method method = class_getInstanceMethod(CAMetalLayer.class, @selector(nextDrawable));
    g_nextDrawable = method_setImplementation(method, (IMP)recordedNextDrawable);
    method = class_getInstanceMethod(NSClassFromString(@"CAMetalDrawable"), @selector(presentAtTime:));
    if (method) g_presentAtTime = method_setImplementation(method, (IMP)recordedPresentAtTime);
    const Options *options = &o;
    std::thread([options, layer, device] {
        int code = 0;
        try { runGame(*options, layer, device); }
        catch (const std::exception &e) { fprintf(stderr, "present_pacing: %s\n", e.what()); code = 1; }
        fflush(stdout);
        _Exit(code);
    }).detach();
    [NSApp run];
}}

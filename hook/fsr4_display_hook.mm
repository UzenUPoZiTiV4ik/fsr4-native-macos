// SPDX-License-Identifier: MIT
// Live macOS display sync (VSync / ProMotion / FreeSync VRR), precision FPS
// limiter, and 16x anisotropic filtering hook for D3DMetal / CrossOver.
// Activates only when FSR4_ROOT is set. Zero device creation at dlopen time.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <dispatch/dispatch.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include "../src/common/fsr4_display_settings.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <libproc.h>
#include <time.h>
#include <unistd.h>

extern "C" int fsr4_anr_in_extra_present(void) __attribute__((weak_import));
extern "C" int fsr4_anr_is_3x_layer(void *layer) __attribute__((weak_import));

namespace {

std::atomic<int> g_vsyncMode{0};      // fsr4_display::VSyncMode
std::atomic<int> g_fpsLimit{0};       // 0=off, -1=auto_vrr, >0=explicit fps
std::atomic<int> g_anisoForce{0};     // 0=game, 2/4/8/16
std::atomic<double> g_refreshHz{60.0};
std::atomic<double> g_measuredFps{0.0};
std::atomic<uint64_t> g_lastPresentNs{0};
std::atomic<uint64_t> g_configGen{1};
std::atomic<bool> g_hooksInstalled{false};
std::atomic<bool> g_statusInFlight{false};

std::mutex g_settingsMutex;
std::mutex g_samplerMutex;
std::map<Class, IMP> g_origNewSampler;

IMP g_origSetDisplaySync = NULL;
IMP g_origSetDevice = NULL;
IMP g_origNextDrawable = NULL;
dispatch_source_t g_displayTimer = nil;
const void *kLayerStateKey = &kLayerStateKey;

uint64_t mono_ns() {
    static mach_timebase_info_data_t tb = {};
    if (!tb.denom) mach_timebase_info(&tb);
    const uint64_t t = mach_absolute_time();
    return (uint64_t)((__uint128_t)t * tb.numer / tb.denom);
}

dispatch_queue_t display_io_queue() {
    static dispatch_queue_t q = dispatch_queue_create("org.fsr4mac.display-status-io", DISPATCH_QUEUE_SERIAL);
    return q;
}

double query_display_refresh_hz() {
    double hz = 0.0;
    CGDirectDisplayID displayId = CGMainDisplayID();
    if (CGDisplayModeRef mode = CGDisplayCopyDisplayMode(displayId)) {
        hz = CGDisplayModeGetRefreshRate(mode);
        CGDisplayModeRelease(mode);
    }
    // On ProMotion or variable-refresh displays, CGDisplayModeGetRefreshRate may
    // return 0. Query NSScreen.mainScreen.maximumFramesPerSecond if AppKit is loaded.
    if (!(hz >= 30.0 && hz <= 480.0)) {
        Class screenCls = objc_getClass("NSScreen");
        if (screenCls) {
            id mainScreen = ((id(*)(id, SEL))objc_msgSend)(screenCls, @selector(mainScreen));
            SEL maxFpsSel = @selector(maximumFramesPerSecond);
            if (mainScreen && [mainScreen respondsToSelector:maxFpsSel]) {
                NSInteger maxFps = ((NSInteger(*)(id, SEL))objc_msgSend)(mainScreen, maxFpsSel);
                if (maxFps >= 30 && maxFps <= 480) hz = (double)maxFps;
            }
        }
    }
    return (hz >= 30.0 && hz <= 480.0) ? hz : 60.0;
}

void write_display_status_file(const std::string &path, const std::string &payload) {
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    FILE *f = fopen(tmp.c_str(), "w");
    if (!f) return;
    fwrite(payload.data(), 1, payload.size(), f);
    fclose(f);
    rename(tmp.c_str(), path.c_str());
}

std::string process_name() {
    char name[256] = {};
    return proc_name(getpid(), name, sizeof name) > 0 ? name : "";
}

void publish_display_status(bool sync) {
    if (const char *disabled = getenv("FSR4_DISPLAY_STATUS_DISABLED")) {
        if (!strcmp(disabled, "1")) return;
    }
    const char *root = getenv("FSR4_ROOT");
    if (!root || !*root) return;
    // Wine names the process after the hook loads, so read the name each time.
    if (!fsr4_display::owns_display_status(process_name(), g_lastPresentNs.load(std::memory_order_relaxed),
                                           mono_ns())) return;
    if (!sync && g_statusInFlight.exchange(true, std::memory_order_acq_rel)) return;
    const auto vsync = static_cast<fsr4_display::VSyncMode>(g_vsyncMode.load(std::memory_order_relaxed));
    const int fpsLimit = g_fpsLimit.load(std::memory_order_relaxed);
    const int aniso = g_anisoForce.load(std::memory_order_relaxed);
    const double hz = g_refreshHz.load(std::memory_order_relaxed);
    const auto effVsync = fsr4_display::effective_vsync(vsync, fpsLimit);
    const int effCap = fsr4_display::effective_fps_cap(fpsLimit, hz);
    const double measured = g_measuredFps.load(std::memory_order_relaxed);
    char buf[512];
    int len = snprintf(buf, sizeof buf,
                       "t=%ld\npid=%d\nhz=%.1f\nvsync=%s\nvsync_effective=%s\n"
                       "fps_limit=%s\nfps_cap=%d\nanisotropy=%d\nmeasured_fps=%.1f\n",
                       (long)time(nullptr), (int)getpid(), hz,
                       fsr4_display::vsync_name(vsync), fsr4_display::vsync_name(effVsync),
                       fsr4_display::fps_limit_name(fpsLimit).c_str(), effCap, aniso, measured);
    if (len <= 0) {
        if (!sync) g_statusInFlight.store(false, std::memory_order_release);
        return;
    }
    const std::string path = std::string(root) + "/dist/crossover/display-status.conf";
    std::string payload(buf, std::min<size_t>((size_t)len, sizeof(buf) - 1));
    if (sync) {
        write_display_status_file(path, payload);
    } else {
        dispatch_async(display_io_queue(), ^{
            write_display_status_file(path, payload);
            g_statusInFlight.store(false, std::memory_order_release);
        });
    }
}

id hooked_newSamplerState(id self, SEL _cmd, id descriptor) {
    IMP orig = NULL;
    {
        std::lock_guard<std::mutex> lock(g_samplerMutex);
        for (Class c = object_getClass(self); c && !orig; c = class_getSuperclass(c)) {
            auto it = g_origNewSampler.find(c);
            if (it != g_origNewSampler.end()) orig = it->second;
        }
    }
    if (!orig) return nil;
    const int aniso = g_anisoForce.load(std::memory_order_relaxed);
    MTLSamplerDescriptor *desc = descriptor;
    if (aniso > 1 && desc
        && desc.minFilter == MTLSamplerMinMagFilterLinear
        && desc.magFilter == MTLSamplerMinMagFilterLinear
        && desc.mipFilter != MTLSamplerMipFilterNotMipmapped
        && (int)desc.maxAnisotropy < aniso) {
        MTLSamplerDescriptor *copy = [desc copy];
        copy.maxAnisotropy = (NSUInteger)aniso;
        return ((id(*)(id, SEL, id))orig)(self, _cmd, copy);
    }
    return ((id(*)(id, SEL, id))orig)(self, _cmd, descriptor);
}

void attach_sampler_hook(id<MTLDevice> device) {
    if (!device) return;
    Class cls = object_getClass(device);
    if (!cls) return;
    std::lock_guard<std::mutex> lock(g_samplerMutex);
    if (g_origNewSampler.count(cls)) return;
    SEL sel = @selector(newSamplerStateWithDescriptor:);
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    IMP cur = method_getImplementation(m);
    if (cur == (IMP)hooked_newSamplerState) return;
    g_origNewSampler[cls] = cur;
    class_addMethod(cls, sel, cur, method_getTypeEncoding(m));
    method_setImplementation(class_getInstanceMethod(cls, sel), (IMP)hooked_newSamplerState);
}

} // namespace

@interface Fsr4LayerPacer : NSObject {
@public
    BOOL gameRequestedSync;
    BOOL hasGameRequest;
    uint64_t appliedGen;
    uint64_t nextDeadlineNs;
    uint64_t lastSampleNs;
    double emaPresentPeriodSec;
    BOOL deviceAttached;
}
@end

@implementation Fsr4LayerPacer
- (instancetype)init {
    self = [super init];
    if (self) {
        gameRequestedSync = YES;
        hasGameRequest = NO;
        appliedGen = 0;
        nextDeadlineNs = 0;
        lastSampleNs = 0;
        emaPresentPeriodSec = 0.0;
        deviceAttached = NO;
    }
    return self;
}
@end

namespace {

Fsr4LayerPacer *layer_state(CAMetalLayer *layer) {
    Fsr4LayerPacer *st = objc_getAssociatedObject(layer, kLayerStateKey);
    if (!st) {
        st = [Fsr4LayerPacer new];
        st->gameRequestedSync = layer.displaySyncEnabled;
        objc_setAssociatedObject(layer, kLayerStateKey, st, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return st;
}

BOOL desired_sync_for_layer(Fsr4LayerPacer *st) {
    const auto vsync = static_cast<fsr4_display::VSyncMode>(g_vsyncMode.load(std::memory_order_relaxed));
    const int fpsLimit = g_fpsLimit.load(std::memory_order_relaxed);
    const auto eff = fsr4_display::effective_vsync(vsync, fpsLimit);
    if (eff == fsr4_display::VSyncMode::ForceOn) return YES;
    if (eff == fsr4_display::VSyncMode::ForceOff) return NO;
    return st->gameRequestedSync;
}

void apply_sync_if_needed(CAMetalLayer *layer, Fsr4LayerPacer *st) {
    if (!g_origSetDisplaySync) return;
    const uint64_t gen = g_configGen.load(std::memory_order_acquire);
    const BOOL want = desired_sync_for_layer(st);
    if (st->appliedGen != gen || layer.displaySyncEnabled != want) {
        ((void(*)(id, SEL, BOOL))g_origSetDisplaySync)(layer, @selector(setDisplaySyncEnabled:), want);
        st->appliedGen = gen;
    }
}

void pace_before_next_drawable(CAMetalLayer *layer, Fsr4LayerPacer *st) {
    const bool inExtra = fsr4_anr_in_extra_present && fsr4_anr_in_extra_present() != 0;
    if (inExtra) return;
    const CGSize sz = layer.drawableSize;
    if (sz.width < 64.0 || sz.height < 64.0) return;

    const int fpsLimit = g_fpsLimit.load(std::memory_order_relaxed);
    const double hz = g_refreshHz.load(std::memory_order_relaxed);
    const int cap = fsr4_display::effective_fps_cap(fpsLimit, hz);
    const bool anr3x = fsr4_anr_is_3x_layer && fsr4_anr_is_3x_layer((__bridge void *)layer) != 0;

    if (cap > 0) {
        // In ANR 3x, D3DMetal calls nextDrawable twice per 3 presented frames
        // (I_{1/3} and R_n); each D3DMetal call paces 1.5 output frames so total
        // presented output matches `cap`.
        double periodNs = 1e9 / (double)cap;
        if (anr3x) periodNs *= 1.5;
        const uint64_t periodU64 = (uint64_t)periodNs;
        uint64_t now = mono_ns();
        if (st->nextDeadlineNs == 0 || now >= st->nextDeadlineNs + periodU64) {
            // First frame or after a hitch: re-anchor cleanly without bursting.
            st->nextDeadlineNs = now + periodU64;
        } else {
            const uint64_t deadline = st->nextDeadlineNs;
            if (now < deadline) {
                constexpr uint64_t kSpinMarginNs = 1200000ULL; // 1.2 ms hybrid spin tail
                while (now + kSpinMarginNs < deadline) {
                    const uint64_t sleepNs = (deadline - now) - kSpinMarginNs;
                    const useconds_t us = (useconds_t)std::min<uint64_t>(sleepNs / 1000ULL, 50000ULL);
                    if (us >= 200u) usleep(us);
                    else break;
                    now = mono_ns();
                }
                while (now < deadline) {
                    std::this_thread::yield();
                    now = mono_ns();
                }
            }
            st->nextDeadlineNs = deadline + periodU64;
            if (now > st->nextDeadlineNs) st->nextDeadlineNs = now + periodU64;
        }
    } else {
        st->nextDeadlineNs = 0;
    }

    const uint64_t tNow = mono_ns();
    if (st->lastSampleNs != 0 && tNow > st->lastSampleNs) {
        const double dt = double(tNow - st->lastSampleNs) * 1e-9;
        if (dt >= 1.0 / 500.0 && dt <= 0.5) {
            const double effectiveDt = anr3x ? (dt / 1.5) : dt;
            if (st->emaPresentPeriodSec <= 0.0) st->emaPresentPeriodSec = effectiveDt;
            else st->emaPresentPeriodSec = st->emaPresentPeriodSec * 0.85 + effectiveDt * 0.15;
            if (st->emaPresentPeriodSec > 0.0) {
                g_measuredFps.store(1.0 / st->emaPresentPeriodSec, std::memory_order_relaxed);
            }
        }
    }
    st->lastSampleNs = tNow;
    g_lastPresentNs.store(tNow, std::memory_order_relaxed);
}

void hooked_setDisplaySyncEnabled(id self, SEL _cmd, BOOL enabled) {
    CAMetalLayer *layer = self;
    Fsr4LayerPacer *st = layer_state(layer);
    st->gameRequestedSync = enabled;
    st->hasGameRequest = YES;
    const BOOL want = desired_sync_for_layer(st);
    st->appliedGen = g_configGen.load(std::memory_order_acquire);
    if (g_origSetDisplaySync) {
        ((void(*)(id, SEL, BOOL))g_origSetDisplaySync)(self, _cmd, want);
    }
}

void hooked_setDevice(id self, SEL _cmd, id<MTLDevice> device) {
    if (g_origSetDevice) ((void(*)(id, SEL, id))g_origSetDevice)(self, _cmd, device);
    if (device) {
        attach_sampler_hook(device);
        Fsr4LayerPacer *st = layer_state(self);
        st->deviceAttached = YES;
    }
}

id hooked_nextDrawable(id self, SEL _cmd) {
    CAMetalLayer *layer = self;
    Fsr4LayerPacer *st = layer_state(layer);
    if (!st->deviceAttached && layer.device) {
        attach_sampler_hook(layer.device);
        st->deviceAttached = YES;
    }
    apply_sync_if_needed(layer, st);
    pace_before_next_drawable(layer, st);
    return g_origNextDrawable ? ((id(*)(id, SEL))g_origNextDrawable)(self, _cmd) : nil;
}

void install_display_hooks() {
    if (g_hooksInstalled.exchange(true, std::memory_order_acq_rel)) return;
    Class layerCls = objc_getClass("CAMetalLayer");
    if (!layerCls) return;
    auto swizzle = [&](SEL sel, IMP repl, IMP *outOrig) {
        Method m = class_getInstanceMethod(layerCls, sel);
        if (!m) return;
        IMP cur = method_getImplementation(m);
        if (cur == repl) return;
        *outOrig = cur;
        class_addMethod(layerCls, sel, cur, method_getTypeEncoding(m));
        method_setImplementation(class_getInstanceMethod(layerCls, sel), repl);
    };
    swizzle(@selector(setDisplaySyncEnabled:), (IMP)hooked_setDisplaySyncEnabled, &g_origSetDisplaySync);
    swizzle(@selector(setDevice:), (IMP)hooked_setDevice, &g_origSetDevice);
    swizzle(@selector(nextDrawable), (IMP)hooked_nextDrawable, &g_origNextDrawable);
}

} // namespace

extern "C" void fsr4_display_attach_device(void *device) {
    if (!device) return;
    attach_sampler_hook((__bridge id<MTLDevice>)device);
}

extern "C" double fsr4_display_refresh_hz(void) {
    return g_refreshHz.load(std::memory_order_relaxed);
}

extern "C" void fsr4_display_refresh_settings(void) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(g_settingsMutex);
        fsr4_display::VSyncMode vsync = fsr4_display::VSyncMode::Game;
        int fpsLimit = fsr4_display::kFpsOff;
        int aniso = 0;

        if (const char *e = getenv("FSR4_VSYNC")) fsr4_display::parse_vsync(e, vsync);
        if (const char *e = getenv("FSR4_FPS_LIMIT")) fsr4_display::parse_fps_limit(e, fpsLimit);
        if (const char *e = getenv("FSR4_ANISO")) fsr4_display::parse_anisotropy(e, aniso);

        auto path = fsr4_display::settings_path(getenv("FSR4_ROOT"), getenv("FSR4_DISPLAY_SETTINGS"));
        if (!path.empty()) {
            const auto saved = fsr4_display::read_settings(path);
            if (saved.valid) {
                vsync = saved.vsync;
                fpsLimit = saved.fpsLimit;
                aniso = saved.anisotropy;
            }
        }

        const double hz = query_display_refresh_hz();
        if (vsync != fsr4_display::VSyncMode::Game || fpsLimit != fsr4_display::kFpsOff || aniso > 0) {
            install_display_hooks();
        }
        const bool changed = g_vsyncMode.load(std::memory_order_relaxed) != (int)vsync
            || g_fpsLimit.load(std::memory_order_relaxed) != fpsLimit
            || g_anisoForce.load(std::memory_order_relaxed) != aniso
            || std::fabs(g_refreshHz.load(std::memory_order_relaxed) - hz) > 0.5;

        g_vsyncMode.store((int)vsync, std::memory_order_relaxed);
        g_fpsLimit.store(fpsLimit, std::memory_order_relaxed);
        g_anisoForce.store(aniso, std::memory_order_relaxed);
        g_refreshHz.store(hz, std::memory_order_relaxed);
        if (changed) g_configGen.fetch_add(1, std::memory_order_release);

        static auto lastPublish = std::chrono::steady_clock::time_point{};
        const auto now = std::chrono::steady_clock::now();
        if (changed || !lastPublish.time_since_epoch().count()
            || now - lastPublish >= std::chrono::seconds(1)) {
            lastPublish = now;
            publish_display_status(false);
        }
    }
}

__attribute__((constructor)) static void initializeDisplayHook() {
    @autoreleasepool {
        const char *root = getenv("FSR4_ROOT");
        if (!root || !*root) return;
        install_display_hooks();
        fsr4_display_refresh_settings();
        auto queue = dispatch_queue_create("org.fsr4mac.display-control", DISPATCH_QUEUE_SERIAL);
        g_displayTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue);
        dispatch_source_set_timer(g_displayTimer, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC),
                                  500 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(g_displayTimer, ^{ fsr4_display_refresh_settings(); });
        dispatch_resume(g_displayTimer);
    }
}

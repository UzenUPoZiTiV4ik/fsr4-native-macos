// Loaded by D3DMetal (LC_LOAD_DYLIB): either the bottle's copy (CrossOver
// 24/25) or CrossOver's own framework (26+). Swizzles only the temporal
// scaler D3DMetal creates for DLSS. Spatial and denoise stay on MetalFX;
// optional frame generation is handled separately by anr_metalfx.mm.
// FSR4_ROOT must be set (only FSR 4 bottles set it), then FSR4_REPLACE=1 is
// the switch; until the encoder returns success the original encode still
// runs, so a bad build does not black the frame.
// Optional Netal SR uses the same router, not a second swizzle.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "fsr4_temporal.h"
#import "fsr4_activity.h"
#import <objc/runtime.h>
#import <objc/message.h>
#import <stdio.h>
#import <stdarg.h>
#import <string.h>
#import <unistd.h>
#import <fcntl.h>
#import <sys/mman.h>
#import <dispatch/dispatch.h>
#import <stdatomic.h>
#import <time.h>
#import "../src/live/fsr4_live.h"

// A newer hook may be loaded beside an older encoder. Never read a V2-sized
// frame through the V1 entry point or silently discard an active subrect.
extern int fsr4_encode_live_frame_v2(const Fsr4LiveFrameV2 *) __attribute__((weak_import));
extern int fsr4_encode_live_frame_with_fence_v2(const Fsr4LiveFrameV2 *, void *) __attribute__((weak_import));
extern void fsr4_invalidate_live_owner(void *, void *) __attribute__((weak_import));
extern void fsr4_release_live_owner(void *, void *) __attribute__((weak_import));
extern void fsr4_display_attach_device(void *) __attribute__((weak_import));

// Positive values match the live panel profiles. Negative values select MetalFX.
typedef NS_ENUM(int, UpscalerMode) {
    ModeSystem = -1, ModeV3 = -2, ModeV4 = -3, ModeBBR = -4,
    ModeUnmanaged = 0, ModeFull = 2, ModeFullRG = 4, ModeLite = 5, ModeLiteRG = 7
};
extern void fsr4_live_select_global_profile(int profile);
static UpscalerMode current_mode(void);

@interface Fsr4OwnerLifetime : NSObject {
@public int flags[4]; SEL offsets[8]; SEL depthReversedSel; BOOL hasFence,replaced; IMP original;
    UpscalerMode mode;
    BOOL fallback, warming;
    uint64_t dimensions;
    FSR4Window window;
    FSR4Sampler *sampler;
}
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, copy) MTLFXTemporalScalerDescriptor *descriptor;
// Set only for a Metal 4 scaler. An alternate must use the same compiler.
@property(nonatomic, strong) id compiler;
@property(nonatomic, strong) id<MTLFXTemporalScaler> alternate;
// The result of a background warm-up: a scaler, or NSNull after a failure.
@property(atomic, strong) id warmed;
@property(nonatomic, assign) void *owner;
@end

@implementation Fsr4OwnerLifetime
- (void)dealloc {
    if (fsr4_release_live_owner)
        fsr4_release_live_owner((__bridge void *)_device, _owner);
}
@end

static IMP g_orig_new = NULL;
static IMP g_orig_new4 = NULL;
static BOOL g_replace_enabled = YES;
// FSR4Mac owns the mode when set. Otherwise the bottle's own panel does.
static BOOL g_global_mode = NO;
static const void *kLifetimeAssoc = &kLifetimeAssoc;

typedef struct { Class cls; IMP imp; } EncodeSlot;
static EncodeSlot g_encode[4];

static IMP orig_encode(Class cls) {
    @synchronized([MTLFXTemporalScalerDescriptor class]) {
        for(Class current=cls;current;current=class_getSuperclass(current))
            for (int i = 0; i < 4; i++)
                if (g_encode[i].cls == current) return g_encode[i].imp;
    }
    return NULL;
}

static void hook_log(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fprintf(stderr, "[fsr4] %s\n", buf);
    const char *path = getenv("FSR4_HOOK_LOG");
    if (!path || !path[0]) return;
    FILE *f = fopen(path, "a");
    if (!f) return;
    fprintf(f, "[fsr4] %s\n", buf);
    fclose(f);
}

// Descriptor flags D3DMetal set before creating the scaler. Read on the
// descriptor itself (self of newTemporalScalerWithDevice:), then attached to
// the scaler object: jittered MVs, output-resolution MVs, auto exposure.
static int desc_flag(id desc, SEL sel) {
    if (![desc respondsToSelector:sel]) return -1;
    BOOL (*get)(id, SEL) = (BOOL (*)(id, SEL))objc_msgSend;
    return get(desc, sel) ? 1 : 0;
}

static void remember_flags(id scaler, id desc, id<MTLDevice> device) {
    if (!scaler) return;
    if (fsr4_display_attach_device && device) fsr4_display_attach_device((__bridge void *)device);
    Fsr4OwnerLifetime *lifetime = [Fsr4OwnerLifetime new];
    lifetime.device = device;
    lifetime.owner = (__bridge void *)scaler;
    objc_setAssociatedObject(scaler, kLifetimeAssoc, lifetime, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    int jit = desc_flag(desc, @selector(isJitteredMotionVectorsEnabled));
    int outres = desc_flag(desc, @selector(isOutputResolutionMotionVectorsEnabled));
    int ae = desc_flag(desc, @selector(isAutoExposureEnabled));
    int props = desc_flag(desc, @selector(isInputContentPropertiesEnabled));
    lifetime->flags[0]=jit;lifetime->flags[1]=outres;lifetime->flags[2]=ae;lifetime->flags[3]=props;
    const char *names[]={"colorContentOffsetX","colorContentOffsetY","depthContentOffsetX","depthContentOffsetY",
                         "motionContentOffsetX","motionContentOffsetY","outputOffsetX","outputOffsetY"};
    for(unsigned i=0;i<8;++i){SEL sel=sel_registerName(names[i]);lifetime->offsets[i]=[scaler respondsToSelector:sel]?sel:NULL;}
    if ([scaler respondsToSelector:@selector(isDepthReversed)]) lifetime->depthReversedSel = @selector(isDepthReversed);
    else if ([scaler respondsToSelector:@selector(depthReversed)]) lifetime->depthReversedSel = @selector(depthReversed);
    else lifetime->depthReversedSel = NULL;
    lifetime->hasFence=[scaler respondsToSelector:@selector(fence)];
    MTLFXTemporalScalerDescriptor *d = desc;
    hook_log("scaler %p created: desc in %lux%lu out %lux%lu color %lu depth %lu motion %lu out %lu "
             "jitteredMV=%d outputResMV=%d autoExposure=%d inputContentProps=%d minScale %.3f maxScale %.3f",
             scaler, (unsigned long)d.inputWidth, (unsigned long)d.inputHeight,
             (unsigned long)d.outputWidth, (unsigned long)d.outputHeight,
             (unsigned long)d.colorTextureFormat, (unsigned long)d.depthTextureFormat,
             (unsigned long)d.motionTextureFormat, (unsigned long)d.outputTextureFormat,
             jit, outres, ae, props, d.inputContentMinScale, d.inputContentMaxScale);
}

static NSUInteger optional_offset(id scaler,Fsr4OwnerLifetime *lifetime,unsigned index) {
    SEL sel=lifetime->offsets[index];if(!sel)return 0;
    NSUInteger (*get)(id, SEL) = (NSUInteger (*)(id, SEL))objc_msgSend;
    return get(scaler, sel);
}

static int capture_surface(Fsr4InputSurface *surface, id<MTLTexture> texture,
                           NSUInteger x, NSUInteger y) {
    if (texture.width > UINT32_MAX || texture.height > UINT32_MAX || x > UINT32_MAX || y > UINT32_MAX)
        return 0;
    surface->width = (uint32_t)texture.width;
    surface->height = (uint32_t)texture.height;
    surface->offsetX = (uint32_t)x; surface->offsetY = (uint32_t)y;
    return 1;
}

// Returns 1 if this encode was consumed by FSR4.
static int fsr4_replace_encode(id scaler,id commandBuffer,Fsr4OwnerLifetime *lifetime,BOOL switched) {
    if(!lifetime)return 0;
    id<MTLFXTemporalScaler> s = scaler;
    id<MTLTexture> color = s.colorTexture;
    id<MTLTexture> depth = s.depthTexture;
    id<MTLTexture> motion = s.motionTexture;
    id<MTLTexture> output = s.outputTexture;
    if (!color || !depth || !motion || !output) { fsr4_live_set_inactive("scaler has no textures"); return 0; }
    NSUInteger rw = s.inputContentWidth, rh = s.inputContentHeight;
    // An unset content extent uses the descriptor's input size, never an
    // oversized backing texture. A half-specified extent is rejected by the
    // shared contract instead of independently guessing each dimension.
    if (!rw && !rh) { rw = s.inputWidth; rh = s.inputHeight; }
    const NSUInteger uw = s.outputWidth, uh = s.outputHeight;
    if (rw > UINT32_MAX || rh > UINT32_MAX || uw > UINT32_MAX || uh > UINT32_MAX
        || s.inputWidth > UINT32_MAX || s.inputHeight > UINT32_MAX) {
        fsr4_live_set_inactive("scaler size does not fit the input ABI"); return 0;
    }
    Fsr4LiveFrameV2 v2;
    memset(&v2, 0, sizeof v2);
    v2.structSize = sizeof v2;
    v2.abiVersion = FSR4_LIVE_FRAME_ABI_V2;
    Fsr4LiveFrame *f = &v2.frame;
    f->device = (__bridge void *)color.device;
    f->commandBuffer = (__bridge void *)commandBuffer;
    f->owner = (__bridge void *)scaler;
    f->color = (__bridge void *)color;
    f->depth = (__bridge void *)depth;
    f->motion = (__bridge void *)motion;
    f->output = (__bridge void *)output;
    f->exposure = (__bridge void *)s.exposureTexture;
    f->rw = (uint32_t)rw; f->rh = (uint32_t)rh;
    f->uw = (uint32_t)uw; f->uh = (uint32_t)uh;
    // Logical extents, including dynamic resolution, before alignment or padding.
    lifetime->dimensions = (rw | rh | uw | uh) <= UINT16_MAX
        ? rw | (rh << 16) | (uw << 32) | (uh << 48) : 0;
    // D3DMetal already performed the NGX -> MetalFX conversion. The public
    // MetalFX properties use the same pixel sampling / previous-current
    // conventions as FSR; no additional sign flip or exposure multiplication.
    f->jitterX = s.jitterOffsetX; f->jitterY = s.jitterOffsetY;
    f->mvScaleX = s.motionVectorScaleX; f->mvScaleY = s.motionVectorScaleY;
    f->preExposure = s.preExposure;
    f->reset = switched || s.reset;
    // macOS 27's private temporal scaler exposes `depthReversed` and its
    // setter but not the protocol's `isDepthReversed` getter, so the property
    // read traps with an unrecognized selector. Probe both spellings instead
    // of trusting the declared protocol conformance.
    const BOOL reversed = lifetime->depthReversedSel
        ? ((BOOL (*)(id, SEL))objc_msgSend)(s, lifetime->depthReversedSel)
        : NO;
    f->depthReversed = reversed ? 1 : 0;
    f->jitteredMV=lifetime->flags[0];f->outputResMV=lifetime->flags[1];
    f->autoExposure=lifetime->flags[2];v2.inputContentProperties=lifetime->flags[3];
    v2.geometry.maxInputWidth = (uint32_t)s.inputWidth;
    v2.geometry.maxInputHeight = (uint32_t)s.inputHeight;
    if (!capture_surface(&v2.geometry.color,color,optional_offset(scaler,lifetime,0),optional_offset(scaler,lifetime,1))
        || !capture_surface(&v2.geometry.depth,depth,optional_offset(scaler,lifetime,2),optional_offset(scaler,lifetime,3))
        || !capture_surface(&v2.geometry.motion,motion,optional_offset(scaler,lifetime,4),optional_offset(scaler,lifetime,5))
        || !capture_surface(&v2.geometry.output,output,optional_offset(scaler,lifetime,6),optional_offset(scaler,lifetime,7))) {
        fsr4_live_set_inactive("texture size or offset does not fit the input ABI"); return 0;
    }
    f->mvOffX = v2.geometry.motion.offsetX; f->mvOffY = v2.geometry.motion.offsetY;
    if (fsr4_encode_live_frame_with_fence_v2) {
        id fence = lifetime->hasFence?s.fence:nil;
        return fsr4_encode_live_frame_with_fence_v2(&v2, (__bridge void *)fence);
    }
    if (fsr4_encode_live_frame_v2) return fsr4_encode_live_frame_v2(&v2);

    // Compatibility with a V1 encoder is limited to its actual contract.
    // More involved input must reach the original MetalFX implementation.
    Fsr4InputDesc input = fsr4_live_input_desc(f, &v2.geometry, v2.inputContentProperties);
    Fsr4InputPrepared prepared;
    Fsr4InputStatus status = fsr4_input_prepare(&input, NULL, 0, &prepared);
    if (!fsr4_input_status_ok(status)) {
        fsr4_live_set_inactive(fsr4_input_status_reason(status)); return 0;
    }
    if (prepared.copyMask || (!prepared.lowResMV && (prepared.uw != prepared.alignedUW || prepared.uh != prepared.alignedUH))) {
        fsr4_live_set_inactive("this input region needs live ABI v2"); return 0;
    }
    return fsr4_encode_live_frame(f);
}

// Keep the original timestamp first for older launchers. The hook writes only
// aggregate values to mapped memory. The kernel releases the lock on exit.
static int activity_fd = -1;
typedef struct {
    uint64_t timestamp, dimensions, fps, fallback, gpuNs;
    uint32_t steamID, steamRoute; // Static metadata, populated once at load.
    uint64_t fgTimestamp, fgGpuNs, fgSource;
} HookActivityRecord;

static void identify_steam_game(HookActivityRecord *record) {
    const char *root = getenv("FSR4_ROOT");
    BOOL plugin = root && [@(root) hasSuffix:@"/.local/share/fsr4-mac/notproton"];
    if (!plugin && !getenv("FSR4_STEAM_NATIVE")) return;
    record->steamRoute = plugin ? 2 : 1;
    const char *keys[] = {"STEAM_COMPAT_APP_ID", "SteamAppId", "SteamGameId"};
    for (unsigned i = plugin ? 0 : 1; i < 3; ++i) {
        const char *value = getenv(keys[i]);
        if (!value || !*value || strspn(value, "0123456789") != strlen(value)) continue;
        unsigned long long appID = strtoull(value, NULL, 10);
        // A non-Steam shortcut has a 64-bit game ID with its AppID in the upper half.
        if ((uint32_t)appID == 0x02000000u && appID > UINT32_MAX) appID >>= 32;
        if (!appID || appID > UINT32_MAX) continue;
        record->steamID = (uint32_t)appID;
        return;
    }
}
static HookActivityRecord *activity;

static FSR4TimedCommands *begin_sample(FSR4Sampler *sample, id<MTLCommandBuffer> command) {
    uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    if (!sample->samples || atomic_load(&sample->busy) || sample->cost || now - sample->time < 50000000) return nil;
    atomic_store(&sample->busy, true);
    sample->time = now;
    [command.device sampleTimestamps:&sample->cpuStart gpuTimestamp:&sample->gpuStart];
    FSR4TimedCommands *timed = [FSR4TimedCommands new];
    timed.target = command;
    timed.samples = sample->samples;
    return timed;
}

static uint64_t update_window(FSR4Window *window, FSR4Sampler *sampler) {
    uint64_t cost = 0, timestamp = 0;
    if (sampler && !atomic_load(&sampler->busy)) {
        cost = sampler->cost;
        timestamp = sampler->time;
        sampler->cost = 0;
    }
    uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    fsr4_window_add(window, now, timestamp, cost);
    // Sample every frame locally, publish at most 10 times per second per stream.
    if (now - window->published < 100000000) return 0;
    window->published = now;
    return now;
}

static void report_activity(Fsr4OwnerLifetime *owner) {
    uint64_t now = update_window(&owner->window, owner->sampler);
    if (!now) return;
    uint64_t frame = owner->window.frameNs;
    __atomic_store_n(&activity->gpuNs, owner->window.gpuNs, __ATOMIC_RELAXED);
    __atomic_store_n(&activity->dimensions, owner->dimensions, __ATOMIC_RELAXED);
    __atomic_store_n(&activity->fps, frame ? (1000000000ULL + frame/2) / frame : 0, __ATOMIC_RELAXED);
    __atomic_store_n(&activity->fallback, owner->fallback, __ATOMIC_RELAXED);
    __atomic_store_n(&activity->timestamp, now, __ATOMIC_RELEASE);
}

#ifdef FSR4_NATIVE_OVERRIDE
// Separate per-interpolator window. Never attribute a late completion to a new provider.
@interface FSR4FGMonitor : NSObject {
@public
    FSR4Window window;
    FSR4Sampler *sampler;
    unsigned source;
}
@end
@implementation FSR4FGMonitor
@end

id fsr4_fg_monitor(void) { return activity ? [FSR4FGMonitor new] : nil; }

id fsr4_fg_begin(FSR4FGMonitor *monitor, id command) {
    if (!monitor || ![command respondsToSelector:@selector(addCompletedHandler:)]) return command;
    if (!monitor->sampler) monitor->sampler = fsr4_sampler([command device]);
    return begin_sample(monitor->sampler, command) ?: command;
}

void fsr4_fg_end(FSR4FGMonitor *monitor, id command, id sampled, unsigned source) {
    if (!monitor || !activity) return;
    if (sampled != command) fsr4_finish_sample(monitor->sampler, sampled);
    if (monitor->source != source) {
        monitor->window = (FSR4Window){0};
        if (monitor->source) monitor->sampler = nil;
        monitor->source = source;
    }
    uint64_t now = update_window(&monitor->window, monitor->sampler);
    if (!now) return;
    __atomic_store_n(&activity->fgGpuNs, monitor->window.gpuNs, __ATOMIC_RELAXED);
    __atomic_store_n(&activity->fgSource, source, __ATOMIC_RELAXED);
    __atomic_store_n(&activity->fgTimestamp, now, __ATOMIC_RELEASE);
}
#endif

static char activity_path[PATH_MAX];

static void start_activity(void) {
    NSString *directory = [NSHomeDirectory() stringByAppendingPathComponent:
        @"Library/Caches/fsr4-native-macos/activity-v1"];
    if (![NSFileManager.defaultManager createDirectoryAtPath:directory
        withIntermediateDirectories:YES attributes:nil error:NULL]) return;
    NSString *file = [directory stringByAppendingFormat:@"/%d-%@.live", getpid(), NSUUID.UUID.UUIDString];
    if (![file getFileSystemRepresentation:activity_path maxLength:sizeof(activity_path)]) return;
    int fd = open(activity_path, O_RDWR|O_CREAT|O_EXCL|O_EXLOCK|O_NONBLOCK|O_CLOEXEC, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, sizeof(HookActivityRecord)) == 0) {
        void *page = mmap(NULL, sizeof(HookActivityRecord), PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
        if (page != MAP_FAILED) {
            identify_steam_game(page);
            activity = page;
            activity_fd = fd;
            return;
        }
    }
    unlink(activity_path);
    close(fd);
}

__attribute__((destructor)) static void stop_activity(void) {
    if (activity_fd < 0) return;
    unlink(activity_path);
    munmap(activity, sizeof(HookActivityRecord));
    close(activity_fd);
}

static NSString *variant_name(UpscalerMode mode) {
    if (mode == ModeV3) return @"V3";
    return mode == ModeV4 ? @"V4" : @"BBR";
}

static void variant_unavailable(Fsr4OwnerLifetime *owner) {
    owner->fallback = YES;
    hook_log("MetalFX %s unavailable for this scaler, using system MetalFX", variant_name(owner->mode).UTF8String);
}

#if defined(__x86_64__)
static id<MTLTexture> warm_up_texture(id<MTLDevice> device, MTLPixelFormat format, NSUInteger width,
                                      NSUInteger height, MTLTextureUsage usage) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:width height:height mipmapped:NO];
    t.storageMode = MTLStorageModePrivate;
    t.usage = usage;
    return [device newTextureWithDescriptor:t];
}

// Under Rosetta the first frame of every classic BBR scaler blocks the GPU
// queue for four seconds. Spend that frame on a separate queue with scratch
// textures. The game keeps rendering with system MetalFX until it is done.
static void warm_up_bbr(Fsr4OwnerLifetime *owner) {
    owner->fallback = YES;
    if (owner->warming) return;
    owner->warming = YES;
    hook_log("MetalFX BBR: warming up in the background");
    id<MTLDevice> device = owner.device;
    MTLFXTemporalScalerDescriptor *descriptor = owner.descriptor;
    const BOOL outputSizeMotion = owner->flags[1] == 1;
    __weak Fsr4OwnerLifetime *weakOwner = owner;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
        id<MTLFXTemporalScaler> scaler = fsr4_temporal(@"BBR", device, descriptor, nil);
        BOOL ready = NO;
        @try {
            const NSUInteger w = descriptor.inputWidth, h = descriptor.inputHeight;
            const NSUInteger outputWidth = descriptor.outputWidth, outputHeight = descriptor.outputHeight;
            scaler.inputContentWidth = w;
            scaler.inputContentHeight = h;
            scaler.colorTexture = warm_up_texture(device, descriptor.colorTextureFormat, w, h, scaler.colorTextureUsage);
            scaler.depthTexture = warm_up_texture(device, descriptor.depthTextureFormat, w, h, scaler.depthTextureUsage);
            scaler.motionTexture = warm_up_texture(device, descriptor.motionTextureFormat, outputSizeMotion ? outputWidth : w,
                                                   outputSizeMotion ? outputHeight : h, scaler.motionTextureUsage);
            scaler.outputTexture = warm_up_texture(device, descriptor.outputTextureFormat,
                                                   outputWidth, outputHeight, scaler.outputTextureUsage);
            scaler.reset = YES;
            id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
            [scaler encodeToCommandBuffer:command];
            [command commit];
            [command waitUntilCompleted];
            ready = scaler && command.status == MTLCommandBufferStatusCompleted;
        } @catch (NSException *error) {
            hook_log("MetalFX BBR warm-up failed: %s", error.reason.UTF8String);
        }
        weakOwner.warmed = ready ? (id)scaler : NSNull.null;
    } });
}
#endif

// Keep the object the game created and encode with a private variant instead.
static void switch_mode(id scaler, Fsr4OwnerLifetime *owner, UpscalerMode mode) {
    owner->mode = mode;
    memset(&owner->window, 0, sizeof(owner->window));
    owner->sampler = nil;
    owner->fallback = NO;
    owner.alternate = nil;
    if (mode >= ModeSystem) return;
    NSString *variant = variant_name(mode);
    if (object_getClass(scaler) == fsr4_temporal_class(variant, owner.compiler != nil)) return;
#if defined(__x86_64__)
    if (mode == ModeBBR && !owner.compiler) { warm_up_bbr(owner); return; }
#endif
    owner.alternate = fsr4_temporal(variant, owner.device, owner.descriptor, owner.compiler);
    if (!owner.alternate) variant_unavailable(owner);
}

// Returns YES when the warmed-up scaler takes over on this frame.
static BOOL adopt_warmed_scaler(Fsr4OwnerLifetime *owner) {
    id warmed = owner.warmed;
    if (!warmed) return NO;
    owner.warmed = nil;
    owner->warming = NO;
    if (owner->mode != ModeBBR) return NO;
    if (warmed == NSNull.null) { variant_unavailable(owner); return NO; }
    owner.alternate = warmed;
    owner->fallback = NO;
    return YES;
}

static BOOL prepare_alternate(id<MTLFXTemporalScaler> s, Fsr4OwnerLifetime *owner, BOOL switched) {
    id<MTLFXTemporalScaler> t = owner.alternate;
    @try {
        t.inputContentWidth = s.inputContentWidth;
        t.inputContentHeight = s.inputContentHeight;
        t.colorTexture = s.colorTexture;
        t.depthTexture = s.depthTexture;
        t.motionTexture = s.motionTexture;
        t.outputTexture = s.outputTexture;
        t.exposureTexture = s.exposureTexture;
        if (owner.descriptor.reactiveMaskTextureEnabled) t.reactiveMaskTexture = s.reactiveMaskTexture;
        t.preExposure = s.preExposure;
        t.jitterOffsetX = s.jitterOffsetX;
        t.jitterOffsetY = s.jitterOffsetY;
        t.motionVectorScaleX = s.motionVectorScaleX;
        t.motionVectorScaleY = s.motionVectorScaleY;
        if (owner->depthReversedSel)
            t.depthReversed = ((BOOL (*)(id, SEL))objc_msgSend)(s, owner->depthReversedSel);
        if (owner->hasFence) t.fence = s.fence;
        if (@available(macOS 27.0, *)) {
            if (owner->offsets[0]) t.colorContentOffsetX = s.colorContentOffsetX;
            if (owner->offsets[1]) t.colorContentOffsetY = s.colorContentOffsetY;
            if (owner->offsets[2]) t.depthContentOffsetX = s.depthContentOffsetX;
            if (owner->offsets[3]) t.depthContentOffsetY = s.depthContentOffsetY;
            if (owner->offsets[4]) t.motionContentOffsetX = s.motionContentOffsetX;
            if (owner->offsets[5]) t.motionContentOffsetY = s.motionContentOffsetY;
            if (owner->offsets[6]) t.outputOffsetX = s.outputOffsetX;
            if (owner->offsets[7]) t.outputOffsetY = s.outputOffsetY;
            if (owner.descriptor.reactiveMaskTextureEnabled) {
                t.reactiveMaskContentOffsetX = s.reactiveMaskContentOffsetX;
                t.reactiveMaskContentOffsetY = s.reactiveMaskContentOffsetY;
            }
        }
        t.reset = switched || s.reset;
        return YES;
    } @catch (NSException *error) {
        hook_log("MetalFX variant rejected input: %s", error.reason.UTF8String);
        return NO;
    }
}

static void hooked_encode(id self, SEL _cmd, id commandBuffer) {
    Fsr4OwnerLifetime *lifetime=objc_getAssociatedObject(self,kLifetimeAssoc);
    IMP orig=lifetime&&lifetime->original?lifetime->original:orig_encode(object_getClass(self));
    if (!orig) {
        hook_log("encode: no original IMP on %s", class_getName(object_getClass(self)));
        return;
    }
    // Other instances of a swizzled class, including alternate scalers, pass through.
    if (!lifetime) {
        ((void (*)(id, SEL, id))orig)(self, _cmd, commandBuffer);
        return;
    }
    UpscalerMode mode = current_mode();
    BOOL changed = lifetime->mode != mode;
    BOOL reset = changed && lifetime->mode != ModeUnmanaged;
    if (changed) switch_mode(self, lifetime, mode);
    if (adopt_warmed_scaler(lifetime)) changed = YES;
    FSR4TimedCommands *timed = nil;
    if (activity && lifetime.descriptor && [commandBuffer respondsToSelector:@selector(addCompletedHandler:)]) {
        if (!lifetime->sampler) lifetime->sampler = fsr4_sampler(lifetime.device);
        timed = begin_sample(lifetime->sampler, commandBuffer);
        if (timed) commandBuffer = timed;
    }
    if (mode >= 0 && g_replace_enabled && fsr4_replace_encode(self,commandBuffer,lifetime,reset)) {
        lifetime->fallback = NO;
        if (timed) fsr4_finish_sample(lifetime->sampler, timed);
        if (activity) report_activity(lifetime);
        lifetime->replaced=YES;
        return;
    }
    if (lifetime->replaced) {
        if (fsr4_invalidate_live_owner)
            fsr4_invalidate_live_owner((__bridge void*)lifetime.device,(__bridge void*)self);
        lifetime->replaced=NO;
        reset = YES;
    }
    id<MTLFXTemporalScaler> s = self;
    if (mode > 0) lifetime->fallback = YES;
    if (lifetime.alternate && !prepare_alternate(s, lifetime, changed)) {
        lifetime.alternate = nil;
        lifetime->fallback = YES;
        reset = YES;
    }
    if (lifetime.alternate) {
        [lifetime.alternate encodeToCommandBuffer:commandBuffer];
    } else {
        BOOL force = reset && !s.reset;
        if (force) s.reset = YES;
        ((void (*)(id, SEL, id))orig)(self, _cmd, commandBuffer);
        if (force) s.reset = NO;
    }
    if (timed) fsr4_finish_sample(lifetime->sampler, timed);
    NSUInteger rw = s.inputContentWidth ?: s.inputWidth, rh = s.inputContentHeight ?: s.inputHeight;
    if (activity) {
        lifetime->dimensions = rw | (rh << 16) | (s.outputWidth << 32) | (s.outputHeight << 48);
        report_activity(lifetime);
    }
    if (mode < 0) {
        const char *reason = !lifetime->fallback ? "" : lifetime->warming ? "warming up" : "unavailable";
        fsr4_live_report_metalfx(object_getClassName(lifetime.alternate ?: self), reason,
                                 (uint32_t)rw, (uint32_t)rh, (uint32_t)s.outputWidth, (uint32_t)s.outputHeight);
    }
}

static void install_encode(Class cls) {
    @synchronized([MTLFXTemporalScalerDescriptor class]) {
    if (!cls || orig_encode(cls)) return;
    SEL sel = @selector(encodeToCommandBuffer:);
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) {
        hook_log("no encodeToCommandBuffer: on %s", class_getName(cls));
        return;
    }
    int slot = -1;
    for (int i = 0; i < 4; i++)
        if (!g_encode[i].cls) { slot = i; break; }
    if (slot < 0) {
        hook_log("encode swizzle table full");
        return;
    }
    g_encode[slot].cls = cls;
    g_encode[slot].imp = method_getImplementation(m);
    class_addMethod(cls,sel,g_encode[slot].imp,method_getTypeEncoding(m));
    method_setImplementation(class_getInstanceMethod(cls,sel), (IMP)hooked_encode);
    hook_log("swizzled %s encodeToCommandBuffer:", class_getName(cls));
    }
}

static id hooked_new(id self, SEL _cmd, id device) {
    id scaler = ((id (*)(id, SEL, id))g_orig_new)(self, _cmd, device);
    if (scaler) {
        remember_flags(scaler, self, device);
        if (getenv("FSR4_BOTTLE_ASSETS")) fsr4_panel_request();
        install_encode(object_getClass(scaler));
        Fsr4OwnerLifetime *lifetime=objc_getAssociatedObject(scaler,kLifetimeAssoc);
        lifetime->original=orig_encode(object_getClass(scaler));
        lifetime.descriptor = self;
    }
    return scaler;
}

static id hooked_new4(id self, SEL _cmd, id device, id compiler) {
    id scaler = ((id (*)(id, SEL, id, id))g_orig_new4)(self, _cmd, device, compiler);
    if (scaler) {
        remember_flags(scaler, self, device);
        if (getenv("FSR4_BOTTLE_ASSETS")) fsr4_panel_request();
        install_encode(object_getClass(scaler));
        Fsr4OwnerLifetime *lifetime=objc_getAssociatedObject(scaler,kLifetimeAssoc);
        lifetime->original=orig_encode(object_getClass(scaler));
        lifetime.descriptor = self;
        lifetime.compiler = compiler;
    }
    return scaler;
}

static void swizzle_new(Class cls, SEL sel, IMP repl, IMP *slot) {
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    *slot = method_getImplementation(m);
    method_setImplementation(m, repl);
    hook_log("swizzled %s %s", class_getName(cls), sel_getName(sel));
}

#ifdef FSR4_NATIVE_OVERRIDE
#import <dlfcn.h>

// Only the packaged provider opts in to discovery. The CrossOver framework
// hook must remain inert in bottles that have no explicit FSR4_ROOT.
void fsr4_configure_provider(void) {
    Dl_info info;
    if (!dladdr((const void *)&fsr4_configure_provider, &info) || !info.dli_fname) return;
    @autoreleasepool {
        NSString *library = @(info.dli_fname).stringByResolvingSymlinksInPath;
        NSString *frameworks = library.stringByDeletingLastPathComponent;
        if (![library.lastPathComponent isEqualToString:@"libMFXSwitch.dylib"] ||
            ![frameworks.lastPathComponent isEqualToString:@"Frameworks"]) return;
        NSString *resources = [frameworks.stringByDeletingLastPathComponent stringByAppendingPathComponent:@"Resources"];
        NSString *root = [resources stringByAppendingPathComponent:@"NativeRuntime"];
        NSFileManager *fm = NSFileManager.defaultManager;
        if (![fm isReadableFileAtPath:[resources stringByAppendingPathComponent:@"MFXSwitch/manifest.json"]] ||
            ![fm isReadableFileAtPath:[root stringByAppendingPathComponent:@"build/runtime-msl-v1"]]) return;
        setenv("FSR4_ROOT", root.fileSystemRepresentation, 1);
        setenv("FSR4_GLOBAL_MODE", "1", 1);
        setenv("FSR4_SETTINGS", "none", 1);
        setenv("FSR4_COMPILE", "0", 1);
        setenv("FSR4_PANEL", "0", 1);
        setenv("FSR4_RCAS", "0", 1);
    }
}
#endif

// Observe the parent directory because atomic saves replace the file inode.
// The render thread only consumes an in-memory selection at frame boundaries.
static dispatch_source_t modeWatcher;
static _Atomic(int) requestedMode, appliedMode, processMode;

// Keep following the manager in the background even while this host pins a model.
int fsr4_set_process_mode(int mode) {
    if (!g_replace_enabled || !getenv("FSR4_GLOBAL_MODE")) return 0;
    atomic_store(&processMode, mode);
    return 1;
}

static UpscalerMode desired_mode(void) {
    int local = atomic_load(&processMode);
    return local ? local : atomic_load(&requestedMode);
}

int fsr4_ignores_reactive_mask(void) {
    // Read the same selection as the next encode without changing scaler state.
    switch (desired_mode()) {
        case ModeFull: case ModeFullRG: case ModeLite: case ModeLiteRG: return 1;
        default: return 0;
    }
}

static UpscalerMode parse_mode(NSString *name) {
    if ([name isEqualToString:@"system"]) return ModeSystem;
    if ([name isEqualToString:@"V3"]) return ModeV3;
    if ([name isEqualToString:@"V4"]) return ModeV4;
    if ([name isEqualToString:@"BBR"]) return ModeBBR;
    if ([name isEqualToString:@"lite"]) return ModeLite;
    if ([name isEqualToString:@"liteRG"]) return ModeLiteRG;
    if ([name isEqualToString:@"fullRG"]) return ModeFullRG;
    return ModeFull;
}

// The panel of a bottle installed from source saves its mode in panel.conf.
static UpscalerMode bottle_mode(void) {
    int profile = 0;
    fsr4_live_get_profile(&profile);
    if (profile == FSR4_PROFILE_METALFX_V4) return ModeV4;
    return profile == FSR4_PROFILE_METALFX_BBR ? ModeBBR : ModeUnmanaged;
}

static UpscalerMode current_mode(void) {
    if (!g_global_mode) return bottle_mode();
    UpscalerMode mode = desired_mode();
    if (mode != atomic_load(&appliedMode)) {
        @synchronized([MTLFXTemporalScalerDescriptor class]) {
            mode = desired_mode();
            if (mode != atomic_load(&appliedMode)) {
                if (mode > 0) fsr4_live_select_global_profile(mode);
                atomic_store(&appliedMode, mode);
            }
        }
    }
    return mode;
}

static void start_global_mode(void) {
    NSString *directory = [NSHomeDirectory() stringByAppendingPathComponent:
        @"Library/Application Support/fsr4-native-macos"];
    if (getenv("FSR4_BOTTLE_ASSETS")) directory = @(getenv("FSR4_ROOT"));
    NSString *path = [directory stringByAppendingPathComponent:@"override-mode"];
    [NSFileManager.defaultManager createDirectoryAtPath:directory withIntermediateDirectories:YES
                                            attributes:nil error:NULL];
    int fd = open(directory.fileSystemRepresentation, O_EVTONLY | O_CLOEXEC);
    if (fd >= 0) {
        modeWatcher = dispatch_source_create(DISPATCH_SOURCE_TYPE_VNODE, fd,
            DISPATCH_VNODE_WRITE | DISPATCH_VNODE_RENAME, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0));
        if (modeWatcher) {
            dispatch_source_set_cancel_handler(modeWatcher, ^{ close(fd); });
            dispatch_source_set_event_handler(modeWatcher, ^{
                @autoreleasepool {
                    NSString *value = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:NULL];
                    if (value.length) atomic_store(&requestedMode, parse_mode(value));
                }
            });
        } else close(fd);
    }
    NSString *name = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:NULL];
    UpscalerMode mode = parse_mode(name.length ? name : @(getenv("FSR4_GLOBAL_MODE")));
    atomic_store(&requestedMode, mode);
    atomic_store(&appliedMode, mode);
    if (modeWatcher) dispatch_resume(modeWatcher);
    else hook_log("Cannot watch the upscaler preference, using launch mode");
    if (mode < 0) return;
    BOOL lite = mode == ModeLite || mode == ModeLiteRG;
    BOOL rg = mode == ModeFullRG || mode == ModeLiteRG;
    setenv("FSR4_VERSION", lite ? "4.1.2" : "4.1.1", 1);
    setenv("FSR4_PROFILE", lite ? (rg ? "int8-lite-lossy" : "int8-lite") :
                                (rg ? "lossy2" : "exact-fast"), 1);
    if (rg) setenv("FSR4_LOSSY_GRID", "1", 1);
}

__attribute__((constructor))
static void fsr4_hook_init(void) {
    // CrossOver 26 needs the hook inside its own D3DMetal, so the library is
    // loaded in every bottle. Only a bottle with our keys may swizzle; the
    // rest must keep stock MetalFX behavior.
    const char *root = getenv("FSR4_ROOT");
#ifdef FSR4_NATIVE_OVERRIDE
    if (!root || !root[0]) {
        fsr4_configure_provider();
        root = getenv("FSR4_ROOT");
    }
#endif
    if (!root || !root[0]) return;
    @autoreleasepool {
    if (getenv("FSR4_GLOBAL_MODE")) start_activity();
    hook_log("loaded pid=%d", getpid());
    const char *replace=getenv("FSR4_REPLACE");g_replace_enabled=!(replace&&replace[0]=='0');
    if(!g_replace_enabled){hook_log("SR native passthrough: FSR4_REPLACE=0, original methods retained");return;}
    Class desc = objc_getClass("MTLFXTemporalScalerDescriptor");
    if (!desc) {
        hook_log("MTLFXTemporalScalerDescriptor missing");
        return;
    }
    g_global_mode = getenv("FSR4_GLOBAL_MODE") != NULL;
    if (g_global_mode) start_global_mode();
    swizzle_new(desc, @selector(newTemporalScalerWithDevice:), (IMP)hooked_new, &g_orig_new);
    swizzle_new(desc, @selector(newTemporalScalerWithDevice:compiler:), (IMP)hooked_new4, &g_orig_new4);
    }
}

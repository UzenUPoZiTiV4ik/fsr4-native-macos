// SPDX-License-Identifier: MIT
// Replacement for the exact MetalFX FG encode created by D3DMetal.
// Supports ANR FG-V.B20 (dynamic resolution 640x360..7680x4320, native srgb8/pq10/scrgb16,
// 2x and 3x dual-phase interpolation) as well as legacy FG-V.B14 (fixed 1080p/1440p/2160p 2x).
#include "anr_live.h"
#include "anr_pacing.h"
#include "anr_runtime.h"
#include "fsr4_fg_settings.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

// The launcher ships our helper source so importing a prepared runtime
// does not require the offline Metal compiler. Bottles use their metallib.
id<MTLLibrary> fsr4_anr_helpers(id<MTLDevice> device, NSString *path, NSError **error) {
    if ([NSFileManager.defaultManager fileExistsAtPath:path])
        return [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:error];
    NSString *sourcePath = [path.stringByDeletingLastPathComponent stringByAppendingPathComponent:@"anr_helpers.metal"];
    NSString *source = [NSString stringWithContentsOfFile:sourcePath encoding:NSUTF8StringEncoding error:error];
    return source ? [device newLibraryWithSource:source options:nil error:error] : nil;
}

namespace {

constexpr uint32_t kNativeEncodingBit = 8u;
constexpr uint32_t kRenderDmBit = 16u;
constexpr unsigned kFrameSlots = 8u;
constexpr auto kPresentTimeout = std::chrono::milliseconds(250);

using Convert = Fsr4AnrConvert;
static_assert(sizeof(Convert) == 100, "ANR helper constants ABI");

enum class Helper : unsigned {
    Import, ImportDM, Match, ConvertHudless, Fit, History, HistoryConvert,
    Luma, Decide, Export, Extra, CutCopy, CutCopyExtra, Retire, Count
};
constexpr size_t kHelpers = static_cast<size_t>(Helper::Count);
constexpr size_t kStatsOffset = 16;
constexpr size_t kVoteOffset = 48;
constexpr size_t kCutOffset = 64;
constexpr size_t kDrawOriginOffset = 384; // in FrameSlot::constants, after both Convert copies
constexpr size_t kLumaBytes = 2 * 320 * 180 * sizeof(uint16_t);

struct FrameSlot {
    id<MTLBuffer> constants = nil, completion = nil;
    id<MTL4ArgumentTable> args[kHelpers] = {};
    id<MTLResidencySet> residency = nil;
    std::array<uintptr_t, 18> residencyKey = {};
    id<MTLTexture> extraOutput = nil;
    id<MTL4ArgumentTable> drawArgs = nil;
    NSArray *resources = nil;
    id<MTLFence> fence = nil;
    bool busy = false;
    bool extraInUse = false;
    uint64_t extraTicket = 0;
    uint64_t uiSequence = 0;
    bool cutPending = false;

    bool finished() const {
        if (!busy) return !extraInUse;
        return __atomic_load_n((uint32_t *)completion.contents, __ATOMIC_ACQUIRE) != 0 && !extraInUse;
    }
};

struct PendingExtra {
    uint64_t ticket;
    id<MTLTexture> texture;
    uint64_t outputId;
    double arrival;
    anr::PresentPacer::Targets displayTimes;
    std::chrono::steady_clock::time_point created;
    // After handoff only the presenter can release the ticket.
    bool waitingReal = false;
    __weak id candidateLayer = nil;
    __weak id previousCandidate = nil;
};

struct View {
    id<MTLDevice> device = nil;
    std::unique_ptr<anr::Runtime> runtime;
    id<MTLTexture> color = nil, depth = nil, motion = nil, generated = nil;
    // Stands in for a game output without shader-write usage.
    id<MTLTexture> writableOutput = nil;
    id<MTLComputePipelineState> pipelines[kHelpers] = {};
    id<MTLRenderPipelineState> drawOutput = nil;
    id<MTLBuffer> fits = nil, uiHistory = nil, slopes = nil, luma = nil, cutCells = nil;
    FrameSlot slots[kFrameSlots];
    unsigned activeSlot = 0, nextSlot = 0;
    uint32_t width = 0, height = 0, rw = 0, rh = 0;
    int encoding = 0;
    float whiteNits = 80.f;
    float prevNear = 0.f, prevFar = 0.f;
    bool prevReversed = false;
    bool sceneCut = true, uiHistoryValid = false;
    uint32_t lumaParity = 0;
    bool nativeRenderDm = false;
    bool tiledCutCopy = false;
    MTLPixelFormat outputFormat = MTLPixelFormatInvalid;
    bool history = false, swapPending = false, failed = false;
    std::chrono::steady_clock::time_point lastFrame, nextUIStats;
    anr::PresentPacer pacer;
    std::deque<PendingExtra> pendingExtras;
    __weak id presentLayer = nil;
    bool presentMetal4 = false;
    std::chrono::steady_clock::time_point lastPresent;
    uint64_t uiSequence = 0, uiStatsRead = 0;
    std::string directory;

    bool finished() const {
        for (const auto &slot : slots) if (!slot.finished()) return false;
        return true;
    }

    bool acquire(bool preferExtraOutput) {
        // Grow the 3x texture pool only when all existing outputs are in use.
        // A free slot requires both GPU completion and presentation retirement.
        unsigned available = kFrameSlots;
        for (unsigned i = 0; i < kFrameSlots; ++i) {
            const unsigned index = (nextSlot + i) % kFrameSlots;
            const auto &slot = slots[index];
            if (!slot.finished()) continue;
            if (!preferExtraOutput || slot.extraOutput) {
                available = index;
                break;
            }
            if (available == kFrameSlots) available = index;
        }
        if (available == kFrameSlots) return false;
        activeSlot = available;
        nextSlot = (available + 1) % kFrameSlots;
        return true;
    }

    bool gpu_failed() const {
        for (const auto &slot : slots) {
            if (slot.busy && __atomic_load_n((uint32_t *)slot.completion.contents, __ATOMIC_ACQUIRE) == 2) {
                return true;
            }
        }
        return false;
    }
};

using Key = std::pair<uintptr_t, uintptr_t>;
struct Failure {
    std::string directory, reason;
    std::chrono::steady_clock::time_point retry;
};

struct RuntimePathCache {
    std::string envBase;
    bool isV2 = false;
    bool rootManifestExists = false;
    std::chrono::steady_clock::time_point expires{};
    std::map<std::pair<uint32_t, uint32_t>, std::string> resolutions;
};

// One 3x cycle handed to the display, until all its frames were shown.
struct ShownCycle {
    uint64_t ticket;
    std::weak_ptr<View> view;
    double arrival;
    anr::PresentPacer::Targets targets, shown;
    unsigned reported = 0;
};

struct LiveState {
    std::mutex mutex;
    std::map<Key, std::shared_ptr<View>> views;
    std::vector<std::shared_ptr<View>> retired;
    std::map<Key, Failure> failures;
    std::map<uint64_t, std::pair<std::weak_ptr<View>, unsigned>> inFlightExtraTickets;
    std::deque<ShownCycle> shownCycles;
    double lastShown = 0.0, lastShownTarget = 0.0;
    uint64_t nextExtraTicket = 1;
    int selectedMode = 0;
    Fsr4AnrStatus status = {};
    uint64_t sceneCuts = 0;
    std::chrono::steady_clock::time_point lastPublish;
    std::atomic<bool> statusWriteInFlight{false};
    // runtime_path cache for the current env value. Guarded by mutex.
    RuntimePathCache runtimePath;
};

dispatch_queue_t status_io_queue() {
    static dispatch_queue_t q = dispatch_queue_create("org.fsr4mac.anr-status-io", DISPATCH_QUEUE_SERIAL);
    return q;
}

LiveState &live_state() {
    // The FG dylib constructor may run before this translation unit's globals.
    // Construct containers on first access, independent of link order.
    static LiveState *const state = new LiveState;
    return *state;
}

std::atomic<int> g_anr3xActive{0};

Key key(void *device, void *owner) {
    return {(uintptr_t)device, (uintptr_t)owner};
}

const char *mode_string(int selectedMode) {
    if (selectedMode == 2) return "anr3x";
    if (selectedMode == 1) return "anr";
    return "metalfx";
}

const char *encoding_string(anr::Encoding enc) {
    switch (enc) {
        case anr::Encoding::SRGB8: return "srgb8";
        case anr::Encoding::SCRGB16: return "scrgb16";
        case anr::Encoding::PQ10:
        default: return "pq10";
    }
}

void release_slot_ticket_locked(LiveState &state, uint64_t ticket) {
    auto it = state.inFlightExtraTickets.find(ticket);
    if (it != state.inFlightExtraTickets.end()) {
        if (auto v = it->second.first.lock()) {
            auto &slot = v->slots[it->second.second];
            if (slot.extraTicket == ticket) {
                slot.extraInUse = false;
                slot.extraTicket = 0;
            }
        }
        state.inFlightExtraTickets.erase(it);
    }
}

void drop_extra_locked(LiveState &state, View &view) {
    const auto &entry = view.pendingExtras.front();
    if (!entry.waitingReal) release_slot_ticket_locked(state, entry.ticket);
    view.pendingExtras.pop_front();
}

// nextDrawable can run concurrently with encode. Avoid taking the live
// runtime lock on the display thread just to read the pacing multiplier.
static char kPacedLayer;

void bind_layer_locked(View &view, id layer, std::chrono::steady_clock::time_point now) {
    view.presentLayer = layer;
    view.lastPresent = now;
    objc_setAssociatedObject(layer, &kPacedLayer, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

void reset_presentation_locked(LiveState &state, View &view) {
    while (!view.pendingExtras.empty()) drop_extra_locked(state, view);
    id layer = view.presentLayer;
    if (layer) objc_setAssociatedObject(layer, &kPacedLayer, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    view.presentLayer = nil;
    view.lastPresent = {};
}

void prune_stale_extras_locked(LiveState &state, View &view, std::chrono::steady_clock::time_point now) {
    while (!view.pendingExtras.empty() && now - view.pendingExtras.front().created > kPresentTimeout) {
        drop_extra_locked(state, view);
    }
}

void write_status_file(const std::string &path, const std::string &payload) {
    const std::string temporary = path + ".tmp";
    FILE *f = fopen(temporary.c_str(), "w");
    if (!f && errno == ENOENT) {
        NSString *folder = [@(path.c_str()) stringByDeletingLastPathComponent];
        [NSFileManager.defaultManager createDirectoryAtPath:folder withIntermediateDirectories:YES
                                                 attributes:nil error:nil];
        f = fopen(temporary.c_str(), "w");
    }
    if (!f) return;
    fwrite(payload.data(), 1, payload.size(), f);
    fclose(f);
    rename(temporary.c_str(), path.c_str());
}

void publish(bool sync = false) {
    auto &state = live_state();
    auto &status = state.status;
    auto &lastPublish = state.lastPublish;
    // Synthetic GPU checks must not overwrite the running game's receipt.
    if (const char *disabled = getenv("FSR4_ANR_STATUS_DISABLED")) {
        if (!strcmp(disabled, "1")) return;
    }
    // Games outside a CrossOver bottle share one runtime, so each has its own file.
    const char *gameStatus = getenv("FSR4_ANR_STATUS");
    const bool perGame = gameStatus && *gameStatus;
    // Launchers and Wine services load the hook too, but never generate frames.
    if (perGame && !status.encodes) return;
    const char *root = getenv("FSR4_ROOT");
    if (!perGame && (!root || !*root)) return;
    const auto now = std::chrono::steady_clock::now();
    if (!sync && lastPublish.time_since_epoch().count() && now - lastPublish < std::chrono::milliseconds(500)) return;
    if (!sync && state.statusWriteInFlight.exchange(true, std::memory_order_acq_rel)) return;
    lastPublish = now;
    const std::string path = perGame ? gameStatus : std::string(root) + "/dist/crossover/fg-status.conf";
    const char *uiMode = status.uiMode == FSR4_ANR_UI_PRECOMPOSITED ? "precomposited-adaptive" :
        status.uiMode == FSR4_ANR_UI_OVERLAY ? "premultiplied-overlay" : "none";
    const int selMode = state.selectedMode;
    char buf[2048];
    int len = snprintf(
        buf, sizeof buf,
        "t=%ld\npid=%d\nactive=%d\nreason=%s\nwidth=%u\nheight=%u\nencodes=%llu\ngenerated=%llu\nprimed=%llu\nfallbacks=%llu\n"
        "ui_mode=%s\nui_composited=%llu\nui_overlay=%llu\ncolor_format=%u\nui_format=%u\n"
        "scene_cuts=%llu\n"
        "ui_policy=temporal-tile-fit-vb20\nui_samples=%u\nui_raw_changed=%u\nui_soft=%u\nui_opaque=%u\nui_opacity_mean=%.6f\n"
        "motion_scale_x=%.6f\nmotion_scale_y=%.6f\nanr_motion_scale_x=%.6f\nanr_motion_scale_y=%.6f\n"
        "selected_mode=%s\nnative_passthrough=%d\nanr_configured=%d\nmultiplier=%u\ngenerated_extra_3x=%llu\n"
        "release=%s\nencoding=%s\nmpp_active=%d\n"
        "pacing_error_ms=%.2f\ndisplayed_fps=%.1f\nskipped_3x=%llu\n",
        (long)time(nullptr), (int)getpid(), status.active, status.reason, status.width, status.height,
        (unsigned long long)status.encodes, (unsigned long long)status.generated,
        (unsigned long long)status.primed, (unsigned long long)status.fallbacks,
        uiMode, (unsigned long long)status.uiComposited, (unsigned long long)status.uiOverlay,
        status.colorFormat, status.uiFormat,
        (unsigned long long)state.sceneCuts,
        status.uiSamples, status.uiChanged, status.uiSoft, status.uiOpaque,
        status.uiSamples ? double(status.uiOpacitySum) / (4096.0 * status.uiSamples) : 0.0,
        status.motionScaleX, status.motionScaleY, status.anrMotionScaleX, status.anrMotionScaleY,
        mode_string(selMode), selMode == 0 ? 1 : 0,
        getenv("FSR4_ANR_RUNTIME") && *getenv("FSR4_ANR_RUNTIME") ? 1 : 0,
        status.multiplier ? status.multiplier : (uint32_t)(selMode == 2 ? 3 : (selMode == 1 ? 2 : 1)),
        (unsigned long long)status.generatedExtra3x,
        status.release[0] ? status.release : "",
        status.encodingName[0] ? status.encodingName : "",
        status.mppActive,
        status.pacingErrorMs, status.displayIntervalMs > 0 ? 1000.0 / status.displayIntervalMs : 0.0,
        (unsigned long long)status.skipped3x);
    if (len <= 0) {
        if (!sync) state.statusWriteInFlight.store(false, std::memory_order_release);
        return;
    }
    const size_t bytes = std::min<size_t>((size_t)len, sizeof(buf) - 1);
    std::string payload(buf, bytes);
    if (sync) {
        write_status_file(path, payload);
    } else {
        dispatch_async(status_io_queue(), ^{
            write_status_file(path, payload);
            live_state().statusWriteInFlight.store(false, std::memory_order_release);
        });
    }
}

// How far the time between two frames on screen is from the time that passed
// in the game. Shown to the user, because FPS alone hides uneven pacing.
void record_display_error(LiveState &state, const ShownCycle &cycle) {
    for (unsigned i = 0; i < anr::PresentPacer::kFrames; ++i) {
        const double shown = cycle.shown[i], target = cycle.targets[i];
        if (!(shown > 0.0)) {
            ++state.status.skipped3x;
            state.lastShown = 0.0;
            continue;
        }
        const double gap = shown - state.lastShown;
        if (state.lastShown > 0.0 && gap > 0.0 && gap < 0.25) {
            const double error = std::fabs(gap - (target - state.lastShownTarget)) * 1e3;
            auto &status = state.status;
            status.pacingErrorMs += (error - status.pacingErrorMs) * 0.02;
            status.displayIntervalMs += (gap * 1e3 - status.displayIntervalMs) * (status.displayIntervalMs > 0 ? 0.02 : 1.0);
        }
        state.lastShown = shown;
        state.lastShownTarget = target;
    }
}

// The clock of CACurrentMediaTime and drawable presentation times. Unlike
// steady_clock it stops while the Mac sleeps.
double display_clock() {
    return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
}

int reject(const char *why) {
    auto &status = live_state().status;
    const bool changed = strncmp(status.reason, why, sizeof status.reason) != 0 || status.active;
    if (changed) {
        fprintf(stderr, "[anr-fg] %s\n", why);
        const char *path = getenv("FSR4_HOOK_LOG");
        if (path && *path) {
            if (FILE *file = fopen(path, "a")) {
                fprintf(file, "[anr-fg] %s\n", why);
                fclose(file);
            }
        }
    }
    status.active = 0;
    g_anr3xActive.store(0, std::memory_order_release);
    snprintf(status.reason, sizeof status.reason, "%s", why);
    ++status.fallbacks;
    publish();
    return 0;
}

bool is_v2_manifest_file(NSString *manifestPath) {
    NSData *data = [NSData dataWithContentsOfFile:manifestPath];
    if (!data || data.length > 32u * 1024u * 1024u) return false;
    NSDictionary *obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    return [obj isKindOfClass:NSDictionary.class] && [obj[@"schema"] isEqual:@"fsr4_anr_runtime_v2"];
}

// v1-profile hits, misses and anything resolved under a transient verdict stay
// cached only briefly: a runtime that is still being copied into place must be
// picked up without a restart, and a half-written install must never freeze a
// positive answer forever.
constexpr auto kRuntimePathTTL = std::chrono::seconds(2);

// Cap on distinct resolutions tracked per env base. Far beyond any real
// session; hitting it just clears the map and re-probes a few stats.
constexpr size_t kRuntimePathMaxResolutions = 32;

// Caller holds live_state().mutex. A V2 root serves all resolutions; do not
// construct paths or read its manifest again on the render thread.
std::string runtime_path(uint32_t width, uint32_t height) {
    const char *base = getenv("FSR4_ANR_RUNTIME");
    if (!base) base = "";
    auto &cache = live_state().runtimePath;
    if (cache.envBase != base) {
        cache = {};
        cache.envBase = base;
    }
    if (cache.isV2 || cache.envBase.empty()) return cache.envBase;

    const auto now = std::chrono::steady_clock::now();
    NSString *root = nil;
    if (now >= cache.expires) {
        cache.resolutions.clear();
        root = [NSString stringWithUTF8String:base];
        if (!root) return "";
        NSString *manifest = [root stringByAppendingPathComponent:@"manifest.json"];
        cache.rootManifestExists = [NSFileManager.defaultManager fileExistsAtPath:manifest];
        cache.isV2 = cache.rootManifestExists && is_v2_manifest_file(manifest);
        cache.expires = now + kRuntimePathTTL;
        if (cache.isV2) return cache.envBase;
    }

    const auto resolutionKey = std::make_pair(width, height);
    const auto cached = cache.resolutions.find(resolutionKey);
    if (cached != cache.resolutions.end()) return cached->second;

    std::string resolved;
    if (!root) root = [NSString stringWithUTF8String:base];
    NSString *profile = [root stringByAppendingPathComponent:[NSString stringWithFormat:@"%ux%u", width, height]];
    if ([NSFileManager.defaultManager fileExistsAtPath:[profile stringByAppendingPathComponent:@"manifest.json"]]) {
        resolved = profile.UTF8String;
    } else if (cache.rootManifestExists) {
        resolved = cache.envBase;
    }
    if (cache.resolutions.size() >= kRuntimePathMaxResolutions) cache.resolutions.clear();
    cache.resolutions.emplace(resolutionKey, resolved);
    return resolved;
}

bool ui_format_matches(MTLPixelFormat a, MTLPixelFormat b) {
    auto byteColor = [](MTLPixelFormat f) {
        return f == MTLPixelFormatBGRA8Unorm || f == MTLPixelFormatRGBA8Unorm
            || f == MTLPixelFormatBGRA8Unorm_sRGB || f == MTLPixelFormatRGBA8Unorm_sRGB;
    };
    return a == b || (byteColor(a) && byteColor(b));
}

anr::Encoding pick_v2_encoding(int colorEncoding) {
    if (colorEncoding == 1) return anr::Encoding::SRGB8;
    if (colorEncoding == 0) return anr::Encoding::SCRGB16;
    return anr::Encoding::PQ10;
}

MTLPixelFormat internal_color_format(bool isV2, anr::Encoding enc) {
    if (!isV2) return MTLPixelFormatRGB10A2Unorm;
    switch (enc) {
        case anr::Encoding::SRGB8: return MTLPixelFormatRGBA8Unorm;
        case anr::Encoding::SCRGB16: return MTLPixelFormatRGBA16Float;
        case anr::Encoding::PQ10:
        default: return MTLPixelFormatRGB10A2Unorm;
    }
}

bool format_matches_v2_native(MTLPixelFormat fmt, anr::Encoding enc) {
    switch (enc) {
        case anr::Encoding::SRGB8:
            return ui_format_matches(fmt, MTLPixelFormatRGBA8Unorm);
        case anr::Encoding::SCRGB16:
            return fmt == MTLPixelFormatRGBA16Float;
        case anr::Encoding::PQ10:
        default:
            return fmt == MTLPixelFormatRGB10A2Unorm;
    }
}

id<MTLTexture> tex(id<MTLDevice> device, MTLPixelFormat format, uint32_t width, uint32_t height,
                   MTLTextureUsage extraUsage = 0) {
    auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                         width:width
                                                                        height:height
                                                                     mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | extraUsage;
    descriptor.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:descriptor];
}

std::shared_ptr<View> create(const Fsr4AnrFrame &f, MTLPixelFormat outputFmt,
                             const std::string &directory, std::string &error) {
    auto v = std::make_shared<View>();
    v->device = (__bridge id<MTLDevice>)f.device;
    v->directory = directory;
    v->width = f.uw;
    v->height = f.uh;
    v->rw = f.rw;
    v->rh = f.rh;
    v->encoding = f.colorEncoding;
    v->outputFormat = outputFmt;
    const char *white = getenv("FSR4_ANR_WHITE_NITS");
    if (white) {
        const float value = strtof(white, nullptr);
        if (std::isfinite(value) && value > 0) v->whiteNits = value;
    }
    const char *nativeDm = getenv("FSR4_ANR_NATIVE_DM");
    v->nativeRenderDm = nativeDm && strcmp(nativeDm, "1") == 0;
    v->runtime = std::make_unique<anr::Runtime>(v->device, directory);

    const anr::Encoding v2Enc = pick_v2_encoding(f.colorEncoding);
    // Load ThreeX phases (0.5, 1/3, 2/3) on V.B20 so live 2x <-> 3x switches require zero reload.
    // On legacy V.B14 (v1), TwoX is used to keep load cost minimal.
    NSString *manifestPath = [[NSString stringWithUTF8String:directory.c_str()] stringByAppendingPathComponent:@"manifest.json"];
    const bool expectV2 = is_v2_manifest_file(manifestPath);
    const anr::PhaseMode pmode = expectV2 ? anr::PhaseMode::ThreeX : anr::PhaseMode::TwoX;
    if (!v->runtime->initialize(error, f.uw, f.uh, v2Enc, pmode)) return {};
    if (v->runtime->width() != f.uw || v->runtime->height() != f.uh) {
        error = "ANR runtime resolution does not match game FG";
        return {};
    }

    const char *coalesced = getenv("FSR4_ANR_COALESCED");
    v->runtime->set_coalesced(!coalesced || *coalesced != '0');

    const char *root = getenv("FSR4_BOTTLE_ASSETS") ?: getenv("FSR4_ROOT");
    if (!root || !*root) {
        error = "FSR4_ROOT required for ANR helper shaders";
        return {};
    }
    NSString *libraryPath = [[NSString stringWithUTF8String:root] stringByAppendingPathComponent:@"build/anr_helpers_ui_v2.metallib"];
    NSError *metalError = nil;
    id<MTLLibrary> library = fsr4_anr_helpers(v->device, libraryPath, &metalError);
    auto pipeline = [&](NSString *name, NSUInteger threads = 256) -> id<MTLComputePipelineState> {
        // Metal rejects a nil computeFunction before the optional fallback can run.
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) return nil;
        MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = function;
        pd.maxTotalThreadsPerThreadgroup = threads;
        pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = threads == 256;
        return [v->device newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
                                                    reflection:nil error:&metalError];
    };
    if (!library) {
        error = "ANR helpers: " + std::string(metalError.localizedDescription.UTF8String);
        return {};
    }
    NSString *names[kHelpers] = {@"anr_import", @"anr_import_dm", @"anr_hudless_match", @"anr_hudless_convert",
        @"anr_ui_fit", @"anr_ui_history", @"anr_ui_history_convert", @"anr_cut_luma", @"anr_cut_decide",
        @"anr_export", @"anr_export", @"anr_cut_copy", @"anr_cut_copy", @"anr_retire"};
    for (unsigned i = 0; i < kHelpers; ++i) {
        Helper pass = static_cast<Helper>(i);
        const bool optional = (pass == Helper::HistoryConvert || pass == Helper::CutCopy || pass == Helper::CutCopyExtra);
        if (pass == Helper::Extra) v->pipelines[i] = v->pipelines[(unsigned)Helper::Export];
        else if (pass == Helper::CutCopy) {
            v->pipelines[i] = pipeline(@"anr_cut_copy_16x64");
            v->tiledCutCopy = v->pipelines[i] != nil;
            if (!v->tiledCutCopy) v->pipelines[i] = pipeline(names[i]);
        } else if (pass == Helper::CutCopyExtra) v->pipelines[i] = v->pipelines[(unsigned)Helper::CutCopy];
        else v->pipelines[i] = pipeline(names[i], pass == Helper::Retire ? 1 : pass == Helper::Fit ? 64 : 256);
        if (!v->pipelines[i] && !optional) {
            error = "ANR helper pipeline unavailable: " + std::string(names[i].UTF8String);
            return {};
        }
    }
    // Optional: only needed for outputs without shader-write usage.
    MTLRenderPipelineDescriptor *drawDescriptor = [MTLRenderPipelineDescriptor new];
    drawDescriptor.vertexFunction = [library newFunctionWithName:@"anr_present_vs"];
    drawDescriptor.fragmentFunction = [library newFunctionWithName:@"anr_output_fs"];
    drawDescriptor.colorAttachments[0].pixelFormat = outputFmt;
    if (drawDescriptor.vertexFunction && drawDescriptor.fragmentFunction) {
        v->drawOutput = [v->device newRenderPipelineStateWithDescriptor:drawDescriptor error:&metalError];
    }

    const char *cuts = getenv("FSR4_ANR_SCENE_CUT");
    v->sceneCut = v->runtime->is_v2() && (!cuts || strcmp(cuts, "0") != 0);
    if (v->sceneCut) {
        v->luma = [v->device newBufferWithLength:kLumaBytes + 4 options:MTLResourceStorageModePrivate];
        v->cutCells = [v->device newBufferWithLength:540 * 132 * 4 options:MTLResourceStorageModePrivate];
        if (!v->luma || !v->cutCells) {
            error = "ANR scene-cut buffer allocation failed";
            return {};
        }
    }

    for (auto &slot : v->slots) {
        slot.constants = [v->device newBufferWithLength:512 options:MTLResourceStorageModeShared];
        slot.completion = [v->device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!slot.constants || !slot.completion) {
            error = "ANR frame slot allocation failed";
            return {};
        }
        *static_cast<uint32_t *>(slot.completion.contents) = 1;
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = slot.residencyKey.size();
        slot.residency = [v->device newResidencySetWithDescriptor:rd error:&metalError];
        MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 7;
        td.maxTextureBindCount = 6;
        for (auto &args : slot.args) {
            args = [v->device newArgumentTableWithDescriptor:td error:&metalError];
            if (!args) {
                error = "ANR helper argument table allocation failed";
                return {};
            }
        }
        td.maxBufferBindCount = td.maxTextureBindCount = 1;
        slot.drawArgs = [v->device newArgumentTableWithDescriptor:td error:&metalError];
        if (!slot.residency || !slot.drawArgs) {
            error = "ANR argument/residency allocation failed";
            return {};
        }
    }
    return v;
}

void harvest_cuts(View &v) {
    for (auto &slot : v.slots) {
        if (!slot.cutPending || __atomic_load_n((uint32_t *)slot.completion.contents, __ATOMIC_ACQUIRE) != 1) continue;
        uint32_t cut;
        memcpy(&cut, (const uint8_t *)slot.completion.contents + kCutOffset, sizeof cut);
        live_state().sceneCuts += cut != 0u;
        slot.cutPending = false;
    }
}

void collect() {
    auto &retired = live_state().retired;
    for (auto it = retired.begin(); it != retired.end();) {
        harvest_cuts(**it);
        if ((*it)->finished()) it = retired.erase(it);
        else ++it;
    }
}

void read_ui_stats(View &v) {
    auto &status = live_state().status;
    for (const auto &slot : v.slots) {
        if (slot.uiSequence > v.uiStatsRead && slot.finished()) {
            uint32_t values[5];
            memcpy(values, (const uint8_t *)slot.completion.contents + 16, sizeof values);
            status.uiSamples = values[0];
            status.uiChanged = values[1];
            status.uiSoft = values[2];
            status.uiOpaque = values[3];
            status.uiOpacitySum = values[4];
            v.uiStatsRead = slot.uiSequence;
        }
    }
}

float ui_noise_floor(MTLPixelFormat format) {
    if (format == MTLPixelFormatRGBA8Unorm || format == MTLPixelFormatBGRA8Unorm
        || format == MTLPixelFormatRGBA8Unorm_sRGB || format == MTLPixelFormatBGRA8Unorm_sRGB) {
        return 2.5f / 255.f;
    }
    if (format == MTLPixelFormatRGB10A2Unorm) return 2.5f / 1023.f;
    // Half-float (10-bit mantissa) has 1 ULP = 1/1024 at 1.0; use 2.5 ULP so FP16 quantization
    // between clean and composited surfaces is not misclassified as active HUD.
    return 2.5f / 1024.f;
}

bool depth_format(MTLPixelFormat format) {
    switch (format) {
        case MTLPixelFormatR32Float:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatDepth16Unorm:
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        case MTLPixelFormatDepth24Unorm_Stencil8: // Still exposed on Intel Macs.
#pragma clang diagnostic pop
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth32Float_Stencil8: return true;
        default: return false;
    }
}

bool contains_rect(id<MTLTexture> texture, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    return uint64_t(x) + w <= texture.width && uint64_t(y) + h <= texture.height;
}

bool ensure_ui_storage(View &v) {
    const size_t pixels = size_t(v.width) * v.height;
    const size_t tiles = size_t((v.width + 15) / 16) * ((v.height + 15) / 16);
    if (!v.fits) v.fits = [v.device newBufferWithLength:tiles * 32 options:MTLResourceStorageModePrivate];
    if (!v.uiHistory) v.uiHistory = [v.device newBufferWithLength:pixels * 12 + tiles * 32 options:MTLResourceStorageModePrivate];
    if (!v.slopes) v.slopes = [v.device newBufferWithLength:pixels * 2 options:MTLResourceStorageModePrivate];
    return v.fits && v.uiHistory && v.slopes;
}

void helper_barrier(id encoder, bool metal4) {
    if (metal4) {
        [(id<MTL4ComputeCommandEncoder>)encoder barrierAfterEncoderStages:MTLStageDispatch
            beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    } else {
        [(id<MTLComputeCommandEncoder>)encoder memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    }
}

void encode_helper(View &v, id encoder, bool metal4, Helper pass,
                   id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion,
                   id<MTLTexture> output, id<MTLTexture> ui = nil, id<MTLBuffer> hardFrame = nil) {
    auto &slot = v.slots[v.activeSlot];
    auto index = static_cast<unsigned>(pass);
    auto args = slot.args[index];
    auto classic = (id<MTLComputeCommandEncoder>)encoder;
    auto modern = (id<MTL4ComputeCommandEncoder>)encoder;
    auto buffer = [&](unsigned i, id<MTLBuffer> resource, NSUInteger offset = 0) {
        if (metal4) [args setAddress:resource.gpuAddress + offset atIndex:i];
        else [classic setBuffer:resource offset:offset atIndex:i];
    };
    auto texture = [&](unsigned i, id<MTLTexture> resource) {
        if (metal4) [args setTexture:resource.gpuResourceID atIndex:i];
        else [classic setTexture:resource atIndex:i];
    };
    NSUInteger width = v.width;
    NSUInteger height = v.height;
    MTLSize threads = MTLSizeMake(16, 16, 1);
    MTLSize groups = MTLSizeMake((width + 15) / 16, (height + 15) / 16, 1);
    buffer(0, slot.constants, (pass == Helper::Extra || pass == Helper::CutCopyExtra) ? 256 : 0);
    switch (pass) {
        case Helper::Import:
            texture(0, color);
            texture(3, v.color);
            [[fallthrough]];
        case Helper::ImportDM:
            texture(1, depth);
            texture(2, motion);
            texture(4, v.depth);
            texture(5, v.motion);
            if (pass == Helper::ImportDM) groups = MTLSizeMake((v.depth.width + 15) / 16, (v.depth.height + 15) / 16, 1);
            break;
        case Helper::Luma:
            texture(0, color);
            texture(1, motion);
            texture(2, ui ?: color);
            buffer(1, v.luma);
            buffer(2, v.cutCells);
            buffer(3, slot.completion, kVoteOffset);
            groups = MTLSizeMake(30, 18, 1);
            break;
        case Helper::Decide:
            buffer(2, v.cutCells);
            buffer(3, slot.completion, kCutOffset);
            buffer(4, hardFrame);
            buffer(5, v.luma, kLumaBytes);
            groups = MTLSizeMake(1, 1, 1);
            break;
        case Helper::CutCopy:
        case Helper::CutCopyExtra:
            if (v.tiledCutCopy) groups.height = (height + 63) / 64;
            texture(1, output);
            texture(2, color);
            buffer(6, slot.completion, kCutOffset);
            break;
        case Helper::Retire:
            buffer(0, slot.completion);
            groups = threads = MTLSizeMake(1, 1, 1);
            break;
        default:
            texture(2, color);
            texture(3, ui ?: color);
            buffer(2, slot.completion, kVoteOffset);
            if (pass == Helper::Match) groups = MTLSizeMake((width + 63) / 64, (height + 63) / 64, 1);
            if (pass == Helper::ConvertHudless || pass == Helper::HistoryConvert) texture(4, v.color);
            if (pass == Helper::Fit || pass == Helper::History || pass == Helper::HistoryConvert) buffer(3, v.fits);
            if (pass == Helper::Fit) threads = MTLSizeMake(8, 8, 1);
            if (pass == Helper::History || pass == Helper::HistoryConvert) {
                buffer(1, slot.completion, kStatsOffset);
                buffer(4, v.uiHistory);
            }
            if (pass == Helper::Export || pass == Helper::Extra) {
                texture(0, v.generated);
                texture(1, output);
            }
            if (pass == Helper::History || pass == Helper::HistoryConvert || pass == Helper::Export || pass == Helper::Extra) {
                buffer(5, v.slopes ?: slot.completion);
                buffer(6, slot.completion, kCutOffset);
            }
            break;
    }
    if (metal4) {
        [modern setComputePipelineState:v.pipelines[index]];
        [modern setArgumentTable:args];
        [modern dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    } else {
        [classic setComputePipelineState:v.pipelines[index]];
        [classic dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    }
}

// Draw the finished frame into an output that only allows rendering.
bool draw_output(View &v, id command, bool metal4, id<MTLTexture> output, uint32_t x, uint32_t y, id<MTLFence> fence) {
    auto &slot = v.slots[v.activeSlot];
    const uint32_t origin[2] = {x, y};
    memcpy((uint8_t *)slot.constants.contents + kDrawOriginOffset, origin, sizeof origin);
    const bool coversTexture = !x && !y && output.width == v.width && output.height == v.height;
    const MTLScissorRect area = {x, y, v.width, v.height};
    auto attach = [&](MTLRenderPassColorAttachmentDescriptor *attachment) {
        attachment.texture = output;
        attachment.loadAction = coversTexture ? MTLLoadActionDontCare : MTLLoadActionLoad;
        attachment.storeAction = MTLStoreActionStore;
    };
    if (metal4) {
        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        attach(pass.colorAttachments[0]);
        id<MTL4RenderCommandEncoder> encoder = [(id<MTL4CommandBuffer>)command renderCommandEncoderWithDescriptor:pass];
        if (!encoder) return false;
        [encoder barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageFragment
                       visibilityOptions:MTL4VisibilityOptionDevice];
        [slot.drawArgs setAddress:slot.constants.gpuAddress + kDrawOriginOffset atIndex:0];
        [slot.drawArgs setTexture:v.writableOutput.gpuResourceID atIndex:0];
        [encoder setArgumentTable:slot.drawArgs atStages:MTLRenderStageFragment];
        [encoder setRenderPipelineState:v.drawOutput];
        [encoder setScissorRect:area];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        // The game expects the result from a compute pass, so its own barrier may skip fragment work.
        [encoder barrierAfterStages:MTLStageFragment beforeQueueStages:MTLStageAll
                  visibilityOptions:MTL4VisibilityOptionDevice];
        if (fence) [encoder updateFence:fence afterEncoderStages:MTLStageFragment];
        [encoder endEncoding];
        return true;
    }
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    attach(pass.colorAttachments[0]);
    id<MTLRenderCommandEncoder> encoder = [(id<MTLCommandBuffer>)command renderCommandEncoderWithDescriptor:pass];
    if (!encoder) return false;
    if (fence) [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
    [encoder setFragmentBuffer:slot.constants offset:kDrawOriginOffset atIndex:0];
    [encoder setFragmentTexture:v.writableOutput atIndex:0];
    [encoder setRenderPipelineState:v.drawOutput];
    [encoder setScissorRect:area];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (fence) [encoder updateFence:fence afterStages:MTLRenderStageFragment];
    [encoder endEncoding];
    return true;
}

void update_slot_residency(FrameSlot &slot, id<MTLTexture> c, id<MTLTexture> d, id<MTLTexture> m,
                           id<MTLTexture> o, id<MTLTexture> ui, View &v) {
    id objs[] = {c, d, m, o, v.color, v.depth, v.motion, v.generated, slot.constants, slot.completion,
                 ui, slot.extraOutput, v.fits, v.uiHistory, v.slopes, v.luma, v.cutCells, v.writableOutput};
    decltype(slot.residencyKey) next = {};
    static_assert(sizeof(objs) / sizeof(objs[0]) == std::tuple_size<decltype(next)>::value);
    for (size_t i = 0; i < next.size(); ++i) next[i] = (uintptr_t)(__bridge void *)objs[i];
    if (slot.residencyKey == next) {
        return;
    }
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:next.size()];
    [slot.residency removeAllAllocations];
    for (id obj : objs) {
        if (obj) {
            [arr addObject:obj];
            [slot.residency addAllocation:obj];
        }
    }
    slot.resources = arr;
    [slot.residency commit];
    slot.residencyKey = next;
}

} // namespace

int fsr4_anr_encode_frame(const Fsr4AnrFrame *frame) {
    @autoreleasepool {
        auto &state = live_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        auto &status = state.status;
        auto &views = state.views;
        auto &retired = state.retired;
        auto &failures = state.failures;
        ++status.encodes;
        collect();

        const int selMode = fsr4_anr_selected_mode();
        state.selectedMode = selMode;
        status.selectedAnr = selMode != 0 ? 1 : 0;
        status.multiplier = (uint32_t)fsr4_anr_multiplier();
        if (!status.selectedAnr) return reject("MetalFX FG selected");

        const char *reason = fsr4_anr_frame_reason(frame);
        if (reason) return reject(reason);
        const auto &f = *frame;
        status.width = f.uw;
        status.height = f.uh;
        status.uiMode = fsr4_anr_ui_mode(&f);
        status.motionScaleX = f.motionScaleX;
        status.motionScaleY = f.motionScaleY;
        status.anrMotionScaleX = f.motionScaleX * float(f.uw) / f.rw;
        status.anrMotionScaleY = f.motionScaleY * float(f.uh) / f.rh;

        id command = (__bridge id)f.commandBuffer;
        id<MTLDevice> device = (__bridge id<MTLDevice>)f.device;
        const bool metal4 = [command respondsToSelector:@selector(useResidencySet:)]
            && ![command respondsToSelector:@selector(addCompletedHandler:)];
        if (![command respondsToSelector:@selector(device)] || [command device] != device) {
            return reject("ANR: command buffer device mismatch");
        }
        if (!metal4 && ![command respondsToSelector:@selector(addCompletedHandler:)]) {
            return reject("ANR: unsupported FG command buffer API");
        }

        id<MTLTexture> color = (__bridge id<MTLTexture>)f.color;
        id<MTLTexture> depth = (__bridge id<MTLTexture>)f.depth;
        id<MTLTexture> motion = (__bridge id<MTLTexture>)f.motion;
        id<MTLTexture> output = (__bridge id<MTLTexture>)f.output;
        id<MTLTexture> ui = (__bridge id<MTLTexture>)f.ui;
        status.colorFormat = (uint32_t)color.pixelFormat;
        status.uiFormat = (uint32_t)ui.pixelFormat;

        for (auto texture : {color, depth, motion, output}) {
            if (texture.device != device || texture.textureType != MTLTextureType2D) {
                return reject("ANR: incompatible FG texture/device");
            }
        }
        if (ui) {
            if (ui.device != device || ui.textureType != MTLTextureType2D || ui.width != f.uw || ui.height != f.uh) {
                return reject("ANR: UI texture extent/device mismatch; keeping MetalFX");
            }
            if (!(ui.usage & MTLTextureUsageShaderRead)) {
                return reject("ANR: UI texture must be shader-readable; keeping MetalFX");
            }
            if (!ui_format_matches(ui.pixelFormat, output.pixelFormat)) {
                return reject("ANR: UI and scene color formats differ; keeping MetalFX");
            }
            if (ui == output) return reject("ANR: UI aliases FG output; keeping MetalFX");
            if (color == output) return reject("ANR: scene aliases FG output during UI recomposition; keeping MetalFX");
            if (!f.uiComposited && (ui.pixelFormat == MTLPixelFormatRGB9E5Float || ui.pixelFormat == MTLPixelFormatRG11B10Float)) {
                return reject("ANR: separate UI overlay needs an alpha channel; keeping MetalFX");
            }
        }
        if (!contains_rect(color, f.colorOffsetX, f.colorOffsetY, f.uw, f.uh)
            || !contains_rect(output, f.outputOffsetX, f.outputOffsetY, f.uw, f.uh)
            || !contains_rect(depth, f.depthOffsetX, f.depthOffsetY, f.rw, f.rh)
            || !contains_rect(motion, f.motionOffsetX, f.motionOffsetY, f.rw, f.rh)) {
            return reject("ANR: unsupported FG texture extent");
        }
        if (!depth_format(depth.pixelFormat)) {
            return reject("ANR: depth format unsupported");
        }
        if (motion.pixelFormat != MTLPixelFormatRG16Float && motion.pixelFormat != MTLPixelFormatRG32Float) {
            return reject("ANR: motion format unsupported");
        }
        if (!(color.usage & MTLTextureUsageShaderRead)) return reject("ANR: FG color is not shader-readable");
        if (!(depth.usage & MTLTextureUsageShaderRead)) return reject("ANR: FG depth is not shader-readable");
        if (!(motion.usage & MTLTextureUsageShaderRead)) return reject("ANR: FG motion is not shader-readable");
        // Some games let only the render pipeline touch the output. ANR then
        // writes its own texture and draws the finished frame into the game's.
        const bool renderOnlyOutput = !(output.usage & MTLTextureUsageShaderWrite);
        if (renderOnlyOutput && !(output.usage & MTLTextureUsageRenderTarget)) {
            return reject("ANR: FG output allows neither shader writes nor rendering");
        }

        const std::string directory = runtime_path(f.uw, f.uh);
        if (directory.empty()) {
            if (!getenv("FSR4_ANR_RUNTIME") || !*getenv("FSR4_ANR_RUNTIME")) {
                return reject("ANR: FSR4_ANR_RUNTIME not configured");
            }
            char why[160];
            snprintf(why, sizeof why, "ANR: no prepared graph for %ux%u; prepare V.B20 runtime or 1080p/1440p/2160p", f.uw, f.uh);
            return reject(why);
        }
        if (retired.size() >= 8) return reject("ANR: retired GPU resources still pending");

        const Key ownerKey = key(f.device, f.owner);
        auto cached = failures.find(ownerKey);
        if (cached != failures.end() && cached->second.directory == directory
            && std::chrono::steady_clock::now() < cached->second.retry) {
            return reject(cached->second.reason.c_str());
        }
        failures.erase(ownerKey);

        auto &view = views[ownerKey];
        if (view && view->gpu_failed()) return reject("ANR: GPU failure; restart game");
        if (view && (view->directory != directory || view->width != f.uw || view->height != f.uh
                     || view->encoding != f.colorEncoding
                     || view->outputFormat != output.pixelFormat || view->failed)) {
            reset_presentation_locked(state, *view);
            if (!view->finished()) retired.push_back(view);
            else harvest_cuts(*view);
            view.reset();
        }

        std::string error;
        if (!view) {
            try {
                @try { view = create(f, output.pixelFormat, directory, error); }
                @catch (NSException *exception) {
                    error = exception.reason ? exception.reason.UTF8String : "ANR runtime initialization exception";
                }
            } catch (const std::exception &exception) {
                error = exception.what();
            }
        }
        if (!view) {
            failures[ownerKey] = {directory, error, std::chrono::steady_clock::now() + std::chrono::seconds(2)};
            return reject(error.c_str());
        }

        View &v = *view;
        if (renderOnlyOutput && !v.drawOutput) return reject("ANR: output draw pipeline unavailable");
        v.rw = f.rw;
        v.rh = f.rh;
        read_ui_stats(v);
        const auto now = std::chrono::steady_clock::now();
        const bool isV2 = v.runtime->is_v2();
        const bool want3x = (selMode == 2) && isV2;
        const bool temporalGap = v.lastFrame.time_since_epoch().count()
            && now - v.lastFrame > std::chrono::milliseconds(500);
        // hardFrame has one projection-mode bit for *both* depth planes. A
        // finite/infinite transition cannot reinterpret the previous samples.
        const bool projectionChanged = v.history && (std::isinf(v.prevFar) != std::isinf(f.farPlane)
            || v.prevReversed != bool(f.depthReversed));
        const bool priming = !v.history || f.reset || temporalGap || projectionChanged;
        if (want3x) {
            const bool lostLayer = v.lastPresent.time_since_epoch().count()
                && (!v.presentLayer || now - v.lastPresent > kPresentTimeout);
            if (priming || v.presentMetal4 != metal4 || lostLayer) {
                reset_presentation_locked(state, v);
            }
            v.presentMetal4 = metal4;
            prune_stale_extras_locked(state, v, now);
        }
        if (!v.acquire(want3x)) {
            v.history = false;
            return reject("ANR: all frame slots busy; keeping MetalFX");
        }
        auto &slot = v.slots[v.activeSlot];
        harvest_cuts(v);
        v.runtime->set_frame_slot(v.activeSlot);

        status.multiplier = want3x ? 3u : 2u;
        status.mppActive = v.runtime->mpp_active() ? 1 : 0;
        snprintf(status.release, sizeof status.release, "%s", v.runtime->release_name().c_str());
        snprintf(status.encodingName, sizeof status.encodingName, "%s", encoding_string(v.runtime->encoding()));

        if (priming) v.pacer.reset();
        const double arrival = display_clock();
        const auto displayTimes = v.pacer.next(arrival);
        v.lastFrame = now;
        if (v.swapPending) {
            v.runtime->swap_history();
            v.swapPending = false;
        }

        // Priming encodes the pair only, without interpolation or presentation.
        if (want3x && !priming && !slot.extraOutput) {
            slot.extraOutput = tex(v.device, output.pixelFormat, f.uw, f.uh, MTLTextureUsageRenderTarget);
            if (!slot.extraOutput) {
                return reject("ANR: 3x extra output texture allocation failed");
            }
        }

        const bool drawsOutput = renderOnlyOutput && !priming;
        if (drawsOutput && !v.writableOutput) {
            v.writableOutput = tex(v.device, output.pixelFormat, f.uw, f.uh);
            if (!v.writableOutput) return reject("ANR: writable output allocation failed");
        }
        // Every compute pass below writes here instead of the game's texture.
        id<MTLTexture> target = drawsOutput ? v.writableOutput : output;
        const uint32_t targetX = drawsOutput ? 0 : f.outputOffsetX;
        const uint32_t targetY = drawsOutput ? 0 : f.outputOffsetY;

        const bool uiStats = !priming && status.uiMode == FSR4_ANR_UI_PRECOMPOSITED && now >= v.nextUIStats;
        if (uiStats) v.nextUIStats = now + std::chrono::milliseconds(500);
        slot.uiSequence = uiStats ? ++v.uiSequence : 0;
        memset((uint8_t *)slot.completion.contents + kStatsOffset, 0, kCutOffset + 4 - kStatsOffset);

        const bool colorNative = isV2
            ? format_matches_v2_native(color.pixelFormat, v.runtime->encoding())
            : (f.colorEncoding == 2 && color.pixelFormat == MTLPixelFormatRGB10A2Unorm);
        const bool fullDm = f.rw == f.uw && f.rh == f.uh;
        const bool renderDm = isV2 && !fullDm;
        const bool precomposited = status.uiMode == FSR4_ANR_UI_PRECOMPOSITED;
        if (precomposited && !ensure_ui_storage(v)) return reject("ANR: HUD history allocation failed");
        // V.B14 cannot consume atlas offsets. Crop in its import pass instead.
        const bool directColor = colorNative && !precomposited && (isV2 || (!f.colorOffsetX && !f.colorOffsetY));
        const bool directDM = (isV2 || (!f.depthOffsetX && !f.depthOffsetY && !f.motionOffsetX && !f.motionOffsetY))
            && depth.pixelFormat == MTLPixelFormatR32Float
            && motion.pixelFormat == MTLPixelFormatRG16Float && (fullDm || (renderDm && v.nativeRenderDm));
        const bool importColor = !directColor && !precomposited;
        const bool importDM = !directDM || importColor;
        // V.B20 reads its half-finished target back to fill holes.
        const bool targetReadable = !isV2 || (target.usage & MTLTextureUsageShaderRead);
        const bool directNativeTarget = targetReadable && !ui && colorNative && !f.outputIsSrgbView
            && !targetX && !targetY && target.width == f.uw && target.height == f.uh
            && format_matches_v2_native(target.pixelFormat, v.runtime->encoding());
        const bool directExport = directNativeTarget && !v.sceneCut;
        const bool directCutExport = directNativeTarget && v.sceneCut && color != target
            && v.pipelines[(unsigned)Helper::CutCopy] != nil;
        const bool directTarget = directExport || directCutExport;
        if (!directExport && color == target) return reject("ANR: scene aliases export target");

        // Native input and output are independent. Keep any conversion textures
        // once allocated so switching HUD modes does not churn GPU allocations.
        if (!directColor && !v.color) {
            v.color = tex(device, internal_color_format(isV2, v.runtime->encoding()), f.uw, f.uh);
            if (!v.color) return reject("ANR: color conversion allocation failed");
        }
        if (!priming && !directTarget && !v.generated) {
            v.generated = tex(device, internal_color_format(isV2, v.runtime->encoding()), f.uw, f.uh);
            if (!v.generated) return reject("ANR: interpolation target allocation failed");
        }
        if (importDM) {
            const unsigned dw = renderDm ? f.rw : f.uw;
            const unsigned dh = renderDm ? f.rh : f.uh;
            if (!v.depth || !v.motion || v.depth.width != dw || v.depth.height != dh) {
                // Older in-flight slots retain their previous conversion textures.
                v.depth = tex(device, MTLPixelFormatR32Float, dw, dh);
                v.motion = tex(device, MTLPixelFormatRG16Float, dw, dh);
                if (!v.depth || !v.motion) return reject("ANR: depth/motion conversion allocation failed");
            }
        }

        const uint32_t helperEncoding = (uint32_t)f.colorEncoding | (isV2 ? kNativeEncodingBit : 0u)
            | (renderDm ? kRenderDmBit : 0u);
        Convert constants = {
            f.uw, f.uh, f.rw, f.rh, helperEncoding, (uint32_t)f.depthReversed, v.whiteNits,
            (uint32_t)status.uiMode | (uiStats ? 256u : 0u), ui_noise_floor(ui ? ui.pixelFormat : color.pixelFormat),
            (uint32_t)f.colorIsSrgbView, (uint32_t)f.outputIsSrgbView, (uint32_t)f.uiIsSrgbView,
            f.colorOffsetX, f.colorOffsetY, f.depthOffsetX, f.depthOffsetY, f.motionOffsetX, f.motionOffsetY,
            targetX, targetY, (priming ? 0u : (2u | (uint32_t)v.uiHistoryValid)), v.lumaParity,
            f.motionScaleX, f.motionScaleY, ui_format_matches(output.pixelFormat, MTLPixelFormatRGBA8Unorm) ? 255.f :
                (output.pixelFormat == MTLPixelFormatRGB10A2Unorm ? 1023.f : 0.f)
        };
        memcpy(slot.constants.contents, &constants, sizeof(constants));
        if (want3x) {
            constants.outputX = 0;
            constants.outputY = 0;
            memcpy((uint8_t *)slot.constants.contents + 256, &constants, sizeof(constants));
        }

        update_slot_residency(slot, color, depth, motion, output, ui, v);
        if (metal4) [(id<MTL4CommandBuffer>)command useResidencySet:slot.residency];

        id<MTLFence> fence = (__bridge id<MTLFence>)f.fence;
        slot.fence = fence;
        if (fence && fence.device != device) return reject("ANR: fence belongs to another device");

        __atomic_store_n((uint32_t *)slot.completion.contents, 0u, __ATOMIC_RELEASE);
        slot.busy = true;
        uint8_t hardFrame[204];
        Fsr4AnrFrame pair = f;
        pair.prevNearPlane = priming ? f.nearPlane : v.prevNear;
        pair.prevFarPlane = priming ? f.farPlane : v.prevFar;
        if (!directColor) {
            pair.colorOffsetX = pair.colorOffsetY = 0;
            pair.colorIsSrgbView = 0;
        }
        if (importDM) {
            pair.depthOffsetX = pair.depthOffsetY = 0;
            pair.motionOffsetX = pair.motionOffsetY = 0;
        }
        if (renderDm) fsr4_anr_render_dm_constants(&pair, hardFrame, !priming);
        else fsr4_anr_frame_constants(&pair, hardFrame, !priming);

        bool ok = !priming || v.runtime->reset_history(command, metal4, error);
        const unsigned phaseCount = priming ? 0 : (want3x ? 2 : 1);
        const double phases[] = {want3x ? 1.0 / 3.0 : 0.5, 2.0 / 3.0};
        id<MTLTexture> targets[] = {directTarget ? target : v.generated,
                                    directTarget ? slot.extraOutput : v.generated};
        anr::FrameExtras extras;
        extras.fence = fence;
        if (importDM) {
            extras.import = ^(id enc) {
                encode_helper(v, enc, metal4, importColor ? Helper::Import : Helper::ImportDM, color, depth, motion, target);
            };
        }
        if (v.sceneCut || precomposited) {
            extras.beforePair = ^(id enc, id<MTLBuffer> gpuFrame) {
                auto run = [&](Helper pass) {
                    encode_helper(v, enc, metal4, pass, color, depth, motion, target, ui, gpuFrame);
                };
                if (precomposited) {
                    run(Helper::Match);
                    helper_barrier(enc, metal4);
                    // Luma and Fit read votes independently and write disjoint buffers.
                    if (v.sceneCut) run(Helper::Luma);
                    run(Helper::Fit);
                    helper_barrier(enc, metal4);
                    if (v.sceneCut) {
                        run(Helper::Decide);
                        helper_barrier(enc, metal4);
                    }
                    if (v.pipelines[(unsigned)Helper::HistoryConvert]) {
                        run(Helper::HistoryConvert);
                    } else {
                        run(Helper::ConvertHudless);
                        run(Helper::History);
                    }
                } else if (v.sceneCut) {
                    run(Helper::Luma);
                    helper_barrier(enc, metal4);
                    run(Helper::Decide);
                }
            };
        }
        if (directCutExport) {
            extras.exportPhase = ^(id enc, unsigned phase) {
                encode_helper(v, enc, metal4, phase ? Helper::CutCopyExtra : Helper::CutCopy, color, depth, motion,
                              phase ? slot.extraOutput : target, ui);
            };
        } else if (!directExport) {
            extras.exportPhase = ^(id enc, unsigned phase) {
                encode_helper(v, enc, metal4, phase ? Helper::Extra : Helper::Export, color, depth, motion,
                              phase ? slot.extraOutput : target, ui);
            };
        }
        void (^retireSlot)(id) = ^(id enc) { encode_helper(v, enc, true, Helper::Retire, nil, nil, nil, nil); };
        // The draw below still reads this slot, so it retires after the draw.
        if (metal4 && !drawsOutput) extras.retire = retireSlot;
        if (ok) {
            id<MTLTexture> pairColor = directColor ? color : v.color;
            id<MTLTexture> pairDepth = importDM ? v.depth : depth;
            id<MTLTexture> pairMotion = importDM ? v.motion : motion;
            ok = metal4
                ? v.runtime->encode_frame(command, pairColor, pairDepth, pairMotion, hardFrame, sizeof hardFrame,
                                          phases, targets, phaseCount, error, extras)
                : v.runtime->encode_frame_classic(command, pairColor, pairDepth, pairMotion, hardFrame, sizeof hardFrame,
                                                  phases, targets, phaseCount, error, extras);
        }
        if (ok && drawsOutput) {
            ok = draw_output(v, command, metal4, output, f.outputOffsetX, f.outputOffsetY, fence);
            if (!ok) error = "ANR: output draw encoder unavailable";
        }
        const bool encodedExtra = ok && phaseCount == 2;
        if (metal4 && (!ok || drawsOutput)) {
            // A partial or drawn frame still owns its slot until its last submitted work retires.
            auto enc = [(id<MTL4CommandBuffer>)command computeCommandEncoder];
            if (!enc) {
                v.failed = true;
                return reject("ANR: completion encoder unavailable; resources retained");
            }
            [enc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            retireSlot(enc);
            [enc endEncoding];
        } else if (!metal4) {
            const auto retained = view;
            const unsigned index = v.activeSlot;
            [(id<MTLCommandBuffer>)command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                __atomic_store_n((uint32_t *)retained->slots[index].completion.contents,
                                 done.status == MTLCommandBufferStatusCompleted ? 1u : 2u,
                                 __ATOMIC_RELEASE);
            }];
        }

        if (!ok) {
            v.history = false;
            return reject(error.empty() ? "ANR: FG encode failed; keeping MetalFX" : error.c_str());
        }

        v.history = true;
        v.prevNear = f.nearPlane;
        v.prevFar = f.farPlane;
        v.prevReversed = bool(f.depthReversed);
        v.uiHistoryValid = precomposited;
        v.lumaParity ^= 1u;
        slot.cutPending = v.sceneCut;
        v.swapPending = true;

        if (encodedExtra) {
            const uint64_t ticket = state.nextExtraTicket++;
            slot.extraInUse = true;
            slot.extraTicket = ticket;
            state.inFlightExtraTickets[ticket] = {view, v.activeSlot};
            while (v.pendingExtras.size() >= kFrameSlots - 1u) {
                drop_extra_locked(state, v);
            }
            v.pendingExtras.push_back({ticket, slot.extraOutput, output.gpuResourceID._impl, arrival, displayTimes, now});
        }

        if (priming) {
            ++status.primed;
            status.active = 0;
            g_anr3xActive.store(0, std::memory_order_release);
            snprintf(status.reason, sizeof status.reason, "ANR: history primed; MetalFX presents first/reset frame");
            publish();
            return 2;
        }

        status.active = 1;
        g_anr3xActive.store((want3x && encodedExtra) ? 1 : 0, std::memory_order_release);
        if (selMode == 2 && !isV2) {
            snprintf(status.reason, sizeof status.reason, "ANR V.B14 runtime only supports 2x; prepare V.B20 for 3x");
        } else {
            status.reason[0] = 0;
        }
        ++status.generated;
        if (status.uiMode == FSR4_ANR_UI_PRECOMPOSITED) ++status.uiComposited;
        else if (status.uiMode == FSR4_ANR_UI_OVERLAY) ++status.uiOverlay;
        publish();
        return 1;
    }
}

// A layer can present through a different command buffer from the one
// used for interpolation. Keep both halves of a cycle with the same view.
static int consume_present_locked(LiveState &state, const std::shared_ptr<View> &view, Fsr4AnrPresent *out) {
    auto &entry = view->pendingExtras.front();
    if (entry.waitingReal) {
        if (out) {
            out->ticket = entry.ticket;
            out->displayTime = entry.displayTimes[2];
        }
        view->pendingExtras.pop_front();
        return 2;
    }
    if (!out) return 0;
    out->extraTexture = (__bridge_retained void *)entry.texture;
    out->ticket = entry.ticket;
    out->displayTime = entry.displayTimes[0];
    out->extraDisplayTime = entry.displayTimes[1];
    // Cycles whose callbacks never came must not accumulate.
    while (state.shownCycles.size() >= kFrameSlots) state.shownCycles.pop_front();
    state.shownCycles.push_back({entry.ticket, view, entry.arrival, entry.displayTimes, {}});
    entry.texture = nil;
    entry.waitingReal = true;
    return 1;
}

int fsr4_anr_on_present_event(void *device, Fsr4AnrPresent *out) {
    if (out) *out = {};
    if (fsr4_anr_selected_mode() != 2) return 0;

    // Offscreen tests and replay tools have no layer. Preserve device FIFO.
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto now = std::chrono::steady_clock::now();
    std::shared_ptr<View> oldest;
    for (auto &[key, view] : state.views) {
        if (!view || (device && key.first != (uintptr_t)device)) continue;
        prune_stale_extras_locked(state, *view, now);
        if (view->pendingExtras.empty()) continue;
        if (!oldest || view->pendingExtras.front().ticket < oldest->pendingExtras.front().ticket) {
            oldest = view;
        }
    }
    return oldest ? consume_present_locked(state, oldest, out) : 0;
}

int fsr4_anr_on_drawable_present(void *layerPtr, void *texturePtr, int metal4, Fsr4AnrPresent *out) {
    if (out) *out = {};
    if (!layerPtr || !texturePtr || !out || fsr4_anr_selected_mode() != 2) return 0;

    id layer = (__bridge id)layerPtr;
    id<MTLTexture> texture = (__bridge id<MTLTexture>)texturePtr;
    const auto device = (uintptr_t)(__bridge void *)texture.device;
    const auto width = texture.width;
    const auto height = texture.height;
    const uint64_t textureId = texture.gpuResourceID._impl;

    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto now = std::chrono::steady_clock::now();
    const bool layerInUse = objc_getAssociatedObject(layer, &kPacedLayer) != nil;
    View *candidate = nullptr;
    bool ambiguous = false;
    for (auto &[key, view] : state.views) {
        if (!view || key.first != device || view->presentMetal4 != bool(metal4)) continue;
        id bound = view->presentLayer;
        if ((layerInUse || bound) && bound != layer) continue;
        if (view->width != width || view->height != height) continue;
        prune_stale_extras_locked(state, *view, now);
        if (bound) {
            if (view->pendingExtras.empty()) return 0;
            view->lastPresent = now;
            return consume_present_locked(state, view, out);
        }
        if (view->pendingExtras.empty() || view->pendingExtras.front().waitingReal) continue;
        auto &entry = view->pendingExtras.front();
        if (textureId && textureId == entry.outputId) {
            bind_layer_locked(*view, layer, now);
            return consume_present_locked(state, view, out);
        }
        if (candidate) ambiguous = true;
        candidate = view.get();
    }

    // D3DMetal may copy the FG output into a separate drawable. Observe one
    // normal pair before injecting anything into an unverified window.
    if (!candidate || ambiguous) return 0;
    auto &entry = candidate->pendingExtras.front();
    if (entry.candidateLayer == layer || entry.previousCandidate == layer) {
        bind_layer_locked(*candidate, layer, now);
        drop_extra_locked(state, *candidate);
    } else {
        // Allow one unrelated, same-size present between the two game presents.
        entry.previousCandidate = entry.candidateLayer;
        entry.candidateLayer = layer;
    }
    return 0;
}

int fsr4_anr_is_3x_layer(void *layer) {
    if (!layer || fsr4_anr_selected_mode() != 2) return 0;
    return objc_getAssociatedObject((__bridge id)layer, &kPacedLayer) != nil;
}

void fsr4_anr_release_extra_ticket(uint64_t ticket, int presented) {
    if (!ticket) return;
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    release_slot_ticket_locked(state, ticket);
    if (presented) {
        ++state.status.generatedExtra3x;
        publish();
    }
}

void fsr4_anr_report_ready(uint64_t ticket, double finishedTime) {
    if (!ticket) return;
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const auto &cycle : state.shownCycles) {
        if (cycle.ticket != ticket) continue;
        if (auto view = cycle.view.lock()) view->pacer.ready(cycle.arrival, finishedTime);
        return;
    }
}

void fsr4_anr_report_displayed(uint64_t ticket, int phase, double displayedTime) {
    if (!ticket || phase < 0 || phase >= (int)anr::PresentPacer::kFrames) return;
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto cycle = std::find_if(state.shownCycles.begin(), state.shownCycles.end(),
                                    [&](const ShownCycle &c) { return c.ticket == ticket; });
    if (cycle == state.shownCycles.end()) return;
    cycle->shown[phase] = displayedTime;
    if (++cycle->reported < anr::PresentPacer::kFrames) return;
    record_display_error(state, *cycle);
    state.shownCycles.erase(cycle);
}

void fsr4_anr_invalidate_owner(void *device, void *owner) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.views.find(key(device, owner));
    if (it != state.views.end() && it->second) {
        it->second->history = false;
        reset_presentation_locked(state, *it->second);
    }
}

void fsr4_anr_release_owner(void *device, void *owner) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.views.find(key(device, owner));
    if (it != state.views.end()) {
        if (it->second) reset_presentation_locked(state, *it->second);
        if (it->second && !it->second->finished()) state.retired.push_back(it->second);
        else if (it->second) harvest_cuts(*it->second);
        state.views.erase(it);
    }
    state.failures.erase(key(device, owner));
    collect();
}

extern "C" void fsr4_anr_mode_changed(int mode) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto &status = state.status;
    const bool wasAnr = status.selectedAnr != 0;
    const bool wantAnr = mode != 0;
    state.selectedMode = mode;
    status.selectedAnr = wantAnr ? 1 : 0;
    status.multiplier = mode == 2 ? 3u : (mode == 1 ? 2u : 1u);
    for (auto &entry : state.views) {
        if (entry.second) reset_presentation_locked(state, *entry.second);
    }

    if (mode != 2) g_anr3xActive.store(0, std::memory_order_release);
    // Switching live between ANR 2x and ANR 3x keeps V.B20 views/pipelines warm (zero hitch).
    if (wasAnr != wantAnr) {
        status.active = 0;
        for (auto &entry : state.views) {
            if (entry.second && !entry.second->finished()) state.retired.push_back(entry.second);
            else if (entry.second) harvest_cuts(*entry.second);
        }
        state.views.clear();
        state.failures.clear();
    }
    collect();
    snprintf(status.reason, sizeof status.reason, "%s",
             mode == 2 ? "ANR 3x selected; waiting for an accepted frame"
                       : mode == 1 ? "ANR 2x selected; waiting for an accepted frame"
                                   : "MetalFX selected; original native encode");
    state.lastPublish = {};
    publish(true);
}

void fsr4_anr_publish_passthrough(void) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    collect();
    state.selectedMode = 0;
    state.status.selectedAnr = 0;
    state.status.multiplier = 1u;
    state.status.active = 0;
    g_anr3xActive.store(0, std::memory_order_release);
    snprintf(state.status.reason, sizeof state.status.reason, "MetalFX selected; original native encode");
    publish(true);
}

extern "C" int fsr4_anr_is_3x_active(void) {
    return g_anr3xActive.load(std::memory_order_acquire);
}

void fsr4_anr_set_inactive(const char *why) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.selectedMode = fsr4_anr_selected_mode();
    reject(why ? why : "ANR inactive");
}

void fsr4_anr_get_status(Fsr4AnrStatus *out) {
    if (!out) return;
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    for (auto &entry : state.views) if (entry.second) read_ui_stats(*entry.second);
    *out = state.status;
}

uint64_t fsr4_anr_scene_cuts(void) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const auto &entry : state.views) if (entry.second) harvest_cuts(*entry.second);
    collect();
    return state.sceneCuts;
}

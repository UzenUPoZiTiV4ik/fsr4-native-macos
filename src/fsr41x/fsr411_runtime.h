// SPDX-License-Identifier: MIT
// Shared implementation for the standalone runner and MetalFX live bridge.
// Compile Objective-C++ users with ARC. encode() never commits the caller's
// command buffer. One View is one ordered temporal stream / MetalFX scaler.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "fsr4_input.h"
#include "fsr4_log.h"
#include "fsr411_model.h"
#include "fsr411_mpp_policy.h"
#include "fsr411_simd_weights.h"
#include "fsr411_scratch_layout.h"
#include "fsr412_neural_tile.h"
#include "fsr41x_reduced_grid.h"

namespace fsr411 {

inline constexpr unsigned kLiteNewLookRevision = 2u;

// newLook frame reuse mirrors the release PRE's bit comparisons, including
// negative zero and the exact cutoff (two float32 steps below -1/6).
inline bool new_look_should_skip(int tier, const Fsr4InputPrepared &p) {
    if ((tier != 1080 && tier != 2160) || p.reset) return false;
    uint32_t x = 0, y = 0;
    std::memcpy(&x, &p.jitter[0], sizeof(x));
    std::memcpy(&y, &p.jitter[1], sizeof(y));
    const bool negativeX = (x >> 31) && (x & 0x7fffffffu);
    const bool belowCutoff = (y >> 31) && (y & 0x7fffffffu) > 1042983597u;
    return negativeX && (uint64_t(p.rw) * 2 >= p.alignedUW || !belowCutoff);
}

// Simd: Apple7+ (M1–M4) simdgroup half matrices with exact float accumulation;
// byte-identical to Scalar. Auto: Native on Apple10, else Simd, else Scalar.
enum class Backend { Auto, Reference, Native, Scalar, Simd };
// Integer network implementation chosen for one session.
enum class Kernels { Reference, Scalar, Simd, Mpp };
inline const char *kernels_label(Kernels k) {
    return k==Kernels::Mpp?"int8-mpp":k==Kernels::Simd?"int8-simd":k==Kernels::Scalar?"int8-scalar":"int8-reference";
}
// Exact: original coefficients, IEEE PRE/POST math, inference every frame.
// ExactFast: Exact's network with reciprocal division and fast exp/log in
// PRE/POST. Lossy: folded coefficients, half-up rounding and inference reuse.
// Lossy2: six layers retrained in upstream dll-2026-10-29.
// Int8LiteLossy: the independently adapted, retrained three-stage Lite model.
enum class Profile { Exact, Lossy, ExactFast, Lossy2, Int8Lite, Int8LiteLossy };
inline bool profile_is_lossy(Profile p) { return p==Profile::Lossy || p==Profile::Lossy2 || p==Profile::Int8LiteLossy; }
inline const char *profile_name(Profile p) {
    return p==Profile::Int8LiteLossy?"int8-lite-lossy":p==Profile::Int8Lite?"int8-lite":p==Profile::Lossy?"lossy":p==Profile::Lossy2?"lossy2":p==Profile::ExactFast?"exact-fast":"exact";
}
inline bool parse_profile(const std::string &name, Profile &p) {
    if(name=="exact") p=Profile::Exact;
    else if(name=="exact-fast") p=Profile::ExactFast;
    else if(name=="lossy") p=Profile::Lossy;
    else if(name=="lossy2") p=Profile::Lossy2;
    else return false;
    return true;
}
// Live settings encoding (panel.conf, fsr4_live_get_profile): 0/1 keep their
// original meaning so older settings files still load.
inline Profile profile_from_int(int v) { return v==1?Profile::Lossy:v==2?Profile::ExactFast:v==4?Profile::Lossy2:Profile::Exact; }
// Synchronous, opt-in CLI instrumentation. A profiler may replace the classic
// compute encoder to attach stage-boundary counters. Ordinary/live encodes do
// not install one, retain their single encoder, and record no counter samples.
struct StageProfiler {
    virtual ~StageProfiler() = default;
    virtual void begin_stage(id __strong &encoder, const std::string &name) = 0;
    virtual void end_stage(id encoder) = 0;
};
struct FrameSnapshot {
    Fsr4InputDesc input = {};
    Fsr4InputPrepared prepared = {};
    // Logical input/output regions, with source format values preserved.
    // A fresh snapshot belongs to one encode; its completion token never resets.
    id<MTLTexture> color = nil, depth = nil, motion = nil, output = nil;
    id<MTLBuffer> completion = nil;
    bool ready() const {
        return completion && __atomic_load_n((uint32_t *)completion.contents, __ATOMIC_ACQUIRE) == 1u;
    }
};
struct Options {
    // The 4.1.2 adapter selects its own imported graph and cache namespace.
    // Input conversion, resource lifetime and encoder synchronization are shared.
    bool modelLite = false;
    fsr41x_rg::Config reducedGrid = {};
    Backend backend = Backend::Auto;
    Profile profile = Profile::Lossy;
    int tier = 0, colorspace = 0, optimize = 1;
    bool rcas = false, allowCompile = true, ultraPerformance = false;
    // FSR 4.1.2 only: widen POST's current-frame filter where history is rejected.
    bool pixelFix = false;
    // Lower bound of the widening, 0..1 (1 = off); POST reads it from `pad`.
    float pixelFixFloor = 0.6f;
    // Experimental Lite Lossy visual rules; separate from legacy temporalQuality.
    bool newLook = false;
    int temporalQuality = 0;
    // Lite Lossy only. Zero alternates whole frames; nonzero updates half the
    // square tiles per frame with a convolution halo and ping-pong parameters.
    unsigned neuralTileSize = 0;
    // Tests only: Exact Fast/Lossy PRE/POST with ordered arithmetic, so their
    // optimized graph can be compared bit for bit with the imported HLSL.
    bool strictMath = false;
    float sharpness = 0;
    // Diagnostic snapshots are GPU copies at a precise graph boundary.
    // They are not enabled by the live bridge or ordinary benchmarking.
    std::vector<std::string> captureStages;
    // Optional immutable CPU-readable frame. No allocation or dispatch when null.
    std::shared_ptr<FrameSnapshot> snapshot;
    StageProfiler *stageProfiler = nullptr; // caller owns it until encode returns
};
struct Frame {
    id<MTLTexture> color = nil, depth = nil, motion = nil, output = nil, exposure = nil;
    Fsr4InputDesc input = {};
};

struct FrameConstants {
    float inv_size[2], scale[2], inv_scale[2], jitter[2], mv_scale[2];
    float tex_size[2], max_renderSize[2], jitterCancellation[2];
    uint32_t width, height, reset, width_lr;
    uint32_t height_lr; float preExposure, previousPreExposure; uint32_t rcas;
    float sharpness, pad;
    uint32_t outputOrigin[2], outputExtent[2];
};
struct SpdConstants {
    uint32_t mips, groups, offset[2];
    float invInputSize[2], preExposure, padding;
    uint32_t validSize[2]; // 4.1.1 reimplementation's viewport extension
};
struct RcasConstants { uint32_t config[4]; float preExposure; uint32_t pad[3]; };
struct LossyConstants { uint32_t skip, blockWidth, blockHeight, reserved; };
struct QualityConstants { uint32_t flags, historyValid, cellWidth, cellHeight; };
struct LiteLossyConstants { uint32_t flags, tileSize, phase, reserved; };
using NeuralTileConstants = fsr412_tiling::Control;
struct RegionConstants { uint32_t source[4], destination[4]; };
struct TensorSizes { uint32_t v[17][4]; };
static_assert(offsetof(FrameConstants, outputOrigin) == 104 && sizeof(FrameConstants) == 120 && sizeof(SpdConstants) == 40,
              "FSR 4.1.1 frame constant ABI");
static_assert(sizeof(TensorSizes) == 272 && sizeof(RcasConstants) == 32,
              "FSR 4.1.1 tensor/RCAS ABI");

inline uint32_t ceil_div(uint32_t x, uint32_t y) { return (x + y - 1u) / y; }
inline NSString *ns(const std::string &x) { return [NSString stringWithUTF8String:x.c_str()]; }
inline std::string utf8(NSString *x) { return x ? std::string(x.UTF8String) : std::string(); }
inline std::string metal_error(NSError *error) { return error ? utf8(error.localizedDescription) : "Metal allocation failed"; }
inline std::string sha256_bytes(const void *bytes,size_t length) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes,CC_LONG(length),digest);
    const char *hex="0123456789abcdef";std::string result;result.reserve(64);
    for(unsigned char byte:digest) {result+=hex[byte>>4];result+=hex[byte&15];}
    return result;
}
// The compiler publishes bindings.json after each stage. Its presence alone
// does not mean an interrupted or --only build is ready for --no-compile.
// This checks completeness only; layout/key/order validation stays in the
// loader so a complete but incompatible alias bundle is still rejected.
inline bool shader_bundle_files_ready(const std::string &directory) {
    NSString *dir=ns(directory);
    NSData *data=[NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"bindings.json"]];
    id manifest=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]:nil;
    if(![manifest isKindOfClass:[NSDictionary class]]) return false;
    NSDictionary *entries=manifest[@"kernels"];
    if(![entries isKindOfClass:[NSDictionary class]]) return false;
    for(unsigned index=0;index<27;++index) {
        const std::string name=index==0?"pre":index==26?"post":
            std::string(index&1?"pad":"pass")+std::to_string(index/2);
        if(![entries[ns(name)] isKindOfClass:[NSDictionary class]]) return false;
    }
    if(!entries[@"ae"] || !entries[@"rcas"]) return false;
    for(NSString *flag in @[@"auto_exposure_dispatches",@"separate_reuse_pre"])
        if(manifest[flag] && ![manifest[flag] isKindOfClass:[NSNumber class]]) return false;
    if([manifest[@"auto_exposure_dispatches"] unsignedIntValue]==2 && !entries[@"ae_finalize"]) return false;
    if([manifest[@"separate_reuse_pre"] boolValue] && !entries[@"pre_reuse"]) return false;
    NSFileManager *files=[NSFileManager defaultManager];
    auto readyFile=[&](id name) {
        if(![name isKindOfClass:[NSString class]] || ![name length]) return false;
        NSString *path=[[dir stringByAppendingPathComponent:name] stringByResolvingSymlinksInPath];
        NSDictionary *attributes=[files attributesOfItemAtPath:path error:nil];
        return [attributes[NSFileType] isEqual:NSFileTypeRegular] &&
            [attributes[NSFileSize] unsignedLongLongValue]>0 && [files isReadableFileAtPath:path];
    };
    // Requiring generated pass files permits fallback when a native pass is
    // absent. POST MPP has its own fallback to the required standard POST.
    for(NSString *name in entries) {
        if ([name isEqualToString:@"post_mpp"]) continue;
        NSDictionary *entry=entries[name];
        if(![entry isKindOfClass:[NSDictionary class]] || !readyFile(entry[@"library"]) ||
           ![entry[@"entry"] isKindOfClass:[NSString class]] || ![entry[@"entry"] length]) return false;
        NSArray *wg=entry[@"wgsize"];
        if(![wg isKindOfClass:[NSArray class]] || wg.count!=3) return false;
        for(id size in wg) if(![size isKindOfClass:[NSNumber class]] || [size longLongValue]<=0) return false;
        bool needsTables=false;
        for(NSString *kind in @[@"buffers",@"textures",@"samplers"]) {
            NSArray *bindings=entry[kind];
            if(![bindings isKindOfClass:[NSArray class]]) return false;
            for(NSArray *binding in bindings) {
                if(![binding isKindOfClass:[NSArray class]] || binding.count!=2 ||
                   ![binding[0] isKindOfClass:[NSNumber class]] || [binding[0] longLongValue]<0 ||
                   ![binding[1] isKindOfClass:[NSString class]]) return false;
                needsTables |= [kind isEqual:@"buffers"] && [binding[1] isEqual:@"Fsr411Tables"];
            }
        }
        if((needsTables || entry[@"literal_tables"]) && !readyFile(entry[@"literal_tables"])) return false;
    }
    return true;
}
inline TensorSizes tensor_sizes(uint32_t w, uint32_t h) {
    // Provider tensor constants are indexed by graph edges, not by passes.
    constexpr unsigned shifts[17] = {1,0,1,1,2,2,2,3,3,3,2,2,1,1,0,0,0};
    TensorSizes result = {};
    // RG's virtual output is even, but its deeper levels can have a partial cell.
    for (int i = 0; i < 17; ++i) {
        result.v[i][0] = ceil_div(w, 1u << shifts[i]);
        result.v[i][1] = ceil_div(h, 1u << shifts[i]);
    }
    return result;
}
inline int required_tier(uint32_t w, uint32_t h) {
    if (w <= 1920 && h <= 1080) return 1080;
    if (w <= 3840 && h <= 2160) return 2160;
    if (w <= 7680 && h <= 4320) return 4320;
    return 0;
}
inline int pass_shift(int pass) {
    if (pass <= 2 || pass == 12) return 1;
    if (pass >= 6 && pass <= 9) return 3;
    return 2;
}
inline int pad_shift(int pad) {
    if (pad <= 2 || pad >= 11) return 1;
    if (pad >= 6 && pad <= 8) return 3;
    return 2;
}
inline uint32_t padding_groups(int tier, int pad, uint32_t uw, uint32_t uh) {
    const int shift = pad_shift(pad);
    const uint32_t w = ceil_div(uw, 1u << shift);
    const uint32_t h = ceil_div(uh, 1u << shift);
    const uint32_t maxW = uint32_t(tier * 16 / 9) >> shift, maxH = uint32_t(tier) >> shift;
    const uint32_t c = std::min(maxW + 1u - w, 5u), d = std::min(maxH + 1u - h, 1u);
    const uint32_t f = w + 1u + c;
    return ceil_div(f + h + h * c + f * d, 32);
}

// Manifest resource names are resolved once when a session is loaded. The
// dispatch loop then switches on these small integer kinds instead of
// comparing strings for every buffer and texture of every pass.
enum class KernelTextureBinding : uint8_t {
    Unknown, InputColor, PreparedColor, Depth, Motion, InputExposure, AutoExposure,
    SpdAtomicTexture, Luma, Recurrent, History, Reprojected, MlsrOutput, RcasInput, RcasOutput,
};
enum class KernelBufferBinding : uint8_t {
    Unknown, Scratch, LiteralTables, LossyConstants, LossyMotion, LossyPlane,
    QualityConstants, QualityPrevious, QualityCurrent, LiteLossyConstants, LiteLossyMotion,
    LiteLossyPrevious, LiteLossyCurrent, Initializer, FrameConstants, TensorConstants,
    SpdConstants, RcasConstants, SpdAtomicBuffer,
};
struct KernelTexture {
    NSUInteger index = 0;
    KernelTextureBinding kind = KernelTextureBinding::Unknown;
};
struct KernelBuffer {
    NSUInteger index = 0;
    KernelBufferBinding kind = KernelBufferBinding::Unknown;
};
struct Kernel {
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> literalTables = nil;
    MTLSize threads = MTLSizeMake(1, 1, 1);
    std::vector<KernelBuffer> buffers;
    std::vector<KernelTexture> textures;
    std::vector<NSUInteger> samplers;
    int tensorSlot = -1;
    unsigned tileX = 1, tileY = 1;
};
struct NativePass {
    id<MTLComputePipelineState> pso = nil;
    PassParams parameters = {};
    unsigned inputSlot = 0, outputSlot = 0, skipSlot = 0;
    unsigned tileX = 1, tileY = 1, threads = 128, offset = 0;
    bool inputDispatch = false, hasSkip = false;
    bool fusedDs16 = false;
    bool winograd = false;
    uint32_t fp32Epilogues = 0;
};
struct Session {
    std::string key;
    int tier = 0;
    uint32_t postPixelsPerGroup = 32;
    uint32_t mppFeatures = 0, mppFastPasses = 0;
    uint32_t preTileSide = 0;    // Optional FSR 4.1.2 PRE variants; 0 for older bundles.
    // FSR 4.1.2: tile side of the optional tiled POST ("post_tile"), 0 if absent.
    uint32_t postTileSide = 0;
    bool splitAutoExposure = false;
    bool modelLite = false;
    size_t scratchBytes = 0;
    bool preparedColor = false;
    bool directColorTiles = false;
    bool wideColorTiles = false;
    bool temporalQuality = false, retrainedWeights = false;
    unsigned neuralTileSize = 0, liteCacheBytesPerPixel = 0;
    bool ultraPerformance = false, externalPostCnb = false;
    bool postCnbAlias = false;
    PostCnbScratchLayout scratchLayout = {};
    Profile profile = Profile::Exact;
    // halfWeights: Simd only, nativeWeights widened element-wise to half.
    id<MTLBuffer> initializer = nil, nativeWeights = nil, halfWeights = nil, winogradWeights = nil;
    std::map<std::string, Kernel> kernels;
    std::map<int, NativePass> native;
    std::map<std::string,std::vector<int>> nativeSequence;
    std::vector<std::string> order;
    bool nativeBordersUnused = false;
    id<MTLLibrary> mppLibrary = nil;
    // Last CNB and Reduced Grid heads in one kernel, built on first use.
    id<MTLComputePipelineState> rgCnbHeads = nil;
    bool rgCnbHeadsAttempted = false;
};

struct FrameSlot {
    static constexpr size_t kSize = 32768, kDone = kSize - 4;
    id<MTLBuffer> constants = nil;
    std::unordered_map<std::string,id<MTL4ArgumentTable>> tables;
    // Native pass ids are stable small integers (currently 1..13). Keeping
    // their argument tables here avoids a string construction and hash lookup
    // in every dispatch.
    id<MTL4ArgumentTable> nativeTables[16] = {};
    std::vector<id<MTLAllocation>> resources;
    // Strong pointer identities: an address can't be recycled between frames.
    std::vector<id<MTLAllocation>> residencyKey;
    id<MTLResidencySet> residency = nil;
    std::shared_ptr<FrameSnapshot> snapshot;
    StageProfiler *stageProfiler = nullptr;
    bool busy = false;
    bool retired() const {
        return !busy || (constants && __atomic_load_n(
            (uint32_t *)((uint8_t *)constants.contents + kDone), __ATOMIC_ACQUIRE) == 1);
    }
};

struct View {
    Fsr4InputHistory inputHistory = {};
    Fsr4InputPrepared prepared = {};
    std::string variantKey, backendLabel;
    uint32_t mppFeatures = 0, mppFastPasses = 0;
    bool postCnbAlias = false;
    PostCnbScratchLayout scratchLayout = {};
    id<MTLTexture> history = nil, reprojected = nil, recurrent = nil, autoExposure = nil;
    id<MTLBuffer> scratch = nil, spdAtomic = nil;
    id<MTLBuffer> lossyMotion = nil, lossyPlane = nil;
    id<MTLBuffer> qualityPrevious = nil, qualityCurrent = nil;
    id<MTLBuffer> litePrevious = nil, liteCurrent = nil;
    id<MTLTexture> spdAtomicTexture = nil, luma = nil;
    id<MTLTexture> colorCopy = nil, depthCopy = nil, motionCopy = nil, outputCopy = nil, rcasTemp = nil;
    id<MTLTexture> preparedColor = nil;
    id<MTLTexture> rgHeads = nil, rgPreReproj = nil, rgPreparedColor = nil, rgMotionRender = nil;
    id<MTLTexture> rgRecurrent[2] = {nil, nil};
    uint32_t rgIW = 0, rgIH = 0, rgParity = 0;
    uint32_t rgFramesSinceReset = 0, rgPrevRW = 0, rgPrevRH = 0;
    bool rgActive = false, rgFastHistory = false, rgNativeAA = false, rgCoarsenedAbove4K = false;
    uint32_t rgSkipRuleMask = 0;
    uint64_t rgFullFrames = 0, rgSkippedFrames = 0, rgFallbackFrames = 0;
    std::map<std::string, id<MTLBuffer>> captures;
    std::vector<std::unique_ptr<FrameSlot>> slots;
    uint32_t width = 0, height = 0;
    uint64_t encodes = 0;
    uint64_t neuralRuns = 0, reusedFrames = 0, partialFrames = 0;
    bool cacheValid = false, skippedInference = false, partialInference = false;
    bool qualityValid = false, retrainedWeights = false;
    bool zeroScratch = true, zeroTargets = true;
    bool exposureIsOne = false; // both texels, not just this frame's input
    bool usedMetal4Intermediates = false;
    void invalidate() {
        fsr4_input_invalidate(&inputHistory);
        cacheValid = false;
        qualityValid = false;
        partialInference = false;
        exposureIsOne = false;
        rgFramesSinceReset = 0;
        rgActive = false;
        rgFastHistory = false;
        rgNativeAA = false;
        rgCoarsenedAbove4K = false;
        rgSkipRuleMask = 0;
        rgPrevRW = rgPrevRH = 0;
    }
};

class Runtime {
public:
    Runtime(id<MTLDevice> dev, const std::string &root, const std::string &buildDir)
        : device_(dev), root_(root), buildDir_(buildDir),
          sourceBundle_([NSFileManager.defaultManager fileExistsAtPath:ns(buildDir+"/runtime-msl-v1")]),
          supportsApple10_(dev && [dev supportsFamily:static_cast<MTLGPUFamily>(1010)]) {}

    bool copy_output(id cb, View &lifetime, id<MTLTexture> source, Fsr4InputRect sourceRect,
                     id<MTLTexture> output, Fsr4InputRect outputRect, std::string &error) {
        if (!source || !output || sourceRect.width != outputRect.width || sourceRect.height != outputRect.height
            || sourceRect.x > source.width || sourceRect.y > source.height
            || sourceRect.width > source.width-sourceRect.x || sourceRect.height > source.height-sourceRect.y
            || outputRect.x > output.width || outputRect.y > output.height
            || outputRect.width > output.width-outputRect.x || outputRect.height > output.height-outputRect.y) {
            error="placeholder encode has no compatible completed FSR output"; return false;
        }
        if (source == output && sourceRect.x==outputRect.x && sourceRect.y==outputRect.y) return true;
        if (source == output) { error="overlapping placeholder output copy requires a separate texture";return false; }
        if (!ensure_helpers(error)) return false;
        auto slot=acquire_slot(lifetime,error); if(!slot) return false;
        slot->resources = {slot->constants,source,output};
        id enc=[cb computeCommandEncoder]; if(!enc) { error="caller command buffer already encoding"; return false; }
        bool m4=![enc respondsToSelector:@selector(setBuffer:offset:atIndex:)];
        if (!m4) clear_cached_residency(*slot);
        if (m4 && (!table(*slot,"copyOnly",error) || !table(*slot,"retire",error) || !bind_residency(*slot,cb,error))) {
            [enc endEncoding]; return false;
        }
        slot->busy=true;
        __atomic_store_n((uint32_t *)((uint8_t *)slot->constants.contents+FrameSlot::kDone),0u,__ATOMIC_RELEASE);
        @try {
            if(m4) queue_before(enc);
            copy(enc,m4,*slot,"copyOnly",source,output,sourceRect,outputRect.x,outputRect.y,8192,false);
            helper(enc,m4,*slot,"retire","fsr411_retire",{{slot->constants,FrameSlot::kDone}},{},MTLSizeMake(1,1,1),!m4);
            if(m4) queue_after(enc);
            [enc endEncoding]; return true;
        } @catch(NSException *exception) {
            @try { [enc endEncoding]; } @catch(NSException *) {}
            error=utf8(exception.reason); return false;
        }
    }

    bool encode(id commandBuffer, View &view, const Frame &frame, const Options &requested, std::string &error) {
        error.clear();
        auto fail = [&](const std::string &why) { error = why; view.invalidate(); return false; };
        if (!device_ || !commandBuffer) return fail("missing Metal device or command buffer");
        if (!validate_textures(frame, error)) return fail(error);
        if (requested.newLook && !requested.modelLite) return fail("new-look is supported only by FSR 4.1.2 Lite Lossy");
        if (requested.colorspace < 0 || requested.colorspace > 3 || !std::isfinite(requested.sharpness)
            || requested.sharpness < 0 || requested.sharpness > 1) return fail("invalid colour space or sharpness");
        Fsr4InputPrepared p = {};
        auto status = fsr4_input_prepare(&frame.input, &view.inputHistory, 0, &p);
        if (!fsr4_input_status_ok(status)) return fail(fsr4_input_status_reason(status));
        const auto rgGeom = fsr41x_rg::compute(p.rw, p.rh, p.uw, p.uh,
            requested.colorspace, requested.modelLite, requested.reducedGrid,
            p.lowResMV != 0, p.jitteredMV != 0);
        Options netOpts;
        if (requested.reducedGrid.enabled) {
            netOpts = requested;
            netOpts.profile = requested.modelLite ? Profile::Int8Lite : Profile::ExactFast;
            netOpts.newLook = false;
            netOpts.neuralTileSize = 0;
            netOpts.temporalQuality = 0;
            netOpts.pixelFix = false;
            if (rgGeom.active) {
                if (requested.backend == Backend::Reference)
                    return fail("reduced-grid needs native post_cnb; choose auto, i8mpp, simd or scalar");
                netOpts.tier = rgGeom.netTier;
                netOpts.ultraPerformance = rgGeom.ultraPerformance;
            }
        }
        // A distributed MSL bundle is read-only. Never spawn build tools in
        // the host game, even if a requested shader variant is missing.
        if (sourceBundle_) {
            if (!requested.reducedGrid.enabled) netOpts = requested;
            netOpts.allowCompile = false;
        }
        const Options &options = (sourceBundle_ || requested.reducedGrid.enabled) ? netOpts : requested;
        const uint32_t netWidth = rgGeom.active ? rgGeom.iw : p.alignedUW;
        const uint32_t netHeight = rgGeom.active ? rgGeom.ih : p.alignedUH;
        const int tier = options.tier ? options.tier : required_tier(netWidth, netHeight);
        if ((tier != 1080 && tier != 2160 && tier != 4320) || !required_tier(p.alignedUW, p.alignedUH)
            || netWidth > uint32_t(tier * 16 / 9) || netHeight > uint32_t(tier))
            return fail("output content exceeds FSR 4.1.1 tensor tier");
        const bool native = (options.backend==Backend::Auto || options.backend==Backend::Native) && native_capable();
        if (options.backend == Backend::Native && !native) return fail("native FSR 4.1.1 requires Apple GPU family 10 and macOS 26");
        if (options.backend == Backend::Simd && !simd_family()) return fail("simd FSR 4.1.1 requires Apple GPU family 7 (M1) or newer");
        Kernels kind = native ? Kernels::Mpp : options.backend==Backend::Reference ? Kernels::Reference
            : options.backend==Backend::Scalar ? Kernels::Scalar
            : (options.backend==Backend::Simd || (simd_family() && !simdFailed_)) ? Kernels::Simd : Kernels::Scalar;
        if (!ensure_helpers(error)) return fail(error);
        Fsr4InputPrepared pSession = p;
        if (rgGeom.active && !p.lowResMV) pSession.lowResMV = 1;
        Session *session = options.modelLite ? ensure_lite_session(tier,pSession,options,kind,error)
                                             : ensure_session(tier,pSession,options,kind,error);
        if (!session && kind==Kernels::Simd && options.backend==Backend::Auto) {
            // Missing shaders or other variant-specific failures do not prove
            // that SIMD is broken for every resolution on this device.
            fsr4_logf("FSR 4.1.1 simd backend unavailable (%s); using scalar", error.c_str());
            if (simdVerified_ == 0) simdFailed_ = true;
            kind = Kernels::Scalar; error.clear();
            session = options.modelLite ? ensure_lite_session(tier,pSession,options,kind,error)
                                        : ensure_session(tier,pSession,options,kind,error);
        }
        if (!session) return fail(error);
        const bool native_or_portable = kind != Kernels::Reference;
        std::string rgVariant;
        id<MTLBuffer> rgHeadsTable = nil;
        id<MTLComputePipelineState> rgHeadsPipeline = nil;
        bool rgMppHeads = false;
        if (rgGeom.active) {
            if (!session->native.count(13)) return fail("reduced-grid session lacks native post_cnb (pass 13)");
            if (!ensure_rg_library(error)) return fail(error);
            rgHeadsTable = ensure_rg_heads_table(options.modelLite, rgGeom.ultraPerformance, options.allowCompile, error);
            if (!rgHeadsTable) return fail(error);
            rgHeadsPipeline = rgHeadsPso_;
            rgMppHeads = kind==Kernels::Mpp && !rgGeom.ultraPerformance &&
                mpp_tuning_enabled() && ensure_rg_mpp_heads(rgHeadsTable, options.modelLite);
            if (rgMppHeads) {
                rgHeadsPipeline = rgHeadsMppPso_;
                rgHeadsTable = rgHeadsMppTable_[options.modelLite];
            }
            rgVariant = session->key + "_rg_" + std::to_string(rgGeom.iw) + "x" + std::to_string(rgGeom.ih)
                + (p.lowResMV ? "" : "_dmv")
                + (rgGeom.fastHistory ? "_h10" : "_h16");
        }
        const std::string &variantKey = rgGeom.active ? rgVariant : session->key;
        if (view.variantKey != variantKey || view.rgActive != rgGeom.active) {
            status = fsr4_input_prepare(&frame.input, &view.inputHistory, true, &p);
            if (!fsr4_input_status_ok(status)) return fail(fsr4_input_status_reason(status));
        }
        const bool metal4Buffer = [commandBuffer respondsToSelector:@selector(beginCommandBufferWithAllocator:)];
        const bool rcas = options.rcas && options.sharpness > 0;
        const bool needsOutputCopy = p.copyMask & FSR4_INPUT_COPY_OUTPUT;
        // Full POST samples input color while writing the destination. Preserve
        // the copy path when texture views or buffer-backed resources could alias.
        // Lite post_direct reads uncached color and cannot offset the output.
        const bool directOutput = !session->modelLite && needsOutputCopy && !rgGeom.active && !rcas &&
            session->kernels.count("post_direct") && frame.output.pixelFormat == MTLPixelFormatRGBA16Float &&
            frame.output != frame.color && !frame.output.parentTexture && !frame.color.parentTexture &&
            !frame.output.buffer;
        const bool copyOutput = needsOutputCopy && !directOutput;
        bool rgZeroTargets = false;
        // Decide once per frame. Either untiled stage and the linear RG
        // resolve can still need the shared prepared-color texture.
        const bool narrowColor = session->directColorTiles && !rgGeom.active &&
            lite_pre_tile_fits(*session, p) && lite_post_tile_fits(*session, p);
        // Native AA may receive the same image for input and output.
        // POST must not overwrite neighbouring groups' source texels.
        const auto separateColorTargets = [&] {
            if (rcas || copyOutput || (p.copyMask & FSR4_INPUT_COPY_COLOR)) return true;
            return frame.color != frame.output && !frame.color.parentTexture && !frame.output.parentTexture
                && !frame.color.buffer && !frame.output.buffer
                && (!frame.color.iosurface || frame.color.iosurface != frame.output.iosurface);
        };
        // The tiled RG resolve tonemaps each input texel once per 16x16 output
        // group, so Lite needs no FP32 prepared colour texture or pass.
        const bool rgInlineColor = rgGeom.active && !rgGeom.nonLinear && !rgGeom.usePreTonemapped
            && session->preparedColor && rg_inline_color_enabled(p.uw) && fsr41x_rg::color_tile_fits(p.rw, p.rh, p.uw, p.uh) && separateColorTargets();
        const bool rgPre = session->directColorTiles && rgGeom.active &&
            (rgGeom.usePreTonemapped || rgInlineColor) && session->kernels.count("pre_rg_direct");
        const bool wideColor = !narrowColor && session->wideColorTiles && !rgGeom.active
            && preTileEnabled_ && lite_post_tile_enabled()
            && p.rw <= p.alignedUW && p.rh <= p.alignedUH
            && std::abs(p.jitter[0]) <= 1.f && std::abs(p.jitter[1]) <= 1.f
            && separateColorTargets();
        const bool inlineColor = narrowColor || wideColor;
        const bool prepareColor = session->preparedColor && !inlineColor && !rgPre;
        if (!ensure_targets(view, *session, p, frame, options, prepareColor, rgGeom, rgPre, rgZeroTargets,
                            metal4Buffer, copyOutput, error)) return fail(error);
        if (options.snapshot && !prepare_snapshot(*options.snapshot, frame, p, error)) return fail(error);
        FrameSlot *slot = acquire_slot(view, error);
        if (!slot) return fail(error);
        slot->snapshot = options.snapshot;
        slot->stageProfiler = options.stageProfiler;
        const bool lossy = profile_is_lossy(options.profile);
        const bool liteLossy = options.modelLite && options.profile==Profile::Int8LiteLossy;
        const bool exposureStable = p.previousPreExposure>0.f && p.preExposure>=p.previousPreExposure*.8f
            && p.preExposure<=p.previousPreExposure*1.25f;
        const uint32_t rgAge = p.reset ? 0u : view.rgFramesSinceReset;
        const bool rgSkip = fsr41x_rg::should_skip(options.reducedGrid, rgGeom, p.reset, p.rw, p.rh,
            view.rgPrevRW, view.rgPrevRH, p.uw, p.uh, rgAge, exposureStable);
        const bool reusable = view.cacheValid && !p.reset && (!liteLossy || session->liteCacheBytesPerPixel!=0u)
            && (!(liteLossy || session->temporalQuality) || exposureStable);
        // The supplied vectors describe one frame of motion. Never apply
        // them directly to a cache older than one frame. Tiled Lite Lossy
        // reprojects and replaces its complete parameter cache every frame.
        const bool partial = liteLossy && session->neuralTileSize && reusable
            && p.alignedUW<=3840u && p.alignedUH<=2160u;
        const bool skip = lossy && !partial && !session->neuralTileSize && reusable && !view.skippedInference
            && p.jitter[0]<0.f && (liteLossy || (uint64_t(p.rw)*2u>=p.alignedUW && !options.ultraPerformance))
            && (!liteLossy || (p.alignedUW<=3840u && p.alignedUH<=2160u))
            && (!options.newLook || new_look_should_skip(tier,p));
        Fsr4InputPrepared pNet = p;
        id<MTLComputePipelineState> rgFinal = nil, rgWarp = nil;
        uint32_t rgSkipRuleMask = 0;
        const bool rgColorTile = rgInlineColor || options.reducedGrid.useColorTile;
        if (rgGeom.active) {
            pNet.alignedUW = rgGeom.iw;
            pNet.alignedUH = rgGeom.ih;
            rgSkipRuleMask = fsr41x_rg::resolve_skip_rule_mask(options.reducedGrid.skipRules, !supportsApple10_);
            const bool rgSkipParticle = rgSkip && (rgSkipRuleMask & fsr41x_rg::kSkipRuleParticle) != 0u;
            const bool rgFinalPreTonemapped = !rgInlineColor && (rgGeom.usePreTonemapped
                || (!rgSkip && !rgGeom.nonLinear && session->preparedColor));
            const uint32_t mask = rg_function_mask(options.reducedGrid, p, rgSkip, rcas,
                rgFinalPreTonemapped, rgGeom.nonLinear, rgSkipParticle, rgColorTile,
                rgInlineColor && !rgSkip, rgInlineColor);
            rgFinal = rg_final_pso(mask, error);
            if (!rgFinal) return fail(error);
            if (rgSkip) {
                rgWarp = rg_warp_pso(mask, error);
                if (!rgWarp) return fail(error);
            }
            fill_rg_constants(*slot, rgGeom, p, session->native.at(13).parameters.output, rgSkip, rgSkipRuleMask);
        }
        TensorSizes sizes = tensor_sizes(pNet.alignedUW, pNet.alignedUH);
        if(options.modelLite) {
            constexpr unsigned shifts[9]={1,0,1,2,2,1,0,0,0};
            sizes={};
            for (unsigned i = 0; i < 9; ++i) {
                sizes.v[i][0] = ceil_div(pNet.alignedUW, 1u << shifts[i]);
                sizes.v[i][1] = ceil_div(pNet.alignedUH, 1u << shifts[i]);
            }
        }
        const bool diagnostic = !options.captureStages.empty() || slot->stageProfiler;
        const bool skipPads = native_or_portable && session->nativeBordersUnused && skipNativePad_ && !diagnostic;
        fill_constants(*slot, *session, pNet, sizes, directOutput ? &p.outputRegion : nullptr,
                       !rgGeom.active && rcas, options.sharpness,
                       options.pixelFix ? std::clamp(options.pixelFixFloor, 0.f, 1.f) : 0.f);
        const LossyConstants lc={skip?1u:0u,p.alignedUW/4u,p.alignedUH/4u,0};
        put(*slot,kLossy,lc);
        const QualityConstants qc={session->temporalQuality?(options.temporalQuality==2?7u:3u):0u,
            session->temporalQuality && view.qualityValid && !p.reset && exposureStable?1u:0u,
            p.alignedUW/2u,p.alignedUH/2u};
        put(*slot,kQuality,qc);
        const LiteLossyConstants llc={(skip?1u:0u)|(partial?2u:0u)|(reusable?4u:0u),
            session->neuralTileSize,uint32_t(view.encodes&1u),0u};
        put(*slot,kLiteLossy,llc);
        if (session->neuralTileSize) for(const auto &item:session->native) {
            const auto &n=item.second;
            const unsigned shape=n.inputDispatch?n.inputSlot:n.outputSlot;
            const NeuralTileConstants tc={partial?session->neuralTileSize:0u,uint32_t(view.encodes&1u),item.first==13?0u:32u,
                p.alignedUW/sizes.v[shape][0],n.tileX,n.tileY,p.alignedUW,p.alignedUH};
            put(*slot,kNeuralTile+n.offset,tc);
        }
        view.captures.clear();
        for (const auto &name : options.captureStages) {
            if (std::find(session->order.begin(),session->order.end(),name)==session->order.end()) return fail("unknown capture stage " + name);
            if(rgSkip || (skip && name!="pre" && name!="post")) continue;
            auto buffer = [device_ newBufferWithLength:session->scratchBytes options:MTLResourceStorageModeShared];
            if (!buffer) return fail("cannot allocate diagnostic scratch snapshot");
            view.captures.emplace(name, buffer);
        }
        id enc = [commandBuffer computeCommandEncoder];
        if (!enc) return fail("caller command buffer already has an active encoder");
        if ([enc respondsToSelector:@selector(setLabel:)])
            [enc setLabel:session->modelLite ? @"FSR4 4.1.2 Lite" : @"FSR4 4.1.1"];
        const bool m4 = ![enc respondsToSelector:@selector(setBuffer:offset:atIndex:)];
        if (m4 && options.stageProfiler) {
            [enc endEncoding]; return fail("CLI stage counters require a classic Metal command buffer");
        }
        if (m4 && ![enc respondsToSelector:@selector(setArgumentTable:)]) {
            [enc endEncoding]; return fail("unsupported Metal compute encoder");
        }
        // Reserve all argument tables before recording the first GPU write.
        if (m4 && !prepare_tables(*slot, *session, view, rgGeom.active, error)) {
            [enc endEncoding]; return fail(error);
        }
        retain_resources(*slot, *session, view, frame, rgHeadsTable);
        if (!m4) clear_cached_residency(*slot);
        if (m4 && !bind_residency(*slot, commandBuffer, error)) {
            [enc endEncoding]; return fail(error);
        }
        slot->busy = true;
        __atomic_store_n((uint32_t *)((uint8_t *)slot->constants.contents + FrameSlot::kDone), 0u, __ATOMIC_RELEASE);
        Bindings b{frame.color, frame.depth, frame.motion, frame.output,
                   p.exposureMode == FSR4_INPUT_EXPOSURE_TEXTURE ? frame.exposure : exposureOne_, &view, rcas};
        bool exposureIsOne = view.exposureIsOne;
        @try {
            if (m4) queue_before(enc);
            if (view.zeroScratch) clear_buffer(enc, m4, *slot, "clearScratch", view.scratch, 8192);
            if (skip && !liteLossy) clear_buffer(enc,m4,*slot,"clearLossyPlane",view.lossyPlane,10240);
            if (rgZeroTargets && !p.reset) {
                clear_texture(enc, m4, *slot, "clearRgRec0", view.rgRecurrent[0]);
                clear_texture(enc, m4, *slot, "clearRgRec1", view.rgRecurrent[1]);
                clear_texture(enc, m4, *slot, "clearRgHeads", view.rgHeads);
            }
            if (view.zeroTargets || p.reset) {
                // Reset PRE reads current inputs only and fully overwrites
                // reprojected; POST initializes history and recurrent before
                // subsequent frames can sample them. Preserve initialization
                // for newly supplied targets when history is not reset.
                if (!p.reset) {
                    clear_texture(enc, m4, *slot, "clearHistory", view.history, false);
                    clear_texture(enc, m4, *slot, "clearReprojected", view.reprojected, false);
                    if (!rgGeom.active) clear_texture(enc, m4, *slot, "clearRecurrent", view.recurrent, false);
                }
                helper(enc, m4, *slot, "initExposure", "fsr411_init_exposure", {}, {view.autoExposure}, MTLSizeMake(1,1,1), false);
                if (!slot->stageProfiler) barrier(enc, m4);
                exposureIsOne = true;
            }
            if (p.copyMask & FSR4_INPUT_COPY_COLOR) {
                copy(enc, m4, *slot, "copyColor", frame.color, view.colorCopy, p.colorRegion, 0, 0, 8448, false, false);
                b.color = view.colorCopy;
            }
            if ((p.copyMask & FSR4_INPUT_COPY_DEPTH) || depth_format(frame.depth.pixelFormat)) {
                copy(enc, m4, *slot, "copyDepth", frame.depth, view.depthCopy, p.depthRegion, 0, 0, 8704, depth_format(frame.depth.pixelFormat), false);
                b.depth = view.depthCopy;
            }
            if (p.copyMask & FSR4_INPUT_COPY_MOTION) {
                copy(enc, m4, *slot, "copyMotion", frame.motion, view.motionCopy, p.motionRegion, 0, 0, 8960, false, false);
                b.motion = view.motionCopy;
            }
            const bool copied = b.color != frame.color || b.depth != frame.depth || b.motion != frame.motion;
            const bool neutral = !p.autoExposure && p.exposureMode != FSR4_INPUT_EXPOSURE_TEXTURE;
            const bool updateExposure = !p.autoExposure && (!neutral || !exposureIsOne || view.zeroTargets);
            if (updateExposure) {
                const uint32_t reset = p.reset;
                put(*slot, 9472, reset);
                helper(enc, m4, *slot, "updateExposure", "fsr411_exposure",
                       {{slot->constants,9472}}, {b.exposure,view.autoExposure}, MTLSizeMake(1,1,1), false);
            }
            // prepare_color depends only on color and exposure. With direct
            // color and a stable neutral exposure it can overlap depth/MV copies.
            const bool needNetPrepare = !rgSkip && prepareColor;
            const bool earlyPrepare = needNetPrepare && copied && b.color == frame.color &&
                neutral && !updateExposure && !slot->snapshot && !slot->stageProfiler;
            if (earlyPrepare)
                dispatch(enc,m4,*slot,*session,"prepare_color",MTLSizeMake(ceil_div(p.rw,16),ceil_div(p.rh,16),1),b,false);
            if (!slot->stageProfiler && (copied || updateExposure))
                barrier(enc, m4);
            if (slot->snapshot) {
                const Fsr4InputRect renderRegion{0,0,p.rw,p.rh}, motionRegion{0,0,p.mvW,p.mvH};
                copy(enc,m4,*slot,"snapshotColor",b.color,slot->snapshot->color,renderRegion,0,0,kSnapshot,false);
                copy(enc,m4,*slot,"snapshotDepth",b.depth,slot->snapshot->depth,renderRegion,0,0,kSnapshot+256,false);
                copy(enc,m4,*slot,"snapshotMotion",b.motion,slot->snapshot->motion,motionRegion,0,0,kSnapshot+512,false);
            }
            if (copyOutput) b.output = view.outputCopy;
            if (p.autoExposure) {
                if(!session->splitAutoExposure) {
                    clear_buffer(enc, m4, *slot, "clearAtomic", view.spdAtomic, 9216);
                    clear_texture(enc, m4, *slot, "clearLuma", view.luma);
                }
                dispatch(enc, m4, *slot, *session, "ae", MTLSizeMake(ceil_div(p.rw,64),ceil_div(p.rh,64),1), b);
                // dispatch() inserts a texture/buffer barrier on both encoder
                // APIs. The final group sees every tile without relying on
                // DirectX globallycoherent texture/atomic publication rules.
                if(session->splitAutoExposure && std::max(p.rw,p.rh)>=128)
                    dispatch(enc,m4,*slot,*session,"ae_finalize",MTLSizeMake(1,1,1),b);
            }
            // Changing exposure mode resets history in fsr4_input_prepare.
            // Without a reset, a manual update copies the old current texel.
            exposureIsOne = neutral && (exposureIsOne || p.reset);
            Bindings bNet = b;
            const bool needRgPrepare = rgGeom.active && rgGeom.usePreTonemapped;
            if (needNetPrepare && !earlyPrepare) {
                // When rg_prepare_color runs right after, overlap both independent
                // colour-prep passes and let rg_prepare_color's barrier publish both.
                dispatch(enc, m4, *slot, *session, "prepare_color",
                         MTLSizeMake(ceil_div(p.rw, 16), ceil_div(p.rh, 16), 1), b, !needRgPrepare);
            }
            if (rgGeom.active) {
                if (!rgSkip && !p.lowResMV) {
                    rg_dispatch(enc, m4, *slot, "rg_motion_display", rgMotionDisplayPso_,
                                {{slot->constants, kRgMotionDisplay}},
                                {b.motion, view.rgMotionRender}, p.rw, p.rh, 8);
                    bNet.motion = view.rgMotionRender;
                }
                if (needRgPrepare) {
                    rg_dispatch(enc, m4, *slot, "rg_prepare_color", rgPreparePso_, {{slot->constants, kRgPrepare}},
                                {b.color, b.exposure, view.autoExposure, view.rgPreparedColor}, p.rw, p.rh, 16);
                }
                bNet.history = view.rgParity ? view.reprojected : view.history;
                bNet.reprojected = view.rgPreReproj;
                bNet.recurrent = view.rgRecurrent[view.rgParity];
            }
            // Stage captures expect the CNB tensor in scratch, so they keep both passes.
            const id<MTLComputePipelineState> rgCnbHeads = rgGeom.active && !rgSkip && rgMppHeads && view.captures.empty()
                ? ensure_rg_cnb_heads(*session) : nil;
            for (const auto &name : session->order) {
                if (rgSkip) break;
                if (skip && name!="pre" && name!="post") continue;
                if (skipPads && name.rfind("pad",0) == 0) continue;
                if (name=="post" && session->externalPostCnb && !skip && !rgCnbHeads)
                    dispatch_native(enc,m4,*slot,*session,13,view,sizes);
                if (rgGeom.active && name == "post") {
                    // RG reads post_cnb's tensor directly; the stock POST must not run.
                    capture_scratch(enc, m4, *slot, view, name);
                    break;
                }
                const int pass = name.rfind("pass",0) == 0 ? std::atoi(name.c_str()+4) : 0;
                auto sequence=session->nativeSequence.find(name);
                if(native_or_portable && sequence!=session->nativeSequence.end()) {
                    for(int id:sequence->second) dispatch_native(enc,m4,*slot,*session,id,view,sizes);
                } else if (native_or_portable && pass && session->native.count(pass)) {
                    dispatch_native(enc,m4,*slot,*session,pass,view,sizes);
                } else {
                    MTLSize groups;
                    if (name == "pre") groups = MTLSizeMake(ceil_div(pNet.alignedUW,16),ceil_div(pNet.alignedUH,16),1);
                    else if (name == "post") groups = MTLSizeMake(ceil_div(p.alignedUW,session->postPixelsPerGroup),ceil_div(p.alignedUH,session->postPixelsPerGroup),1);
                    else if (session->modelLite && name.rfind("pad",0)==0) {
                        const auto &k=session->kernels.at(name);
                        const unsigned shift=(k.tensorSlot==3 || k.tensorSlot==4)?2:1;
                        const uint32_t w = sizes.v[k.tensorSlot][0];
                        const uint32_t h = sizes.v[k.tensorSlot][1];
                        const uint32_t c=std::min((uint32_t(tier*16/9)>>shift)+1u-w,5u);
                        const uint32_t d=std::min((uint32_t(tier)>>shift)+1u-h,1u);
                        const uint32_t f=w+1u+c;
                        groups=MTLSizeMake(ceil_div(f+h+h*c+f*d,32),1,1);
                    }
                    else if (name.rfind("pad",0) == 0) groups = MTLSizeMake(padding_groups(tier,std::atoi(name.c_str()+3),pNet.alignedUW,pNet.alignedUH),1,1);
                    else if(session->modelLite) {
                        const auto &k=session->kernels.at(name);
                        groups=MTLSizeMake(ceil_div(sizes.v[k.tensorSlot][0],k.tileX),ceil_div(sizes.v[k.tensorSlot][1],k.tileY),1);
                    }
                    else {
                        const unsigned stride = 1u << pass_shift(pass);
                        groups = MTLSizeMake(ceil_div(pNet.alignedUW, 64u * stride), ceil_div(pNet.alignedUH, stride), 1);
                    }
                    // Older precompiled bundles use the shared PRE/POST. New
                    // Lite Lossy bundles specialize whole-frame full and reuse
                    // kernels (with optional tiled colour taps) while partial
                    // tiled mode stays on the unified POST.
                    std::string stage = name;
                    if (inlineColor && (name == "pre" || name == "post")) {
                        stage += wideColor ? "_wide" : "_direct";
                        if (session->kernels.count(stage + "_mpp")) stage += "_mpp";
                    } else if (name == "pre") {
                        if (skip && session->kernels.count("pre_reuse")) stage = "pre_reuse";
                        if (rgPre) stage = "pre_rg_direct";
                        else if (lite_pre_tile_fits(*session, pNet) && session->kernels.count(stage + "_tile")) stage += "_tile";
                    } else if (name == "post") {
                        if (session->kernels.count("post_mpp")) stage = "post_mpp";
                        const bool tileFits = lite_post_tile_fits(*session, p);
                        if (directOutput) stage = "post_direct";
                        if (liteLossy && !partial) {
                            const std::string specialized = skip ? "post_reuse" : "post_full";
                            const std::string specializedTile = specialized + "_tile";
                            if (tileFits && session->kernels.count(specializedTile)) stage = specializedTile;
                            else if (session->kernels.count(specialized)) stage = specialized;
                            else if (tileFits && session->kernels.count("post_tile")) stage = "post_tile";
                        } else if (tileFits && session->kernels.count("post_tile")) {
                            stage = "post_tile";
                        } else if (stage == "post" && 4u*p.rw <= 3u*p.alignedUW && 4u*p.rh <= 3u*p.alignedUH &&
                                   session->kernels.count("post_dense")) {
                            // ceil(16 * inv_scale) + 4 fits on both axes.
                            stage = "post_dense";
                        }
                    }
                    // Lite pad1 and pad1b clear disjoint planes. Diagnostic
                    // captures read the entire arena, so keep their barrier.
                    const bool deferPad = session->modelLite && name == "pad1" && !view.captures.count(name);
                    dispatch(enc, m4, *slot, *session, stage, groups, bNet, !deferPad);
                }
                capture_scratch(enc,m4,*slot,view,name);
            }
            if (rgGeom.active) {
                id<MTLTexture> recCur = view.rgRecurrent[1u - view.rgParity];
                id<MTLTexture> histCur = view.rgParity ? view.history : view.reprojected;
                if (rgSkip) {
                    rg_dispatch(enc, m4, *slot, "rg_warp_features", rgWarp, {{slot->constants, kRgWarp}},
                                {b.motion, b.depth, bNet.recurrent, recCur}, rgGeom.iw, rgGeom.ih, 8);
                } else if (rgCnbHeads) {
                    const auto &cnb = session->native.at(13);
                    if (slot->stageProfiler) slot->stageProfiler->begin_stage(enc, "rg_cnb_heads");
                    bind_dense(enc, m4, *slot, "rg_heads",
                               {{view.scratch, 0}, {session->nativeWeights, 0}, {slot->constants, kNative + cnb.offset},
                                {slot->constants, kRgHeads}, {rgHeadsTable, 0}}, {recCur, view.rgHeads});
                    [enc setComputePipelineState:rgCnbHeads];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(rgGeom.gw, cnb.tileX), ceil_div(rgGeom.gh, cnb.tileY), 1)
                        threadsPerThreadgroup:MTLSizeMake(cnb.threads, 1, 1)];
                    barrier(enc, m4);
                    if (slot->stageProfiler) slot->stageProfiler->end_stage(enc);
                } else {
                    rg_dispatch(enc, m4, *slot, "rg_heads", rgHeadsPipeline,
                                {{slot->constants, kRgHeads}, {rgHeadsTable, 0}, {view.scratch, 0}},
                                {recCur, view.rgHeads}, rgGeom.iw, rgGeom.ih, 16, rgMppHeads);
                }
                auto finalColor = rgInlineColor ? b.color : rgGeom.usePreTonemapped
                    ? view.rgPreparedColor
                    : ((!rgSkip && !rgGeom.nonLinear && session->preparedColor) ? view.preparedColor : b.color);
                rg_dispatch(enc, m4, *slot, "rg_final", rgFinal, {{slot->constants, kRgFinal}},
                            {bNet.history, b.motion, b.depth, finalColor, b.exposure,
                             view.rgHeads, view.autoExposure, histCur, b.output},
                            p.uw, p.uh, rgColorTile ? 16 : 8);
                // RCAS removes mu-law after sharpening. Read the actual history RGB.
                b.rcasInput = histCur;
            }
            if (rcas) {
                dispatch(enc,m4,*slot,*session,"rcas",
                         MTLSizeMake(ceil_div(p.alignedUW,16),ceil_div(p.alignedUH,16),1),b);
            }
            if (copyOutput) {
                const Fsr4InputRect region{0,0,p.uw,p.uh};
                copy(enc,m4,*slot,"copyOutput",view.outputCopy,frame.output,region,p.outputRegion.x,p.outputRegion.y,9984,false);
            }
            if (slot->snapshot) {
                copy(enc,m4,*slot,"snapshotOutput",frame.output,slot->snapshot->output,p.outputRegion,0,0,kSnapshot+768,false);
                // Every snapshot texture write is visible before the standalone
                // token changes to one. Later frames never write these resources.
                helper(enc,m4,*slot,"snapshotDone","fsr411_retire",{{slot->snapshot->completion,0}},{},MTLSizeMake(1,1,1));
            }
            helper(enc,m4,*slot,"retire","fsr411_retire",{{slot->constants,FrameSlot::kDone}}, {}, MTLSizeMake(1,1,1),!m4);
            if (m4) queue_after(enc);
            [enc endEncoding];
        } @catch (NSException *exception) {
            // Partial GPU writes invalidate history. Keep the slot retained if
            // recording the retirement token itself failed; never recycle it.
            @try { [enc endEncoding]; } @catch (NSException *) {}
            return fail("FSR 4.1.1 encode: " + utf8(exception.reason));
        }
        view.zeroScratch = view.zeroTargets = false;
        view.exposureIsOne = exposureIsOne;
        fsr4_input_commit(&view.inputHistory,&p);
        view.prepared = p;
        view.variantKey = variantKey;
        view.backendLabel = kernels_label(kind);
        view.mppFeatures=session->mppFeatures;view.mppFastPasses=session->mppFastPasses;
        view.postCnbAlias = session->postCnbAlias;
        view.retrainedWeights = session->retrainedWeights;
        view.scratchLayout = session->scratchLayout;
        view.cacheValid=session->externalPostCnb;
        view.rgActive = rgGeom.active;
        view.rgFastHistory = rgGeom.active && rgGeom.fastHistory;
        view.rgNativeAA = rgGeom.active && rgGeom.nativeAA;
        view.rgCoarsenedAbove4K = rgGeom.active && rgGeom.coarsenedAbove4K;
        view.rgSkipRuleMask = rgGeom.active ? rgSkipRuleMask : 0u;
        if (rgGeom.active) {
            view.rgParity ^= 1u;
            view.rgFramesSinceReset = rgAge + 1u;
            view.rgPrevRW = p.rw;
            view.rgPrevRH = p.rh;
            if (rgSkip) ++view.rgSkippedFrames;
            else ++view.rgFullFrames;
        } else if (options.reducedGrid.enabled) {
            ++view.rgFallbackFrames;
        }
        view.skippedInference = skip || rgSkip;
        view.partialInference=partial;
        if (partial) ++view.partialFrames;
        else if (view.skippedInference) ++view.reusedFrames;
        else ++view.neuralRuns;
        if(session->temporalQuality) {
            std::swap(view.qualityPrevious,view.qualityCurrent);
            view.qualityValid=true;
        } else view.qualityValid=false;
        if(liteLossy && session->neuralTileSize) std::swap(view.litePrevious,view.liteCurrent);
        ++view.encodes;
        return true;
    }

private:
    struct BufferBinding { id<MTLBuffer> buffer; NSUInteger offset; };
    struct Bindings {
        id<MTLTexture> color, depth, motion, output, exposure;
        View *view; bool rcas;
        id<MTLTexture> history = nil, reprojected = nil, recurrent = nil, rcasInput = nil;
    };
    static constexpr NSUInteger kTensor = 256, kSpd = 768, kRcas = 1024, kLossy = 1280,
        kQuality = 1312, kLiteLossy = 1344, kNative = 2048, kNeuralTile = 16384;
    static constexpr NSUInteger kSnapshot = 12288;
    static constexpr NSUInteger kCapture = 9728;
    static constexpr NSUInteger kRgPrepare = 24576, kRgHeads = 24832, kRgFinal = 25088, kRgWarp = 25344, kRgMotionDisplay = 25600;
    static_assert(kRgMotionDisplay + 256 < FrameSlot::kDone, "reduced-grid constant region overflow");
    static_assert(kSnapshot + 768 + sizeof(RegionConstants) < FrameSlot::kDone, "snapshot constant region overflow");
    id<MTLDevice> device_;
    std::string root_, buildDir_;
#if TARGET_OS_IOS
    static constexpr const char *shaderPath = "/Shaders/";
    static constexpr const char *modelHeader = "/Shaders/fsr411_model.h";
    static constexpr const char *initializerPath = "/Models/";
    std::string modelDirectory() const { return root_ + "/Models"; }
#else
    static constexpr const char *shaderPath = "/src/fsr41x/shaders/";
    static constexpr const char *modelHeader = "/src/fsr41x/fsr411_model.h";
    static constexpr const char *initializerPath = "/third_party/fsr411/";
    const std::string &modelDirectory() const { return buildDir_; }
#endif
    std::map<std::string,std::unique_ptr<Session>> sessions_;
    std::map<std::string,id<MTLComputePipelineState>> helpers_;
    id<MTLLibrary> rgLib_ = nil;
    id<MTLComputePipelineState> rgPreparePso_ = nil, rgHeadsPso_ = nil, rgMotionDisplayPso_ = nil;
    std::map<uint32_t, id<MTLComputePipelineState>> rgFinalPsos_, rgWarpPsos_;
    id<MTLBuffer> rgHeadsTables_[4] = {};
    // Normal Full and Lite share a pipeline but have different head weights.
    id<MTLBuffer> rgHeadsMppTable_[2] = {};
    id<MTLComputePipelineState> rgHeadsMppPso_ = nil;
    bool rgHeadsMppAttempted_[2] = {};
    id<MTLSamplerState> sampler_ = nil;
    id<MTLTexture> exposureOne_ = nil;
    // Simd probe result per Runtime (one device): -1 unknown, 0 failed, 1 ok.
    int simdVerified_ = -1, winogradVerified_ = -1;
    int mppEnabled_ = -1;
    std::map<std::pair<int,bool>,uint32_t> mppVerified_; // tiled no-compile source may be an older revision
    bool simdFailed_ = false;
    const bool sourceBundle_;
    bool supportsApple10_ = false;
    static bool enabled_by_default(const char *key) {
        const char *value = std::getenv(key);
        return !value || std::strcmp(value,"0") != 0;
    }
    const bool skipNativePad_ = enabled_by_default("FSR4_SKIP_NATIVE_PAD");
    const bool preTileEnabled_ = [this] {
        const char *value = std::getenv("FSR4_LITE_PRE_TILE");
        return value && *value ? *value != '0' : supportsApple10_;
    }();

    bool native_capable() const {
        if (@available(macOS 26.0,*)) return [device_ supportsFamily:static_cast<MTLGPUFamily>(1010)]
            && device_.maxThreadgroupMemoryLength >= 20480 && device_.maxThreadsPerThreadgroup.width >= 128;
        return false;
    }
    bool simd_family() const { return [device_ supportsFamily:MTLGPUFamilyApple7]; }
    bool mpp_tuning_enabled() {
        if (mppEnabled_ < 0) {
            // Pin the opt-out before the first MPP session. Never switch a
            // live stream's numerical/dispatch contract halfway through it.
            const char *setting = std::getenv("FSR4_MPP_OPTIMIZE");
            mppEnabled_ = !(setting && (!std::strcmp(setting,"0") || !strcasecmp(setting,"false")
                || !strcasecmp(setting,"off") || !strcasecmp(setting,"no")));
        }
        return mppEnabled_ == 1;
    }
    uint32_t verify_mpp(id<MTLLibrary> lib, int tier, bool tiled) {
        if (!mpp_tuning_enabled()) return 0;
        const auto key = std::make_pair(tier,tiled);
        auto previous=mppVerified_.find(key);
        if (previous!=mppVerified_.end()) return previous->second;
        mppVerified_.emplace(key,0);
        // The probe and real entries instantiate exactly the same fixed
        // descriptors and operand types in this tier's library. Dimensions,
        // model weights and epilogues do not determine register ownership.
        NSError *e=nil;
        auto fn=[lib newFunctionWithName:@"fsr411_mpp_chain_probe"];
        MTLComputePipelineDescriptor *d=[MTLComputePipelineDescriptor new];
        d.computeFunction=fn;d.maxTotalThreadsPerThreadgroup=32;
        d.threadGroupSizeIsMultipleOfThreadExecutionWidth=YES;
        auto pso=fn?[device_ newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&e]:nil;
        if (!pso || pso.threadExecutionWidth!=32 || pso.maxTotalThreadsPerThreadgroup<32
            || pso.staticThreadgroupMemoryLength!=0) {
            fsr4_logf("FSR INT8 MPP: register-layout probe unavailable; keeping established kernels");return 0;
        }
        std::vector<uint8_t> zeros(kMppProbeDummyBytes,0);
        const uint32_t sentinel=~0u;
        auto dummy=[device_ newBufferWithBytes:zeros.data() length:zeros.size() options:MTLResourceStorageModeShared];
        auto features=[device_ newBufferWithBytes:&sentinel length:sizeof(sentinel) options:MTLResourceStorageModeShared];
        auto queue=[device_ newCommandQueue];auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        if (!dummy || !features || !enc) {
            if(enc)[enc endEncoding];
            fsr4_logf("FSR INT8 MPP: cannot allocate layout probe; keeping established kernels");return 0;
        }
        [enc setComputePipelineState:pso];[enc setBuffer:features offset:0 atIndex:0];[enc setBuffer:dummy offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        const uint32_t mask=*(const uint32_t *)features.contents;
        if(cb.status!=MTLCommandBufferStatusCompleted || (mask & ~kMppChainKnownMask)) {
            fsr4_logf("FSR INT8 MPP: layout probe failed; keeping established kernels");return 0;
        }
        mppVerified_[key]=mask;
        fsr4_logf("FSR INT8 MPP: register-layout mask 0x%02x verified for tier %d",mask,tier);
        return mask;
    }
    // Confirms the lane ownership the simd epilogue relies on and that half
    // products of INT8 extremes accumulate exactly in float on this GPU.
    bool verify_simd(id<MTLLibrary> lib, std::string &error) {
        if (simdVerified_ >= 0) { if (!simdVerified_) error = "simdgroup probe failed on this GPU"; return simdVerified_ == 1; }
        simdVerified_ = 0;
        int ai[64], bi[64]; uint32_t r = 0x4117u;
        for (int i = 0; i < 64; ++i) {
            r = r * 1664525u + 1013904223u;
            ai[i] = i % 3 == 0 ? -128 : i % 3 == 1 ? 127 : int(r >> 24) - 128;
            bi[i] = i % 5 == 0 ? 127 : -128;
        }
        if (!run_simd_probe(lib, ai, bi, error)) return false;
        simdVerified_ = 1; return true;
    }
    // Winograd multiplies transformed inputs (|v|<=512) by transformed
    // weights (|w|<=1152). Products exceed half's range, so confirm on this
    // device that they are formed and accumulated exactly in float.
    bool verify_winograd(id<MTLLibrary> lib) {
        if (winogradVerified_ >= 0) return winogradVerified_ == 1;
        winogradVerified_ = 0;
        // Read once per Runtime, before its first SIMD session is loaded.
        const char *setting = std::getenv("FSR4_SIMD_WINOGRAD");
        if(!setting) setting=std::getenv("FSR411_SIMD_WINOGRAD"); // pre-v2.5 compatibility
        if (setting && (!std::strcmp(setting, "0") || !strcasecmp(setting, "false") ||
                        !strcasecmp(setting, "off") || !strcasecmp(setting, "no"))) return false;
        int ai[64], bi[64]; uint32_t r = 0x4119u;
        for (int i = 0; i < 64; ++i) {
            r = r * 1664525u + 1013904223u;
            ai[i] = i % 4 == 0 ? -512 : i % 4 == 1 ? 510 : int(r >> 22) - 512;
            bi[i] = i % 3 == 0 ? 1152 : i % 3 == 1 ? -1152 : int((r >> 8) % 2305u) - 1152;
        }
        std::string ignored;
        if (!run_simd_probe(lib, ai, bi, ignored)) {
            fsr4_logf("FSR 4.1 simd Winograd probe failed (%s); using direct 3x3", ignored.c_str());
            return false;
        }
        winogradVerified_ = 1; return true;
    }
    // All values are exact half integers and every 2*8-term sum is < 2^24.
    // This confirms products are formed and summed in float on this GPU;
    // exactness of larger sums below 2^24 then follows from IEEE fp32.
    bool run_simd_probe(id<MTLLibrary> lib, const int *ai, const int *bi, std::string &error) {
        NSError *e = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:@"fsr411_simd_probe"];
        id<MTLComputePipelineState> pso = fn ? [device_ newComputePipelineStateWithFunction:fn error:&e] : nil;
        if (!pso || pso.maxTotalThreadsPerThreadgroup < 32 || pso.threadExecutionWidth != 32) {
            error = "simdgroup probe pipeline: " + (e ? metal_error(e) : std::string("needs SIMD32")); return false;
        }
        _Float16 a[64], b[64];
        for (int i = 0; i < 64; ++i) { a[i] = (_Float16)ai[i]; b[i] = (_Float16)bi[i]; }
        id<MTLBuffer> A = [device_ newBufferWithBytes:a length:sizeof a options:MTLResourceStorageModeShared];
        id<MTLBuffer> B = [device_ newBufferWithBytes:b length:sizeof b options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device_ newBufferWithLength:96 * sizeof(int) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device_ newCommandQueue];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso]; [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1]; [enc setBuffer:out offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { error = "simdgroup probe did not complete"; return false; }
        const int *v = (const int *)out.contents;
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {
            int s = 0; for (int k = 0; k < 8; ++k) s += ai[i*8+k] * bi[k*8+j];
            if (v[i*8+j] != 2 * s) { error = "simdgroup half products do not accumulate exactly in float"; return false; }
        }
        for (int lane = 0; lane < 32; ++lane)
            if (v[64+lane] != 1) { error = "simdgroup element layout differs from the verified Apple7+ layout"; return false; }
        return true;
    }
    static bool depth_format(MTLPixelFormat format) {
        return format == MTLPixelFormatDepth16Unorm || format == MTLPixelFormatDepth32Float
            || format == MTLPixelFormatDepth32Float_Stencil8;
    }
    bool validate_textures(const Frame &f, std::string &error) const {
        const id<MTLTexture> textures[] = {f.color,f.depth,f.motion,f.output};
        const Fsr4InputSurface surfaces[] = {f.input.geometry.color,f.input.geometry.depth,f.input.geometry.motion,f.input.geometry.output};
        for (int i=0;i<4;++i) {
            if (!textures[i] || textures[i].device != device_ || textures[i].textureType != MTLTextureType2D
                || textures[i].sampleCount != 1 || textures[i].width != surfaces[i].width || textures[i].height != surfaces[i].height) {
                error = "frame geometry does not match single-sample Metal textures"; return false;
            }
        }
        if (f.input.hasExposureTexture != (f.exposure != nil)) { error="exposure descriptor/resource mismatch"; return false; }
        if (f.exposure && (f.exposure.device != device_ || f.exposure.textureType != MTLTextureType2D
            || !f.exposure.width || !f.exposure.height || f.exposure.sampleCount != 1)) { error="invalid exposure texture"; return false; }
        return true;
    }
    id<MTLTexture> texture(MTLPixelFormat format, uint32_t w, uint32_t h, MTLStorageMode storage = MTLStorageModePrivate,
                           bool untracked = false) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        d.storageMode = storage;
        if (untracked) d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        return [device_ newTextureWithDescriptor:d];
    }
    bool prepare_snapshot(FrameSnapshot &snapshot, const Frame &frame, const Fsr4InputPrepared &p, std::string &error) {
        if (snapshot.completion || snapshot.color || snapshot.depth || snapshot.motion || snapshot.output) {
            error = "a frame snapshot can only be used for one encode"; return false;
        }
        auto color=texture(MTLPixelFormatRGBA32Float,p.rw,p.rh,MTLStorageModeShared);
        auto depth=texture(MTLPixelFormatR32Float,p.rw,p.rh,MTLStorageModeShared);
        auto motion=texture(MTLPixelFormatRG32Float,p.mvW,p.mvH,MTLStorageModeShared);
        auto output=texture(MTLPixelFormatRGBA32Float,p.uw,p.uh,MTLStorageModeShared);
        auto completion=[device_ newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!color || !depth || !motion || !output || !completion) {
            error = "cannot allocate CPU-readable frame snapshot"; return false;
        }
        __atomic_store_n((uint32_t *)completion.contents,0u,__ATOMIC_RELEASE);
        snapshot.input=frame.input; snapshot.prepared=p;
        snapshot.color=color; snapshot.depth=depth; snapshot.motion=motion; snapshot.output=output;
        snapshot.completion=completion;
        return true;
    }
    bool fit(id<MTLTexture> __strong &target, MTLPixelFormat format, uint32_t w, uint32_t h, bool untracked) {
        if (!target || target.width != w || target.height != h || target.pixelFormat != format)
            target = texture(format,w,h,MTLStorageModePrivate,untracked);
        return target != nil;
    }
    bool ensure_targets(View &v, const Session &s, const Fsr4InputPrepared &p, const Frame &f, const Options &o, bool prepareColor,
                        const fsr41x_rg::Geometry &rg, bool rgPre, bool &rgZeroTargets, bool metal4, bool copyOutput, std::string &error) {
        // Only transient targets use explicit Metal 4 ordering. Classic
        // can span encoders (profiling) and depends on automatic tracking.
        // Recreate temporaries on a switch back, preserving temporal state.
        if (!metal4 && v.usedMetal4Intermediates) {
            if (v.scratch.hazardTrackingMode == MTLHazardTrackingModeUntracked) v.scratch = nil;
            for (auto *target : {&v.preparedColor, &v.colorCopy, &v.depthCopy, &v.motionCopy,
                                 &v.outputCopy, &v.rcasTemp, &v.luma, &v.rgPreparedColor,
                                 &v.rgPreReproj, &v.rgMotionRender}) {
                if ((*target).hazardTrackingMode == MTLHazardTrackingModeUntracked) *target = nil;
            }
        }
        v.usedMetal4Intermediates = metal4;
        if (!v.scratch || v.scratch.length != s.scratchBytes) {
            const MTLResourceOptions hazards = metal4 ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeTracked;
            v.scratch = [device_ newBufferWithLength:s.scratchBytes options:MTLResourceStorageModePrivate | hazards];
            v.zeroScratch = true;
        }
        const MTLPixelFormat historyFormat = (rg.active && rg.fastHistory)
            ? MTLPixelFormatRGB10A2Unorm : MTLPixelFormatRGBA16Float;
        const uint32_t historyWidth = rg.active ? p.uw : p.alignedUW;
        const uint32_t historyHeight = rg.active ? p.uh : p.alignedUH;
        if (v.width != historyWidth || v.height != historyHeight || !v.history || !v.reprojected
            || v.history.pixelFormat != historyFormat || v.reprojected.pixelFormat != historyFormat) {
            v.history = texture(historyFormat, historyWidth, historyHeight);
            v.reprojected = texture(historyFormat, historyWidth, historyHeight);
            v.width = historyWidth;
            v.height = historyHeight;
            v.zeroTargets = true;
        }
        if (!v.autoExposure) {
            v.autoExposure=texture(MTLPixelFormatR32Float,2,1);
            v.zeroTargets=true;
        }
        bool ok = v.scratch && v.history && v.reprojected && v.autoExposure;
        if (rg.active) {
            rgZeroTargets = v.rgIW != rg.iw || v.rgIH != rg.ih || !v.rgRecurrent[0] || !v.rgRecurrent[1] || !v.rgHeads;
            ok &= fit(v.rgHeads, MTLPixelFormatRGBA16Float, rg.iw, rg.ih, false);
            if (rgPre) v.rgPreReproj = nil;
            else ok &= fit(v.rgPreReproj, MTLPixelFormatRGBA16Float, rg.iw, rg.ih, metal4);
            if (rg.usePreTonemapped) ok &= fit(v.rgPreparedColor, MTLPixelFormatRGBA16Float, p.rw, p.rh, metal4);
            else v.rgPreparedColor = nil;
            if (!p.lowResMV) ok &= fit(v.rgMotionRender, MTLPixelFormatRG16Float, p.rw, p.rh, metal4);
            else v.rgMotionRender = nil;
            for (auto &recurrent : v.rgRecurrent)
                ok &= fit(recurrent, MTLPixelFormatRGBA8Unorm, rg.iw, rg.ih, false);
            v.rgIW = rg.iw;
            v.rgIH = rg.ih;
        } else {
            if (!v.recurrent || v.recurrent.width != p.alignedUW || v.recurrent.height != p.alignedUH)
                v.zeroTargets = true;
            ok &= fit(v.recurrent, MTLPixelFormatRGBA8Unorm, p.alignedUW, p.alignedUH, false);
        }
        if (!prepareColor) v.preparedColor = nil;
        else {
            // Lite Lossy's prepared colour is consumed only by its own PRE/
            // POST pair. Half-float storage halves the bandwidth of all three
            // passes; exact Int8Lite keeps float32 for bit-exact parity.
            const MTLPixelFormat preparedFormat = s.liteCacheBytesPerPixel != 0
                ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float;
            ok &= fit(v.preparedColor,preparedFormat,p.rw,p.rh,metal4);
        }
        if(profile_is_lossy(o.profile)) {
            const size_t blocks=size_t(p.alignedUW/4u)*(p.alignedUH/4u);
            const size_t motionCells=s.modelLite?size_t(p.alignedUW/2u)*(p.alignedUH/2u):blocks;
            if(!v.lossyMotion || v.lossyMotion.length!=motionCells*16u)
                v.lossyMotion=[device_ newBufferWithLength:motionCells*16u options:MTLResourceStorageModePrivate];
            if(!v.lossyPlane || v.lossyPlane.length!=blocks*4u)
                v.lossyPlane=[device_ newBufferWithLength:blocks*4u options:MTLResourceStorageModePrivate];
            ok &= v.lossyMotion && v.lossyPlane;
        }
        if(s.temporalQuality) {
            const size_t bytes=size_t(p.alignedUW/2u)*(p.alignedUH/2u)*16u;
            if(!v.qualityPrevious || v.qualityPrevious.length!=bytes || !v.qualityCurrent || v.qualityCurrent.length!=bytes) {
                v.qualityPrevious=[device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                v.qualityCurrent=[device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                v.qualityValid=false;
            }
            ok &= v.qualityPrevious && v.qualityCurrent;
        }
        if(s.modelLite && s.profile==Profile::Int8LiteLossy && s.liteCacheBytesPerPixel) {
            const size_t bytes=size_t(p.alignedUW)*p.alignedUH*s.liteCacheBytesPerPixel;
            if(!v.litePrevious || v.litePrevious.length!=bytes) {
                v.litePrevious=[device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                v.cacheValid=false;
            }
            if(s.neuralTileSize) {
                if(!v.liteCurrent || v.liteCurrent==v.litePrevious || v.liteCurrent.length!=bytes) {
                    v.liteCurrent=[device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                    v.cacheValid=false;
                }
            } else v.liteCurrent=v.litePrevious;
            ok &= v.litePrevious && v.liteCurrent;
        }
        // Float32 canonical copies preserve the values returned by the source
        // texture, including sRGB decode and packed R11G11B10 input precision.
        if (p.copyMask & FSR4_INPUT_COPY_COLOR) ok &= fit(v.colorCopy,MTLPixelFormatRGBA32Float,p.rw,p.rh,metal4);
        if ((p.copyMask & FSR4_INPUT_COPY_DEPTH) || depth_format(f.depth.pixelFormat)) ok &= fit(v.depthCopy,MTLPixelFormatR32Float,p.rw,p.rh,metal4);
        if (p.copyMask & FSR4_INPUT_COPY_MOTION) ok &= fit(v.motionCopy,MTLPixelFormatRG32Float,p.mvW,p.mvH,metal4);
        if (copyOutput) ok &= fit(v.outputCopy,MTLPixelFormatRGBA32Float,p.uw,p.uh,metal4);
        if (rg.active) v.rcasTemp = nil;
        else if (o.rcas && o.sharpness > 0) ok &= fit(v.rcasTemp,MTLPixelFormatRGBA16Float,p.alignedUW,p.alignedUH,metal4);
        if (p.autoExposure) {
            ok &= fit(v.luma,MTLPixelFormatR32Float,std::max(ceil_div(p.rw,64),1u),std::max(ceil_div(p.rh,64),1u),metal4);
            if (!s.splitAutoExposure && !v.spdAtomicTexture) {
                if (!v.spdAtomic) v.spdAtomic=[device_ newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                const NSUInteger row=std::max<NSUInteger>(16,[device_ minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatR32Uint]);
                auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:1 height:1 mipmapped:NO];
                d.storageMode=MTLStorageModeShared; d.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
                v.spdAtomicTexture=[v.spdAtomic newTextureWithDescriptor:d offset:0 bytesPerRow:row];
            }
            if(!s.splitAutoExposure) ok &= v.spdAtomic && v.spdAtomicTexture;
        }
        if (!ok) error="cannot allocate FSR 4.1.1 textures or scratch";
        return ok;
    }
    bool ensure_helpers(std::string &error) {
        if (!helpers_.empty()) return true;
        NSError *e=nil;
        NSString *source=[NSString stringWithContentsOfFile:ns(root_+shaderPath+"fsr411_helpers.metal") encoding:NSUTF8StringEncoding error:&e];
        if (!source) { error=metal_error(e); return false; }
        MTLCompileOptions *co=[MTLCompileOptions new]; co.languageVersion=MTLLanguageVersion2_3;
        id<MTLLibrary> lib=[device_ newLibraryWithSource:source options:co error:&e];
        if (!lib) { error=metal_error(e); return false; }
        const char *names[]={"fsr411_copy","fsr411_copy_depth","fsr411_clear_texture","fsr411_clear_buffer",
                             "fsr411_snapshot","fsr411_exposure","fsr411_init_exposure","fsr411_retire"};
        std::map<std::string,id<MTLComputePipelineState>> next;
        for (auto name:names) {
            id<MTLFunction> fn=[lib newFunctionWithName:ns(name)];
            auto pso=[device_ newComputePipelineStateWithFunction:fn error:&e];
            if (!pso) { error=metal_error(e); return false; }
            next.emplace(name,pso);
        }
        MTLSamplerDescriptor *sd=[MTLSamplerDescriptor new];
        sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterLinear;
        sd.sAddressMode=sd.tAddressMode=MTLSamplerAddressModeClampToEdge;
        sd.supportArgumentBuffers=YES;
        sampler_=[device_ newSamplerStateWithDescriptor:sd];
        auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:1 height:1 mipmapped:NO];
        d.storageMode=MTLStorageModeShared; d.usage=MTLTextureUsageShaderRead;
        exposureOne_=[device_ newTextureWithDescriptor:d];
        float one=1;
        [exposureOne_ replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&one bytesPerRow:4];
        if (!sampler_ || !exposureOne_) { error="cannot allocate common FSR 4.1.1 resources"; return false; }
        helpers_=std::move(next);
        return true;
    }

    bool ensure_rg_library(std::string &error) {
        if (rgLib_) return true;
        NSError *detail = nil;
        NSString *path = ns(root_ + shaderPath + "fsr41x_reduced_grid.metal");
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&detail];
        MTLCompileOptions *compile = [MTLCompileOptions new];
        compile.languageVersion = MTLLanguageVersion2_3;
        compile.mathMode = MTLMathModeFast;
        auto library = source ? [device_ newLibraryWithSource:source options:compile error:&detail] : nil;
        auto prepare = [library newFunctionWithName:@"fsr41x_rg_prepare_color"];
        auto heads = [library newFunctionWithName:@"fsr41x_rg_heads"];
        auto motionDisplay = [library newFunctionWithName:@"fsr41x_rg_motion_display"];
        rgPreparePso_ = prepare ? [device_ newComputePipelineStateWithFunction:prepare error:&detail] : nil;
        rgMotionDisplayPso_ = motionDisplay ? [device_ newComputePipelineStateWithFunction:motionDisplay error:&detail] : nil;
        auto descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = heads;
        descriptor.maxTotalThreadsPerThreadgroup = 256;
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        rgHeadsPso_ = heads ? [device_ newComputePipelineStateWithDescriptor:descriptor
            options:MTLPipelineOptionNone reflection:nil error:&detail] : nil;
        if (!rgPreparePso_ || !rgHeadsPso_ || !rgMotionDisplayPso_) {
            error = "cannot load reduced-grid kernels: " + metal_error(detail);
            return false;
        }
        rgLib_ = library;
        return true;
    }

    bool ensure_rg_mpp_heads(id<MTLBuffer> stockTable, bool lite) {
        if (rgHeadsMppAttempted_[lite]) return rgHeadsMppTable_[lite] != nil;
        rgHeadsMppAttempted_[lite] = true;
        if (stockTable.length != sizeof(fsr41x_rg::RgHeadsTable) ||
            device_.maxThreadsPerThreadgroup.width < 256) return false;
        fsr41x_rg::RgHeadsTable stock;
        fsr41x_rg::RgHeadsMppTable packed;
        memcpy(&stock, stockTable.contents, sizeof(stock));
        if (!fsr41x_rg::pack_mpp_heads(stock, packed)) return false;

        if (!rgHeadsMppPso_ && !create_rg_mpp_pipeline()) return false;
        rgHeadsMppTable_[lite] = [device_ newBufferWithBytes:&packed length:sizeof(packed)
                                                       options:MTLResourceStorageModeShared];
        return rgHeadsMppTable_[lite] != nil;
    }

    bool create_rg_mpp_pipeline() {
        NSError *detail = nil;
        NSString *path = ns(root_ + shaderPath + "fsr41x_rg_heads_mpp.metal");
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&detail];
        MTLCompileOptions *compile = [MTLCompileOptions new];
        compile.languageVersion = MTLLanguageVersion4_0;
        compile.mathMode = MTLMathModeFast;
        auto library = source ? [device_ newLibraryWithSource:source options:compile error:&detail] : nil;
        auto function = [library newFunctionWithName:@"fsr41x_rg_heads_mpp"];
        id<MTLComputePipelineState> pso = nil;
        if (function) {
            auto descriptor = [MTLComputePipelineDescriptor new];
            descriptor.computeFunction = function;
            descriptor.maxTotalThreadsPerThreadgroup = 256;
            descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            pso = [device_ newComputePipelineStateWithDescriptor:descriptor
                options:MTLPipelineOptionNone reflection:nil error:&detail];
        }
        if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 256 ||
            pso.staticThreadgroupMemoryLength > device_.maxThreadgroupMemoryLength) {
            fsr4_logf("FSR 4.1.x: using standard Reduced Grid heads (%s)", metal_error(detail).c_str());
            return false;
        }
        rgHeadsMppPso_ = pso;
        return true;
    }

    // Match function_constant(0..13) in fsr41x_reduced_grid.metal.
    static constexpr unsigned kRgFlagCount = 14;
    static uint32_t rg_function_mask(const fsr41x_rg::Config &config, const Fsr4InputPrepared &p,
                                     bool skip, bool rcas, bool preTonemapped, bool nonLinear, bool skipParticle,
                                     bool colorTile, bool liteTonemap, bool tileFits) {
        const bool flags[kRgFlagCount] = {config.depth5Tap, config.history5Tap, skip, colorTile,
            p.depthReversed != 0, p.lowResMV != 0, p.jitteredMV != 0, p.autoExposure != 0, rcas,
            preTonemapped, nonLinear, skipParticle, liteTonemap, tileFits};
        uint32_t mask = 0;
        for (unsigned i = 0; i < kRgFlagCount; ++i) mask |= uint32_t(flags[i]) << i;
        return mask;
    }

    id<MTLComputePipelineState> rg_pipeline(std::map<uint32_t, id<MTLComputePipelineState>> &cache,
            NSString *name, NSUInteger threads, uint32_t mask, std::string &error) {
        auto found = cache.find(mask);
        if (found != cache.end()) return found->second;
        auto constants = [MTLFunctionConstantValues new];
        for (unsigned i = 0; i < kRgFlagCount; ++i) {
            const bool enabled = (mask & (1u << i)) != 0;
            [constants setConstantValue:&enabled type:MTLDataTypeBool atIndex:i];
        }
        NSError *detail = nil;
        auto function = [rgLib_ newFunctionWithName:name constantValues:constants error:&detail];
        auto descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = function;
        descriptor.maxTotalThreadsPerThreadgroup = threads;
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        auto pipeline = function ? [device_ newComputePipelineStateWithDescriptor:descriptor
            options:MTLPipelineOptionNone reflection:nil error:&detail] : nil;
        if (!pipeline) {
            error = utf8(name) + ": " + metal_error(detail);
            return nil;
        }
        cache.emplace(mask, pipeline);
        return pipeline;
    }

    id<MTLComputePipelineState> rg_final_pso(uint32_t mask, std::string &error) {
        const bool tiled = (mask & (1u << 3)) != 0;
        return rg_pipeline(rgFinalPsos_, @"fsr41x_rg_final", tiled ? 256 : 64, mask, error);
    }

    id<MTLComputePipelineState> rg_warp_pso(uint32_t mask, std::string &error) {
        // Warp uses only depth taps, depth direction, MV resolution and jitter cancellation.
        return rg_pipeline(rgWarpPsos_, @"fsr41x_rg_warp_features", 64, mask & 0x71u, error);
    }

    id<MTLBuffer> ensure_rg_heads_table(bool modelLite, bool ultraPerformance, bool allowCompile, std::string &error) {
        auto &table = rgHeadsTables_[(modelLite ? 2u : 0u) | (ultraPerformance ? 1u : 0u)];
        if (table) return table;
        const std::string model = modelLite ? "lite" : "full";
        const std::string preset = ultraPerformance ? "ultraperformance" : "normal";
        NSString *path = ns(modelDirectory() + "/rg_heads_" + model + "_" + preset + ".bin");
        if (![NSFileManager.defaultManager fileExistsAtPath:path] && allowCompile) {
            if (!run(@[@"python3", ns(root_ + "/tools/fsr412/rg_heads_weights.py"), @"--model", ns(model),
                       @"--preset", ns(preset), @"--output", path, @"--root", ns(root_)], error)) return nil;
        }
        NSData *bytes = [NSData dataWithContentsOfFile:path];
        if (bytes.length != sizeof(fsr41x_rg::RgHeadsTable)) {
            error = "missing or invalid reduced-grid heads table (expected 2192 bytes): " + utf8(path);
            return nil;
        }
        table = [device_ newBufferWithBytes:bytes.bytes length:bytes.length options:MTLResourceStorageModeShared];
        if (!table) error = "cannot allocate reduced-grid heads table: " + utf8(path);
        return table;
    }
    bool run(NSArray<NSString *> *args, std::string &error) {
#if TARGET_OS_IOS
        error = "Missing bundled FSR 4 shaders. Offline compilation is unavailable on iOS.";
        return false;
#else
        // Keep stderr in a file: waiting with unread pipes can deadlock a cold
        // shader build. The executable and every argument are passed directly.
        NSString *log=[NSTemporaryDirectory() stringByAppendingPathComponent:[[NSUUID UUID].UUIDString stringByAppendingString:@"-fsr411.log"]];
        [[NSFileManager defaultManager] createFileAtPath:log contents:nil attributes:nil];
        NSFileHandle *handle=[NSFileHandle fileHandleForWritingAtPath:log];
        NSTask *task=[NSTask new]; task.executableURL=[NSURL fileURLWithPath:@"/usr/bin/env"];
        task.arguments=args; task.currentDirectoryURL=[NSURL fileURLWithPath:ns(root_)];
        task.standardOutput=handle; task.standardError=handle;
        NSError *e=nil;
        const double started=[NSDate timeIntervalSinceReferenceDate];
        fsr4_logf("4.1.1 prepare begin: %s",utf8([args componentsJoinedByString:@" "]).c_str());
        if (![task launchAndReturnError:&e]) { [handle closeFile]; error=metal_error(e); return false; }
        [task waitUntilExit]; [handle closeFile];
        if (task.terminationStatus) {
            NSString *text=[NSString stringWithContentsOfFile:log encoding:NSUTF8StringEncoding error:nil];
            error="FSR 4.1.1 shader build failed: "+utf8(text);
            fsr4_logf("%s (build log: %s)",error.c_str(),log.UTF8String);
            return false;
        }
        fsr4_logf("4.1.1 prepare complete cpuMs=%.3f",([NSDate timeIntervalSinceReferenceDate]-started)*1000);
        [[NSFileManager defaultManager] removeItemAtPath:log error:nil];
        return true;
#endif
    }
    NSDictionary *json(const std::string &path, std::string &error) {
        NSError *e=nil; NSData *data=[NSData dataWithContentsOfFile:ns(path) options:0 error:&e];
        id result=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:&e]:nil;
        if (![result isKindOfClass:[NSDictionary class]]) { error="invalid FSR 4.1.1 manifest: "+path+": "+metal_error(e); return nil; }
        return result;
    }
    id<MTLComputePipelineState> native_pipeline(id<MTLLibrary> lib, const std::string &name, const NativePass &pass,
            bool specialize, bool dynamicOffset, bool descriptorPso, bool simd32, std::string &error) {
        NSError *e=nil;
        id<MTLFunction> fn=nil;
        if (specialize) {
            const auto metadata=specialize_metadata(pass.parameters,dynamicOffset,pass.fp32Epilogues);
            MTLFunctionConstantValues *values=[MTLFunctionConstantValues new];
            [values setConstantValues:metadata.values type:MTLDataTypeUInt4 withRange:NSMakeRange(0,kPassSpecializationCount)];
            fn=[lib newFunctionWithName:ns(name) constantValues:values error:&e];
        } else fn=[lib newFunctionWithName:ns(name)];
        id<MTLComputePipelineState> pso=nil;
        if (fn && descriptorPso) {
            MTLComputePipelineDescriptor *desc=[MTLComputePipelineDescriptor new];
            desc.computeFunction=fn;
            desc.maxTotalThreadsPerThreadgroup=pass.threads;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth=pass.threads%32u==0;
            pso=[device_ newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&e];
        } else if (fn) pso=[device_ newComputePipelineStateWithFunction:fn error:&e];
        if (!pso) { error=metal_error(e); return nil; }
        if (pso.maxTotalThreadsPerThreadgroup < pass.threads) {
            error="pipeline "+name+" supports fewer threads than its tile needs"; return nil;
        }
        if (simd32 && (pso.threadExecutionWidth != 32 || pso.staticThreadgroupMemoryLength > device_.maxThreadgroupMemoryLength)) {
            error="pipeline "+name+" exceeds the verified SIMD32/shared-memory contract"; return nil;
        }
        return pso;
    }

    id<MTLComputePipelineState> ensure_rg_cnb_heads(Session &s) {
        if (s.rgCnbHeadsAttempted) return s.rgCnbHeads;
        s.rgCnbHeadsAttempted = true;
        const auto found = s.native.find(13);
        if (!s.mppLibrary || found == s.native.end()) return nil;
        const auto &cnb = found->second;
        if (cnb.tileX != 32 || cnb.tileY != 2 || cnb.threads != 32 || cnb.inputDispatch) return nil;
        std::string detail;
        s.rgCnbHeads = native_pipeline(s.mppLibrary, "fsr411_cnb_rg_heads", cnb, true, true, true, true, detail);
        fsr4_logf("FSR Reduced Grid MPP: %s CNB and heads %s", s.rgCnbHeads ? "fused" : "separate", detail.c_str());
        return s.rgCnbHeads;
    }

    bool load_native(Session &s, bool compile, Kernels kind, std::string &error) {
        const bool useMpp=kind==Kernels::Mpp, useSimd=kind==Kernels::Simd;
        const std::string dir=modelDirectory()+(s.modelLite?"/fsr412_native_":"/fsr411_native_")+std::to_string(s.tier)+(s.ultraPerformance?"_ultraperformance":"")
            +(s.profile==Profile::Lossy || s.profile==Profile::Int8LiteLossy?"_lossy":s.profile==Profile::Lossy2?"_lossy2":"");
        // ExactFast differs only in PRE/POST math and shares Exact's network.
        if (compile && s.modelLite) {
            NSMutableArray *args=[@[@"python3",ns(root_+"/tools/fsr412/native_model.py"),@"--tier",ns(std::to_string(s.tier)),
            @"--preset",s.ultraPerformance?@"ultraperformance":@"normal",@"--outdir",ns(dir),
            @"--profile",s.profile==Profile::Int8LiteLossy?@"int8-lite-lossy":@"int8-lite",
            @"--root",ns(root_)] mutableCopy];
            if(!run(args,error)) return false;
        }
        if (compile && !s.modelLite && !run(@[@"python3",ns(root_+"/tools/fsr411/gen_fsr411_native.py"),@"--tier",ns(std::to_string(s.tier)),
            @"--preset",s.ultraPerformance?@"ultraperformance":@"normal",@"--profile",s.profile==Profile::Lossy?@"lossy":s.profile==Profile::Lossy2?@"lossy2":@"exact",
            @"--outdir",ns(dir)],error)) return false;
        auto manifest=json(dir+"/fsr411_native_manifest.json",error);
        if (!manifest || [manifest[@"abi_version"] unsignedIntValue]!=kAbiVersion
            || [manifest[@"parameter_size"] unsignedIntValue]!=sizeof(PassParams)) { if(error.empty()) error="native 4.1.1 ABI mismatch"; return false; }
        if(s.modelLite && s.profile==Profile::Int8LiteLossy && !s.ultraPerformance && s.tier<=2160 &&
           [manifest[@"lite_native_revision"] unsignedIntValue]!=3u) {
            error="Lite Lossy native border-bias revision mismatch; regenerate the model";return false;
        }
        if(s.modelLite && (![manifest[@"fsr_version"] isEqual:@"4.1.2"] ||
           ![manifest[@"profile"] isEqual:ns(profile_name(s.profile))] ||
           ![manifest[@"initializer_sha256"] isEqual:ns(sha256_bytes(s.initializer.contents,s.initializer.length))])) {
            error="Lite native initializer/profile cache mismatch; rebuild this profile";return false;
        }
        NSData *weights=[NSData dataWithContentsOfFile:ns(dir+"/fsr411_native_weights.bin")];
        NSData *params=[NSData dataWithContentsOfFile:ns(dir+"/fsr411_native_params.bin")];
        if (!weights.length || !params.length) { error="missing native 4.1.1 weights/parameters"; return false; }
        if(weights.length != [manifest[@"weights_bytes"] unsignedLongLongValue]) {
            error="native 4.1.1 weight cache is incomplete; regenerate this model";return false;
        }
        if(manifest[@"params_bytes"] && params.length != [manifest[@"params_bytes"] unsignedLongLongValue]) {
            error="native 4.1.1 parameter cache is incomplete; regenerate this model";return false;
        }
        if(s.modelLite && s.profile==Profile::Int8LiteLossy &&
           (![manifest[@"weights_sha256"] isEqual:ns(sha256_bytes(weights.bytes,weights.length))] ||
            ![manifest[@"params_sha256"] isEqual:ns(sha256_bytes(params.bytes,params.length))])) {
            error="Lite Lossy native data hash mismatch; regenerate this profile";return false;
        }
        s.nativeWeights=[device_ newBufferWithBytes:weights.bytes length:weights.length options:MTLResourceStorageModeShared];
        if (useSimd) {
            // Same element indices as the INT8 blob; bias words become unused
            // halves (biases are read as int32 from nativeWeights).
            std::vector<_Float16> widened(weights.length);
            const int8_t *bytes=(const int8_t *)weights.bytes;
            for (size_t i=0;i<widened.size();++i) widened[i]=(_Float16)bytes[i];
            s.halfWeights=[device_ newBufferWithBytes:widened.data() length:widened.size()*sizeof(_Float16) options:MTLResourceStorageModeShared];
            if (!s.halfWeights) { error="cannot allocate simd half weights"; return false; }
        }
        // Native sources include only the ABI header. Compile the saved source
        // as a real Metal library; no half-network substitution is possible.
        const char *file=useMpp?"fsr411_mpp.metal":useSimd?"fsr411_simd.metal":"fsr411_reference.metal";
        std::string sourcePath=root_+shaderPath+file;
        if(s.neuralTileSize) {
            const std::string gated=dir+"/tiled_"+kernels_label(kind)+".metal";
            if(compile && !run(@[@"python3",ns(root_+"/tools/fsr412/neural_tiling.py"),
                @"--source",ns(sourcePath),@"--out",ns(gated)],error)) return false;
            sourcePath=gated;
        }
        NSString *source=[NSString stringWithContentsOfFile:ns(sourcePath) encoding:NSUTF8StringEncoding error:nil];
        NSString *header=[NSString stringWithContentsOfFile:ns(root_+modelHeader) encoding:NSUTF8StringEncoding error:nil];
        if (!source || !header) { error="missing native 4.1.1 Metal source"; return false; }
        source=[source stringByReplacingOccurrencesOfString:@"#include \"fsr411_model.h\"" withString:header];
        NSError *e=nil; MTLCompileOptions *co=[MTLCompileOptions new];
        co.languageVersion=MTLLanguageVersion3_0;
        if(useMpp) if (@available(macOS 26.0,*)) co.languageVersion=MTLLanguageVersion4_0;
        const bool specialize=useMpp||useSimd;
        co.preprocessorMacros=@{@"FSR411_MAXW":@(s.tier*8/9),@"FSR411_MAXH":@(s.tier/2),
                               @"FSR411_SPECIALIZE":@(specialize)};
        id<MTLLibrary> lib=[device_ newLibraryWithSource:source options:co error:&e];
        if (!lib) { error=metal_error(e); return false; }
        if (useSimd && !verify_simd(lib,error)) return false;
        s.mppFeatures=useMpp?verify_mpp(lib,s.tier,s.neuralTileSize!=0):0;
        // Exact F(2x2,3x3) for all 3x3 blocks (CNB16, FNB32, CT32, FNB64, CT64)
        // that pass the per-pass lossless bound gate. DS blocks stay direct.
        const bool winogradDevice=useSimd && verify_winograd(lib);
        std::vector<_Float16> transformed;
        std::map<std::string,id<MTLComputePipelineState>> states;
        NSMutableDictionary *passes=[manifest[@"passes"] mutableCopy];
        if(s.externalPostCnb) {
            NSDictionary *post=manifest[@"auxiliary_passes"][@"post_cnb"];
            if(!post || ![post[@"output_offset_base"] isEqual:@"scratch_append"]) { error="missing native 4.1.1 POST CNB";return false; }
            if([post[@"scratch_append_bytes"] unsignedLongLongValue]!=s.scratchLayout.cacheBytes ||
               [post[@"scratch_append_alignment"] unsignedIntValue]!=256u ||
               ![post[@"kind"] isEqual:@"cnb"] || [post[@"input_slot"] unsignedIntValue]!=(s.modelLite?5u:13u) ||
               [post[@"output_slot"] unsignedIntValue]!=(s.modelLite?5u:13u) || post[@"skip_slot"] ||
               [post[@"before_stage"] unsignedIntValue]!=(s.modelLite?9u:26u)) {
                error="native 4.1.1 POST CNB layout mismatch";return false;
            }
            passes[@"13"]=post;
            s.scratchBytes=size_t(s.scratchLayout.allocationBytes);
        }
        for (NSString *key in passes) {
            NSDictionary *entry=passes[key]; NativePass np;
            NSDictionary *dispatch=useMpp?entry:useSimd?entry[@"simd"]:entry[@"reference"];
            if (!dispatch) { error="native 4.1.1 manifest predates the simd kernels; regenerate this model"; return false; }
            std::string name=utf8(useMpp?entry[@"kernel"]:dispatch[@"function"]);
            np.tileX=[dispatch[@"tile"][0] unsignedIntValue];np.tileY=[dispatch[@"tile"][1] unsignedIntValue];
            np.threads=[dispatch[@"threads"] unsignedIntValue];
            if(!np.tileX || !np.tileY || !np.threads || np.threads>1024) {error="invalid native dispatch geometry";return false;}
            if(useMpp) {
                const auto tuned=mpp_fast_dispatch(name.c_str(),np.tileX,np.tileY,np.threads,s.mppFeatures);
                if(tuned.feature) {
                    name=tuned.function;np.tileX=tuned.tileX;np.tileY=tuned.tileY;np.threads=tuned.threads;
                    ++s.mppFastPasses;
                }
            }
            np.offset=[entry[@"parameter_offset"] unsignedIntValue];
            if (np.offset+sizeof(PassParams)>params.length || kNative+np.offset+sizeof(PassParams)>8192) { error="native parameter region overflow"; return false; }
            memcpy(&np.parameters,(const uint8_t *)params.bytes+np.offset,sizeof(PassParams));
            if (useMpp && !s.ultraPerformance &&
                s.profile==(s.modelLite ? Profile::Int8Lite : Profile::ExactFast) &&
                mpp_tuning_enabled() && name.find("_coop_fast_") != std::string::npos &&
                ![entry[@"kind"] isEqual:@"ds"])
                np.fp32Epilogues=prove_fp32_epilogues(weights.bytes,weights.length,np.parameters,s.modelLite);
            const bool winogradWide = (name=="fsr411_simd_cnb" || name=="fsr411_simd_fnb32" || name=="fsr411_simd_ct32")
                && [dispatch[@"tile"][0] unsignedIntValue]==32 && [dispatch[@"tile"][1] unsignedIntValue]==4
                && [dispatch[@"threads"] unsignedIntValue]==128;
            const bool winogradNf64 = (name=="fsr411_simd_fnb64" || name=="fsr411_simd_ct64")
                && [dispatch[@"tile"][0] unsignedIntValue]==16 && [dispatch[@"tile"][1] unsignedIntValue]==4
                && [dispatch[@"threads"] unsignedIntValue]==128;
            if (winogradDevice && ([entry[@"kind"] isEqual:@"cnb"] || [entry[@"kind"] isEqual:@"fnb"] || [entry[@"kind"] isEqual:@"ct"])
                && (winogradWide || winogradNf64)) {
                uint32_t bound=0;
                if (prepare_simd_winograd_weights((const uint8_t *)weights.bytes,weights.length,np.parameters,transformed,&bound)) {
                    name+="_winograd";
                    np.winograd=true;
                    if (winogradNf64) np.threads=64u;
                } else fsr4_logf("FSR 4.1 simd: pass %s keeps direct 3x3 (Winograd bound %u >= 2^24 or invalid)",utf8(key).c_str(),bound);
            }
            if([key intValue]==13 && !s.modelLite && !post_cnb_tensors_match_layout(np.parameters,s.scratchLayout)) {
                error="native 4.1.1 POST CNB tensors do not match the scratch layout";return false;
            }
            // Shared entry names have different weights, strides and epilogues
            // for each logical pass. Dimensions remain per-frame parameters.
            const std::string pipelineKey=name+(specialize?"/"+utf8(key):"");
            if (!states.count(pipelineKey)) {
                auto pso=native_pipeline(lib,name,np,specialize,[key intValue]==13,
                    s.modelLite || useSimd || (useMpp && mpp_tuning_enabled()),useSimd || useMpp,error);
                if (!pso) return false;
                states.emplace(pipelineKey,pso);
            }
            np.pso=states.at(pipelineKey);
            if ([key intValue]==13) np.parameters.output.offset+=uint32_t(s.scratchLayout.cacheOffset);
            np.inputSlot=[entry[@"input_slot"] unsignedIntValue]; np.outputSlot=[entry[@"output_slot"] unsignedIntValue];
            np.hasSkip=entry[@"skip_slot"]!=nil; np.skipSlot=[entry[@"skip_slot"] unsignedIntValue];
            np.inputDispatch=[entry[@"dispatch_space"] isEqual:@"input"];
            if (np.inputSlot>=17 || np.outputSlot>=17 || np.skipSlot>=17 || !np.tileX || !np.tileY || !np.threads) { error="invalid native dispatch metadata"; return false; }
            s.native.emplace([key intValue],np);
        }
        // Keep both original pipelines available until the optional fused
        // pipeline has passed the same SIMD checks as the regular kernels.
        if (useMpp && supportsApple10_ && s.modelLite && s.profile == Profile::Int8Lite
            && !s.ultraPerformance && !s.neuralTileSize && (s.mppFeatures & kMppCnbDs16)
            && enabled_by_default("FSR4_LITE_FUSE_DS16") && s.native.count(1) && s.native.count(4)) {
            auto &cnb = s.native.at(1);
            const auto &ds = s.native.at(4);
            if ([passes[@"1"][@"kernel"] isEqual:@"fsr411_cnb_coop_chain_32x1"]
                && [passes[@"4"][@"kernel"] isEqual:@"fsr411_ds16"]
                && cnb.tileX == 32 && cnb.tileY == 2 && cnb.threads == 32
                && ds.tileX == 64 && ds.tileY == 1 && ds.threads == 128
                && !cnb.inputDispatch && !ds.inputDispatch && !cnb.hasSkip && !ds.hasSkip
                && cnb.inputSlot == 0 && cnb.outputSlot == 2 && ds.inputSlot == 2 && ds.outputSlot == 3
                && compatible_cnb_ds16(cnb.parameters, ds.parameters)) {
                std::string detail;
                auto fused = native_pipeline(lib, "fsr411_cnb_ds16", cnb, true, false, true, true, detail);
                if (fused) {
                    cnb.pso = fused;
                    cnb.fusedDs16 = true;
                    fsr4_logf("FSR Lite MPP: fused CNB + DS16");
                } else {
                    fsr4_logf("FSR Lite MPP: separate CNB and DS16 (%s)", detail.c_str());
                }
            }
        }
        if (useMpp && supportsApple10_ && !s.ultraPerformance && !s.neuralTileSize
            && s.profile == (s.modelLite ? Profile::Int8Lite : Profile::ExactFast)
            && (s.mppFeatures & kMppCnbRgHeads) && enabled_by_default("FSR4_RG_FUSE_HEADS")) s.mppLibrary = lib;
        // Legacy caches may omit a native pass and fall back to an imported
        // border-reading shader. Only elide pads on a fully native graph.
        s.nativeBordersUnused = s.externalPostCnb;
        for (int pass=1; pass <= (s.modelLite ? 4 : 12); ++pass)
            if (!s.native.count(pass)) s.nativeBordersUnused = false;
        if (!transformed.empty()) {
            s.winogradWeights=[device_ newBufferWithBytes:transformed.data() length:transformed.size()*sizeof(_Float16) options:MTLResourceStorageModeShared];
            if (!s.winogradWeights) { error="cannot allocate simd Winograd weights"; return false; }
            unsigned count=0; for (const auto &n:s.native) count+=n.second.winograd;
            fsr4_logf("FSR 4.1 simd: exact Winograd 3x3 in %u of %zu neural passes",count,s.native.size());
        }
        if(s.mppFastPasses) fsr4_logf("FSR INT8 MPP: register-only chains in %u of %zu neural passes",s.mppFastPasses,s.native.size());
        return s.nativeWeights && !s.native.empty();
    }
    #include "fsr412_session.inc"

    Session *ensure_session(int tier, const Fsr4InputPrepared &p, const Options &o, Kernels kind, std::string &error) {
        const bool portable=kind!=Kernels::Reference;
        const bool externalPost=portable || profile_is_lossy(o.profile);
        const std::string legacyKey="fsr411_"+std::to_string(tier)+"_di"+std::to_string(p.depthReversed)
            +"_lm"+std::to_string(p.lowResMV)+"_jm"+std::to_string(p.jitteredMV)+"_cs"+std::to_string(o.colorspace)
            +"_ae"+std::to_string(p.autoExposure)+"_o"+std::to_string(o.optimize)
            +(o.ultraPerformance?"_up1":"")+(o.profile==Profile::Lossy?"_lossy":o.profile==Profile::Lossy2?"_lossy2":o.profile==Profile::ExactFast?"_fast":"")
            +(externalPost?"_pc1":"")+(o.strictMath&&o.profile!=Profile::Exact?"_sm1":"");
        // Keep reference captures and existing no-compile bundles on their
        // appended-cache ABI. A separate key prevents mixing POST addresses.
        bool postCnbAlias=portable && o.optimize;
        const std::string qualitySuffix=o.temporalQuality?"_tq"+std::to_string(o.temporalQuality):"";
        const std::string suffix=kind==Kernels::Mpp?"_mpp":kind==Kernels::Simd?"_simd":kind==Kernels::Scalar?"_scalar":"_ref";
        if(postCnbAlias) {
            auto existing=sessions_.find(legacyKey+"_ca1"+qualitySuffix+suffix);
            if(existing!=sessions_.end()) return existing->second.get();
            if(!o.allowCompile) {
                // Pin an established fallback too: no disk polling or history
                // reset halfway through a stream when a cache build finishes.
                existing=sessions_.find(legacyKey+qualitySuffix+suffix);
                if(existing!=sessions_.end()) return existing->second.get();
                postCnbAlias=shader_bundle_files_ready(buildDir_+"/"+legacyKey+"_ca1"+qualitySuffix);
            }
        }
        const std::string key=legacyKey+(postCnbAlias?"_ca1":"")+qualitySuffix;
        const std::string cacheKey=key+suffix;
        auto existing=sessions_.find(cacheKey); if(existing!=sessions_.end()) return existing->second.get();
        if (o.allowCompile && !run(@[@"python3",ns(root_+"/tools/fsr411/compile_fsr411.py"),@"--root",ns(root_),@"--builddir",ns(buildDir_),
            @"--res",ns(std::to_string(tier)),@"--depth-inverted",ns(std::to_string(p.depthReversed)),
            @"--low-res-mv",ns(std::to_string(p.lowResMV)),@"--jittered-mv",ns(std::to_string(p.jitteredMV)),
            @"--colorspace",ns(std::to_string(o.colorspace)),@"--auto-exposure",ns(std::to_string(p.autoExposure)),
            @"--optimize",ns(std::to_string(o.optimize)),@"--ultra-performance",o.ultraPerformance?@"1":@"0",
            @"--profile",@(profile_name(o.profile)),@"--external-post-cnb",externalPost?@"1":@"0",
            @"--strict-math",o.strictMath&&o.profile!=Profile::Exact?@"1":@"0",
            @"--post-cnb-alias",postCnbAlias?@"1":@"0",
            @"--temporal-quality",ns(std::to_string(o.temporalQuality))],error)) return nullptr;
        auto manifest=json(buildDir_+"/"+key+"/bindings.json",error);
        if (!manifest || ![manifest[@"version"] isEqual:@"4.1.1"] || [manifest[@"order"] count]!=27) return nullptr;
        if([manifest[@"post_cnb_alias"] boolValue]!=postCnbAlias) {
            error="FSR 4.1.1 POST CNB shader key/layout mismatch";return nullptr;
        }
        auto s=std::make_unique<Session>(); s->key=cacheKey; s->tier=tier;
        s->postPixelsPerGroup=manifest[@"post_pixels_per_group"]?[manifest[@"post_pixels_per_group"] unsignedIntValue]:32;
        if(s->postPixelsPerGroup!=16 && s->postPixelsPerGroup!=32) {error="invalid POST dispatch geometry";return nullptr;}
        s->splitAutoExposure=[manifest[@"auto_exposure_dispatches"] unsignedIntValue]==2;
        s->ultraPerformance=o.ultraPerformance;s->externalPostCnb=externalPost;s->profile=o.profile;
        s->retrainedWeights=o.profile==Profile::Lossy2 && !o.ultraPerformance;
        s->temporalQuality=[manifest[@"temporal_quality"] boolValue];
        if([manifest[@"temporal_quality"] intValue]!=o.temporalQuality) {error="temporal quality shader/cache mismatch";return nullptr;}
        s->postCnbAlias=postCnbAlias;
        s->scratchBytes=[manifest[@"scratch_bytes"] unsignedLongLongValue];
        s->scratchLayout.arenaBytes=s->scratchLayout.allocationBytes=s->scratchBytes;
        if(externalPost) {
            if(!post_cnb_scratch_layout(uint32_t(tier),postCnbAlias,s->scratchLayout) ||
               s->scratchLayout.arenaBytes!=s->scratchBytes) {
                error="FSR 4.1.1 original scratch arena mismatch";return nullptr;
            }
            NSDictionary *layout=manifest[@"post_cnb_layout"];
            // Old append bundles did not carry layout metadata. New alias
            // bundles must state every byte range used by the host and POST.
            if(postCnbAlias && !layout) {error="missing POST CNB alias layout";return nullptr;}
            if(layout && (![layout isKindOfClass:[NSDictionary class]] ||
                ![layout[@"policy"] isEqual:postCnbAlias?@"alias_after_pass12_v1":@"append_v1"] ||
                [layout[@"arena_bytes"] unsignedLongLongValue]!=s->scratchLayout.arenaBytes ||
                [layout[@"source_plane_bytes"] unsignedLongLongValue]!=s->scratchLayout.sourcePlaneBytes ||
                [layout[@"offset"] unsignedLongLongValue]!=s->scratchLayout.cacheOffset ||
                [layout[@"bytes"] unsignedLongLongValue]!=s->scratchLayout.cacheBytes ||
                [layout[@"row_stride"] unsignedLongLongValue]!=s->scratchLayout.rowStride ||
                [layout[@"allocated_bytes"] unsignedLongLongValue]!=s->scratchLayout.allocationBytes ||
                ![layout[@"valid_after"] isEqual:@"post_cnb"] ||
                !layout[@"preserves_neural_intermediates_after_post"] ||
                [layout[@"preserves_neural_intermediates_after_post"] boolValue]==postCnbAlias)) {
                error="FSR 4.1.1 POST CNB layout metadata mismatch";return nullptr;
            }
        }
        NSData *init=[NSData dataWithContentsOfFile:ns(root_+initializerPath+
            (o.ultraPerformance?"initializers-ultraperformance.bin":"initializers.bin"))];
        if (init.length!=131072 || !s->scratchBytes) { error="missing real FSR 4.1.1 initializer"; return nullptr; }
        s->initializer=[device_ newBufferWithBytes:init.bytes length:init.length options:MTLResourceStorageModeShared];
        if (!s->initializer) { error="cannot allocate FSR 4.1.1 initializer"; return nullptr; }
        for (NSString *stage in manifest[@"order"]) s->order.push_back(utf8(stage));
        if(postCnbAlias) for(size_t index=0;index<s->order.size();++index) {
            const std::string expected=index==0?"pre":index==26?"post":
                std::string(index&1?"pad":"pass")+std::to_string(index/2);
            if(s->order[index]!=expected) {error="POST CNB alias requires the original graph order";return nullptr;}
        }
        if (externalPost && !load_native(*s,o.allowCompile,kind,error)) return nullptr;
        NSDictionary *entries=manifest[@"kernels"];
        const bool descriptorPso=kind==Kernels::Mpp && mpp_tuning_enabled();
        for (NSString *name in entries) {
            NSDictionary *entry=entries[name];
            // Native stages never execute the generated scalar shader. Avoid
            // compiling unused PSOs (and their large constant-folding graphs).
            const std::string stage=utf8(name);
            if (stage=="post_mpp") {
                if (!descriptorPso || !s->postCnbAlias || s->profile!=Profile::ExactFast ||
                    s->ultraPerformance || s->postPixelsPerGroup!=16) continue;
                Kernel k;
                std::string detail;
                if ([entry isKindOfClass:[NSDictionary class]] &&
                    load_kernel_entry(buildDir_+"/"+key,entry,stage,"FSR 4.1.1",
                                      "missing MPP POST threadgroup size",k,detail,true) &&
                    k.threads.width==256 && k.threads.height==1 && k.threads.depth==1 &&
                    k.pso.threadExecutionWidth==32 && k.pso.maxTotalThreadsPerThreadgroup>=256 &&
                    k.literalTables.length==640) {
                    s->kernels.emplace(stage,std::move(k));
                } else {
                    fsr4_logf("FSR 4.1.1: using the standard POST shader (%s)",
                              detail.empty()?"unsupported MPP POST pipeline or table":detail.c_str());
                }
                continue;
            }
            const int logical=stage.rfind("pass",0)==0?std::atoi(stage.c_str()+4):0;
            if(portable && logical && s->native.count(logical)) {s->kernels.emplace(stage,Kernel{});continue;}
            Kernel k;
            if(!load_kernel_entry(buildDir_+"/"+key,entry,stage,"FSR 4.1.1",
                                 "missing FSR 4.1.1 threadgroup size",k,error,descriptorPso)) return nullptr;
            s->kernels.emplace(stage,std::move(k));
        }
        for (const auto &name:s->order) if(!s->kernels.count(name)) { error="incomplete 4.1.1 graph: "+name; return nullptr; }
        if (!s->kernels.count("ae") || !s->kernels.count("rcas")) { error="missing 4.1.1 AE/RCAS kernels"; return nullptr; }
        if(s->splitAutoExposure && !s->kernels.count("ae_finalize")) {error="missing 4.1.1 AE final reduction";return nullptr;}
        auto result=s.get(); sessions_.emplace(cacheKey,std::move(s)); return result;
    }
    FrameSlot *acquire_slot(View &v, std::string &error) {
        for (auto &slot:v.slots) if(slot->retired()) {
            slot->busy=false;
            slot->resources.clear();
            slot->snapshot.reset();
            slot->stageProfiler=nullptr;
            return slot.get();
        }
        if (v.slots.size()>=32) { error="32 FSR frames are still in flight; wait for their command buffers"; return nullptr; }
        auto slot=std::make_unique<FrameSlot>();
        slot->constants=[device_ newBufferWithLength:FrameSlot::kSize options:MTLResourceStorageModeShared];
        slot->resources.reserve(40);
        if (!slot->constants) { error="cannot allocate per-frame FSR constants"; return nullptr; }
        memset(slot->constants.contents,0,FrameSlot::kSize);
        auto result=slot.get(); v.slots.push_back(std::move(slot)); return result;
    }
    template <typename T> static void put(FrameSlot &slot, NSUInteger offset, const T &value) {
        memcpy((uint8_t *)slot.constants.contents+offset,&value,sizeof(T));
    }
    static void fill_rg_constants(FrameSlot &slot, const fsr41x_rg::Geometry &rg,
                                  const Fsr4InputPrepared &p, const Tensor &postCnbOut,
                                  bool skip, uint32_t skipRuleMask) {
        const fsr41x_rg::RgMotionDisplayConstants motionDisplay{p.rw, p.rh, p.uw, p.uh};
        const fsr41x_rg::RgPrepareConstants prepare{p.rw, p.rh, p.preExposure, p.autoExposure ? 1u : 0u};
        const fsr41x_rg::RgHeadsConstants heads{rg.gw, rg.gh, postCnbOut.offset, postCnbOut.strideY};
        const fsr41x_rg::RgFinalConstants final{
            p.uw, p.uh, p.rw, p.rh,
            {p.jitter[0], p.jitter[1]}, {p.mvScale[0], p.mvScale[1]},
            {float(rg.iw) / float(p.rw) * rg.effectiveKu, float(rg.ih) / float(p.rh) * rg.effectiveKu},
            p.preExposure, p.previousPreExposure,
            (rg.ultraPerformance && !skip) ? 0.f : fsr41x_rg::kDefaultMotionClampGate,
            p.reset ? 1u : 0u, {p.jitterCancellation[0], p.jitterCancellation[1]}, p.mvW, p.mvH,
            rg.fastHistory ? fsr41x_rg::kFastHistoryStoreBias : 0.f, skipRuleMask
        };
        const fsr41x_rg::RgWarpConstants warp{
            rg.iw, rg.ih, p.rw, p.rh, {p.mvScale[0], p.mvScale[1]},
            {p.jitterCancellation[0], p.jitterCancellation[1]}, p.mvW, p.mvH, {0, 0}
        };
        put(slot, kRgMotionDisplay, motionDisplay);
        put(slot, kRgPrepare, prepare);
        put(slot, kRgHeads, heads);
        put(slot, kRgFinal, final);
        put(slot, kRgWarp, warp);
    }
    void fill_constants(FrameSlot &slot, const Session &s, const Fsr4InputPrepared &p, const TensorSizes &sizes,
                        const Fsr4InputRect *directOutput, bool rcas, float sharpness, float pixelFixFloor) {
        FrameConstants c={};
        c.inv_size[0]=1.f/p.alignedUW; c.inv_size[1]=1.f/p.alignedUH;
        c.scale[0]=float(p.alignedUW)/p.rw; c.scale[1]=float(p.alignedUH)/p.rh;
        c.inv_scale[0]=float(p.rw)/p.alignedUW; c.inv_scale[1]=float(p.rh)/p.alignedUH;
        c.tex_size[0]=p.alignedUW; c.tex_size[1]=p.alignedUH;
        c.max_renderSize[0]=p.maxInputWidth; c.max_renderSize[1]=p.maxInputHeight;
        memcpy(c.jitter,p.jitter,sizeof c.jitter); memcpy(c.mv_scale,p.mvScale,sizeof c.mv_scale);
        memcpy(c.jitterCancellation,p.jitterCancellation,sizeof c.jitterCancellation);
        c.width=p.alignedUW; c.height=p.alignedUH; c.width_lr=p.rw; c.height_lr=p.rh;
        c.reset=p.reset; c.preExposure=p.preExposure; c.previousPreExposure=p.previousPreExposure;
        c.rcas=rcas; c.sharpness=sharpness; c.pad=pixelFixFloor;
        if (directOutput) {
            c.outputOrigin[0]=directOutput->x; c.outputOrigin[1]=directOutput->y;
            c.outputExtent[0]=directOutput->width; c.outputExtent[1]=directOutput->height;
        }
        put(slot,0,c); put(slot,kTensor,sizes);
        SpdConstants ae={}; ae.mips=std::clamp(uint32_t(std::floor(std::log2(std::max(p.rw,p.rh)))),1u,12u);
        ae.groups=ceil_div(p.rw,64)*ceil_div(p.rh,64); ae.invInputSize[0]=1.f/p.rw; ae.invInputSize[1]=1.f/p.rh;
        ae.preExposure=p.preExposure; ae.validSize[0]=p.rw; ae.validSize[1]=p.rh; put(slot,kSpd,ae);
        RcasConstants rc={}; const float value=std::exp2(2.f*sharpness-2.f);
        memcpy(&rc.config[0],&value,sizeof value); const _Float16 half=(_Float16)value; uint16_t h;
        memcpy(&h,&half,sizeof h); rc.config[1]=uint32_t(h)|(uint32_t(h)<<16); rc.preExposure=p.preExposure; put(slot,kRcas,rc);
        for (const auto &item:s.native) {
            const auto &n=item.second; auto param=n.parameters;
            param.input.width=sizes.v[n.inputSlot][0]; param.input.height=sizes.v[n.inputSlot][1];
            param.output.width=sizes.v[n.outputSlot][0]; param.output.height=sizes.v[n.outputSlot][1];
            if (n.hasSkip) { param.skip.width=sizes.v[n.skipSlot][0]; param.skip.height=sizes.v[n.skipSlot][1]; }
            put(slot,kNative+n.offset,param);
        }
    }
    bool table(FrameSlot &slot, const std::string &name, std::string &error) {
        if(slot.tables.count(name)) return true;
        if (@available(macOS 26.0,*)) {
            MTL4ArgumentTableDescriptor *d=[MTL4ArgumentTableDescriptor new];
            d.maxBufferBindCount=16; d.maxTextureBindCount=16; d.maxSamplerStateBindCount=4; d.initializeBindings=YES;
            NSError *e=nil; auto t=[device_ newArgumentTableWithDescriptor:d error:&e];
            if (!t) { error=metal_error(e); return false; }
            slot.tables.emplace(name,t); return true;
        }
        error="Metal 4 argument tables unavailable"; return false;
    }
    bool native_table(FrameSlot &slot, int pass, std::string &error) {
        if(pass<0 || pass>=16) { error="native pass argument-table index out of range"; return false; }
        if(slot.nativeTables[pass]) return true;
        if (@available(macOS 26.0,*)) {
            MTL4ArgumentTableDescriptor *d=[MTL4ArgumentTableDescriptor new];
            d.maxBufferBindCount=16; d.maxTextureBindCount=16; d.maxSamplerStateBindCount=4; d.initializeBindings=YES;
            NSError *e=nil; auto t=[device_ newArgumentTableWithDescriptor:d error:&e];
            if (!t) { error=metal_error(e); return false; }
            slot.nativeTables[pass]=t; return true;
        }
        error="Metal 4 argument tables unavailable"; return false;
    }
    bool prepare_tables(FrameSlot &slot, const Session &s, const View &v, bool reducedGrid, std::string &error) {
        for (const auto &k:s.kernels) if(!table(slot,k.first,error)) return false;
        for (const auto &n:s.native) if(!native_table(slot,n.first,error)) return false;
        const char *names[]={"clearScratch","clearHistory","clearReprojected","clearRecurrent","initExposure","copyColor",
            "copyDepth","copyMotion","copyOutput","clearAtomic","clearLuma","clearLossyPlane","updateExposure","retire"};
        for (auto n:names) if(!table(slot,n,error)) return false;
        if (reducedGrid) {
            for (const char *name : {"rg_motion_display", "rg_prepare_color", "rg_heads", "rg_warp_features",
                                     "rg_final", "clearRgRec0", "clearRgRec1", "clearRgHeads"}) {
                if (!table(slot, name, error)) return false;
            }
        }
        if (slot.snapshot) {
            const char *snapshotNames[]={"snapshotColor","snapshotDepth","snapshotMotion","snapshotOutput","snapshotDone"};
            for (auto n:snapshotNames) if(!table(slot,n,error)) return false;
        }
        for (const auto &c:v.captures) if(!table(slot,"capture_"+c.first,error)) return false;
        return true;
    }
    void retain_resources(FrameSlot &slot,const Session &s,const View &v,const Frame &f, id<MTLBuffer> rgHeadsTable) {
        // The owner may resize on the next CPU encode while this frame is on
        // the GPU. Keep the old resources alive until its retirement token.
        const id resources[]={slot.constants,s.initializer,s.nativeWeights,s.halfWeights,s.winogradWeights,v.history,v.reprojected,v.recurrent,v.autoExposure,
            v.scratch,v.spdAtomic,v.spdAtomicTexture,v.luma,v.colorCopy,v.depthCopy,v.motionCopy,v.outputCopy,v.rcasTemp,v.lossyMotion,v.lossyPlane,
            f.color,f.depth,f.motion,f.output,f.exposure,exposureOne_,v.preparedColor,
            v.qualityPrevious,v.qualityCurrent,v.litePrevious,v.liteCurrent};
        for (id resource:resources) if(resource) slot.resources.push_back(resource);
        if (rgHeadsTable) {
            if (v.rgPreparedColor) slot.resources.push_back(v.rgPreparedColor);
            if (v.rgMotionRender) slot.resources.push_back(v.rgMotionRender);
            if (v.rgPreReproj) slot.resources.push_back(v.rgPreReproj);
            slot.resources.insert(slot.resources.end(), {v.rgHeads,
                                                        v.rgRecurrent[0], v.rgRecurrent[1], rgHeadsTable});
        }
        for(const auto &k:s.kernels) if(k.second.literalTables) slot.resources.push_back(k.second.literalTables);
        for (const auto &c:v.captures) slot.resources.push_back(c.second);
        if (slot.snapshot) {
            const auto &snapshot=*slot.snapshot;
            slot.resources.insert(slot.resources.end(), {snapshot.color,snapshot.depth,snapshot.motion,snapshot.output,snapshot.completion});
        }
    }
    static void clear_cached_residency(FrameSlot &slot) {
        if (!slot.residency) return;
        slot.residency = nil;
        slot.residencyKey.clear();
    }
    bool bind_residency(FrameSlot &slot,id cb,std::string &error) {
        if (@available(macOS 26.0,*)) {
            if (!slot.residency) {
                NSError *e=nil; slot.residency=[device_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
                if (!slot.residency) { error=metal_error(e); return false; }
            }
            // Order is stable (including literal tables and capture maps).
            // addAllocations accepts repeated entries, e.g. an aliased cache.
            if (slot.resources != slot.residencyKey) {
                [slot.residency removeAllAllocations];
                [slot.residency addAllocations:slot.resources.data() count:slot.resources.size()];
                [slot.residency commit];
                slot.residencyKey = slot.resources;
            }
            if (![cb respondsToSelector:@selector(useResidencySet:)]) { error="Metal 4 command buffer lacks residency API"; return false; }
            [cb useResidencySet:slot.residency]; return true;
        }
        error="Metal 4 residency unavailable"; return false;
    }
    static void barrier(id enc,bool m4) {
        if (m4) [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        else [(id<MTLComputeCommandEncoder>)enc memoryBarrierWithScope:MTLBarrierScopeBuffers|MTLBarrierScopeTextures];
    }
    static void queue_before(id enc) {
        [enc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch|MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    }
    static void queue_after(id enc) {
        [enc barrierAfterStages:MTLStageDispatch|MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
    }
    void bind_dense(id enc, bool m4, FrameSlot &slot, const std::string &tag,
                    std::initializer_list<BufferBinding> buffers, std::initializer_list<id<MTLTexture>> textures) {
        NSUInteger index = 0;
        if (m4) {
            id<MTL4ArgumentTable> t=slot.tables.at(tag);
            for(auto b:buffers) [t setAddress:b.buffer.gpuAddress+b.offset atIndex:index++];
            index=0; for(auto tx:textures) [t setTexture:tx.gpuResourceID atIndex:index++];
            [enc setArgumentTable:t];
        } else {
            auto ce=(id<MTLComputeCommandEncoder>)enc;
            for(auto b:buffers) [ce setBuffer:b.buffer offset:b.offset atIndex:index++];
            index=0; for(auto tx:textures) [ce setTexture:tx atIndex:index++];
        }
    }

    void rg_dispatch(id __strong &enc, bool m4, FrameSlot &slot, const std::string &name, id<MTLComputePipelineState> pso,
                     std::initializer_list<BufferBinding> buffers, std::initializer_list<id<MTLTexture>> textures,
                     uint32_t width, uint32_t height, uint32_t side, bool linear = false) {
        if (slot.stageProfiler) slot.stageProfiler->begin_stage(enc, pso==rgHeadsMppPso_?"rg_heads_mpp":name);
        bind_dense(enc, m4, slot, name, buffers, textures);
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(width, side), ceil_div(height, side), 1)
            threadsPerThreadgroup:linear ? MTLSizeMake(side * side, 1, 1) : MTLSizeMake(side, side, 1)];
        barrier(enc, m4);
        if (slot.stageProfiler) slot.stageProfiler->end_stage(enc);
    }

    void helper(id __strong &enc,bool m4,FrameSlot &slot,const std::string &tag,const std::string &name,
                std::initializer_list<BufferBinding> buffers,std::initializer_list<id<MTLTexture>> textures,MTLSize grid,
                bool publish=true) {
        if(slot.stageProfiler) slot.stageProfiler->begin_stage(enc,tag);
        bind_dense(enc, m4, slot, tag, buffers, textures);
        [enc setComputePipelineState:helpers_.at(name)];
        MTLSize threads=grid.height>1?MTLSizeMake(8,8,1):MTLSizeMake(std::min<NSUInteger>(256,grid.width),1,1);
        [enc dispatchThreads:grid threadsPerThreadgroup:threads];
        if(publish || slot.stageProfiler) barrier(enc,m4);
        if(slot.stageProfiler) slot.stageProfiler->end_stage(enc);
    }
    void clear_texture(id __strong &enc,bool m4,FrameSlot &s,const std::string &tag,id<MTLTexture> t,bool publish=true) {
        helper(enc,m4,s,tag,"fsr411_clear_texture",{},{t},MTLSizeMake(t.width,t.height,1),publish);
    }
    void clear_buffer(id __strong &enc,bool m4,FrameSlot &s,const std::string &tag,id<MTLBuffer> b,NSUInteger off) {
        uint32_t count=uint32_t(b.length/16); put(s,off,count);
        helper(enc,m4,s,tag,"fsr411_clear_buffer",{{b,0},{s.constants,off}},{},MTLSizeMake(count,1,1));
    }
    void copy(id __strong &enc,bool m4,FrameSlot &s,const std::string &tag,id<MTLTexture> from,id<MTLTexture> to,
              Fsr4InputRect rect,uint32_t x,uint32_t y,NSUInteger off,bool depth,bool publish=true) {
        RegionConstants r={{rect.x,rect.y,rect.width,rect.height},{x,y,0,0}}; put(s,off,r);
        helper(enc,m4,s,tag,depth?"fsr411_copy_depth":"fsr411_copy",{{s.constants,off}},{from,to},MTLSizeMake(rect.width,rect.height,1),publish);
    }
    // Records the shared scratch arena after a named stage (captureStages).
    void capture_scratch(id __strong &enc,bool m4,FrameSlot &slot,const View &view,const std::string &name) {
        const auto capture=view.captures.find(name);
        if (capture==view.captures.end()) return;
        const uint32_t count=uint32_t(view.scratch.length/16);
        put(slot,kCapture,count);
        helper(enc,m4,slot,"capture_"+name,"fsr411_snapshot",
               {{view.scratch,0},{capture->second,0},{slot.constants,kCapture}},{},MTLSizeMake(count,1,1));
    }
    static KernelTextureBinding kernel_texture_kind(const std::string &name) {
        if(name=="r_input_color") return KernelTextureBinding::InputColor;
        if(name=="r_prepared_color" || name=="rw_prepared_color") return KernelTextureBinding::PreparedColor;
        if(name=="r_depth") return KernelTextureBinding::Depth;
        if(name=="r_velocity") return KernelTextureBinding::Motion;
        if(name=="r_input_exposure") return KernelTextureBinding::InputExposure;
        if(name=="r_auto_exposure_texture" || name=="rw_auto_exposure_texture") return KernelTextureBinding::AutoExposure;
        if(name=="rw_spd_global_atomic") return KernelTextureBinding::SpdAtomicTexture;
        if(name=="rw_autoexp_mip_5") return KernelTextureBinding::Luma;
        if(name=="r_recurrent_0" || name=="rw_recurrent_0") return KernelTextureBinding::Recurrent;
        if(name=="r_history_color" || name=="rw_history_color") return KernelTextureBinding::History;
        if(name=="r_reprojected_color" || name=="rw_reprojected_color") return KernelTextureBinding::Reprojected;
        if(name=="rw_mlsr_output_color") return KernelTextureBinding::MlsrOutput;
        if(name=="r_rcas_input") return KernelTextureBinding::RcasInput;
        if(name=="rw_rcas_output") return KernelTextureBinding::RcasOutput;
        return KernelTextureBinding::Unknown;
    }
    static bool kernel_buffer_kind(const std::string &stage,const std::string &name,KernelBufferBinding &kind) {
        kind=KernelBufferBinding::Unknown;
        if(name=="ScratchBuffer") kind=KernelBufferBinding::Scratch;
        else if(name=="Fsr411Tables" || name=="Fsr411MppWeights") kind=KernelBufferBinding::LiteralTables;
        else if(name=="Fsr411LossyConstants") kind=KernelBufferBinding::LossyConstants;
        else if(name=="Fsr411LossyMotion") kind=KernelBufferBinding::LossyMotion;
        else if(name=="Fsr411LossyPlane") kind=KernelBufferBinding::LossyPlane;
        else if(name=="Fsr411QualityConstants") kind=KernelBufferBinding::QualityConstants;
        else if(name=="Fsr411QualityPrevious") kind=KernelBufferBinding::QualityPrevious;
        else if(name=="Fsr411QualityCurrent") kind=KernelBufferBinding::QualityCurrent;
        else if(name=="Fsr412LossyConstants") kind=KernelBufferBinding::LiteLossyConstants;
        else if(name=="Fsr412LossyMotion") kind=KernelBufferBinding::LiteLossyMotion;
        else if(name=="Fsr412LossyPrevious") kind=KernelBufferBinding::LiteLossyPrevious;
        else if(name=="Fsr412LossyCurrent") kind=KernelBufferBinding::LiteLossyCurrent;
        else if(name=="InitializerBuffer" || name=="t18_initializer") kind=KernelBufferBinding::Initializer;
        else if(name=="MLSR_Optimized_Constants") {
            const bool frameStage =
                stage=="pre" || stage=="pre_rg_direct" || stage=="pre_direct" || stage=="pre_wide" || stage=="pre_tile" || stage=="pre_reuse" || stage=="pre_reuse_tile" || stage=="prepare_color" ||
                stage=="post" || stage=="post_direct" || stage=="post_wide" || stage=="post_mpp" ||
                stage=="post_direct_mpp" || stage=="post_wide_mpp" || stage=="post_dense" || stage=="post_tile" ||
                stage=="post_full" || stage=="post_full_tile" ||
                stage=="post_reuse" || stage=="post_reuse_tile";
            kind=frameStage?KernelBufferBinding::FrameConstants:KernelBufferBinding::TensorConstants;
        }
        else if(name=="CsTensorSizes") kind=KernelBufferBinding::TensorConstants;
        else if(name=="AutoExposureSPDConstants") kind=KernelBufferBinding::SpdConstants;
        else if(name=="cbRCAS") kind=KernelBufferBinding::RcasConstants;
        else if(name=="rw_spd_global_atomic_atomic") kind=KernelBufferBinding::SpdAtomicBuffer;
        return kind!=KernelBufferBinding::Unknown;
    }
    id<MTLTexture> bind_texture(KernelTextureBinding kind,const Bindings &b) {
        switch(kind) {
        case KernelTextureBinding::InputColor: return b.color;
        case KernelTextureBinding::PreparedColor: return b.view->preparedColor;
        case KernelTextureBinding::Depth: return b.depth;
        case KernelTextureBinding::Motion: return b.motion;
        case KernelTextureBinding::InputExposure: return b.exposure;
        case KernelTextureBinding::AutoExposure: return b.view->autoExposure;
        case KernelTextureBinding::SpdAtomicTexture: return b.view->spdAtomicTexture;
        case KernelTextureBinding::Luma: return b.view->luma;
        case KernelTextureBinding::Recurrent: return b.recurrent ?: b.view->recurrent;
        case KernelTextureBinding::History: return b.history ?: b.view->history;
        case KernelTextureBinding::Reprojected: return b.reprojected ?: b.view->reprojected;
        case KernelTextureBinding::MlsrOutput: return b.rcas?b.view->rcasTemp:b.output;
        case KernelTextureBinding::RcasInput: return b.rcasInput ?: b.view->rcasTemp;
        case KernelTextureBinding::RcasOutput: return b.output;
        case KernelTextureBinding::Unknown: break;
        }
        [NSException raise:@"FSR411Binding" format:@"Unknown texture binding %u",unsigned(kind)]; return nil;
    }
    BufferBinding bind_buffer(KernelBufferBinding kind,id<MTLBuffer> literalTables,FrameSlot &slot,const Session &s,const Bindings &b) {
        switch(kind) {
        case KernelBufferBinding::Scratch: return {b.view->scratch,0};
        case KernelBufferBinding::LiteralTables: return {literalTables,0};
        case KernelBufferBinding::LossyConstants: return {slot.constants,kLossy};
        case KernelBufferBinding::LossyMotion: return {b.view->lossyMotion,0};
        case KernelBufferBinding::LossyPlane: return {b.view->lossyPlane,0};
        case KernelBufferBinding::QualityConstants: return {slot.constants,kQuality};
        case KernelBufferBinding::QualityPrevious: return {b.view->qualityPrevious,0};
        case KernelBufferBinding::QualityCurrent: return {b.view->qualityCurrent,0};
        case KernelBufferBinding::LiteLossyConstants: return {slot.constants,kLiteLossy};
        case KernelBufferBinding::LiteLossyMotion: return {b.view->lossyMotion,0};
        case KernelBufferBinding::LiteLossyPrevious: return {b.view->litePrevious,0};
        case KernelBufferBinding::LiteLossyCurrent: return {b.view->liteCurrent,0};
        case KernelBufferBinding::Initializer: return {s.initializer,0};
        case KernelBufferBinding::FrameConstants: return {slot.constants,0};
        case KernelBufferBinding::TensorConstants: return {slot.constants,kTensor};
        case KernelBufferBinding::SpdConstants: return {slot.constants,kSpd};
        case KernelBufferBinding::RcasConstants: return {slot.constants,kRcas};
        case KernelBufferBinding::SpdAtomicBuffer: return {b.view->spdAtomic,0};
        case KernelBufferBinding::Unknown: break;
        }
        [NSException raise:@"FSR411Binding" format:@"Unknown buffer binding %u",unsigned(kind)]; return {nil,0};
    }
    bool lite_pre_tile_fits(const Session &s,const Fsr4InputPrepared &p) const {
        if (!s.preTileSide || !preTileEnabled_) return false;
        // See pre_opt.pre_tile: both footprints fit a single 16x16 tile.
        const float maxInvScale = float(s.preTileSide - 3u) / 18.f;
        return float(p.rw)/p.alignedUW <= maxInvScale && float(p.rh)/p.alignedUH <= maxInvScale &&
               std::abs(p.jitter[0]) <= 1.f && std::abs(p.jitter[1]) <= 1.f;
    }
    // Confirmed on M5 at 4K; the same tile was slower at 1080p.
    bool rg_inline_color_enabled(uint32_t outputWidth) const {
        const char *forced = std::getenv("FSR4_RG_INLINE_COLOR");
        return forced && *forced ? *forced != '0' : supportsApple10_ && outputWidth > 2560u;
    }
    bool lite_post_tile_enabled() const {
        const char *forced = std::getenv("FSR4_LITE_POST_TILE");
        return forced && *forced ? *forced != '0' : supportsApple10_;
    }
    // The FSR 4.1.2 tiled POST covers every colour tap only while
    // ceil(32 * inv_scale) + 6 fits its tile (tools/fsr412/optimization.py);
    // the same float expression as the shader, from the uploaded constants.
    // Its 28x28 threadgroup tile is faster on Apple10 (M5) but costs
    // occupancy on Apple8 (M2 Max 4K: POST 1.17 -> 1.60 ms), so other
    // families keep the untiled POST unless FSR4_LITE_POST_TILE=1. Both
    // pipelines are byte-identical.
    bool lite_post_tile_fits(const Session &s,const Fsr4InputPrepared &p) const {
        if (!s.modelLite || !s.postTileSide || !lite_post_tile_enabled()) return false;
        const float inv[2]={float(p.rw)/p.alignedUW,float(p.rh)/p.alignedUH};
        for(float v:inv) if(!(v>0.f) || std::ceil(v*32.f)+6.f>float(s.postTileSide)) return false;
        return true;
    }
    void dispatch(id __strong &enc,bool m4,FrameSlot &slot,const Session &s,const std::string &name,MTLSize groups,const Bindings &b,bool publish=true) {
        if(slot.stageProfiler) {
            const std::string profiled =
                (name=="pre_rg_direct" || name=="pre_tile" || name=="pre_direct" || name=="pre_wide" || name=="pre_reuse" || name=="pre_reuse_tile") ? "pre" :
                (name=="post_tile" || name=="post_direct" || name=="post_wide" || name=="post_full" || name=="post_full_tile" ||
                 name=="post_reuse" || name=="post_reuse_tile") ? "post" : name;
            slot.stageProfiler->begin_stage(enc, profiled);
        }
        const auto &k=s.kernels.at(name);
        if(m4) {
            id<MTL4ArgumentTable> t=slot.tables.at(name);
            for(const auto &bb:k.buffers) {auto binding=bind_buffer(bb.kind,k.literalTables,slot,s,b); [t setAddress:binding.buffer.gpuAddress+binding.offset atIndex:bb.index];}
            for(const auto &tx:k.textures) [t setTexture:bind_texture(tx.kind,b).gpuResourceID atIndex:tx.index];
            for(const auto &sm:k.samplers) [t setSamplerState:sampler_.gpuResourceID atIndex:sm];
            [enc setArgumentTable:t];
        } else {
            auto ce=(id<MTLComputeCommandEncoder>)enc;
            for(const auto &bb:k.buffers) {auto binding=bind_buffer(bb.kind,k.literalTables,slot,s,b); [ce setBuffer:binding.buffer offset:binding.offset atIndex:bb.index];}
            for(const auto &tx:k.textures) [ce setTexture:bind_texture(tx.kind,b) atIndex:tx.index];
            for(const auto &sm:k.samplers) [ce setSamplerState:sampler_ atIndex:sm];
        }
        [enc setComputePipelineState:k.pso]; [enc dispatchThreadgroups:groups threadsPerThreadgroup:k.threads];
        if(publish || slot.stageProfiler) barrier(enc,m4);
        if(slot.stageProfiler) slot.stageProfiler->end_stage(enc);
    }
    void dispatch_native(id __strong &enc,bool m4,FrameSlot &slot,const Session &s,int pass,const View &v,const TensorSizes &sizes) {
        if(slot.stageProfiler) slot.stageProfiler->begin_stage(enc,pass==13?"post_cnb":"pass"+std::to_string(pass));
        const auto &n=s.native.at(pass); const unsigned shape=n.inputDispatch?n.inputSlot:n.outputSlot;
        uint32_t width=sizes.v[shape][0],height=sizes.v[shape][1];
        if(m4) {
            if(pass<0 || pass>=16 || !slot.nativeTables[pass])
                [NSException raise:@"FSR411Binding" format:@"Missing native argument table %d",pass];
            id<MTL4ArgumentTable> t=slot.nativeTables[pass];
            [t setAddress:v.scratch.gpuAddress atIndex:0]; [t setAddress:s.nativeWeights.gpuAddress atIndex:1];
            [t setAddress:slot.constants.gpuAddress+kNative+n.offset atIndex:2];
            if (n.fusedDs16) [t setAddress:slot.constants.gpuAddress+kNative+s.native.at(4).offset atIndex:3];
            if (s.halfWeights) [t setAddress:s.halfWeights.gpuAddress atIndex:3];
            if (n.winograd) [t setAddress:s.winogradWeights.gpuAddress atIndex:4];
            if (s.neuralTileSize) [t setAddress:slot.constants.gpuAddress+kNeuralTile+n.offset atIndex:5];
            [enc setArgumentTable:t];
        } else {
            auto ce=(id<MTLComputeCommandEncoder>)enc;
            [ce setBuffer:v.scratch offset:0 atIndex:0]; [ce setBuffer:s.nativeWeights offset:0 atIndex:1];
            [ce setBuffer:slot.constants offset:kNative+n.offset atIndex:2];
            if (n.fusedDs16) [ce setBuffer:slot.constants offset:kNative+s.native.at(4).offset atIndex:3];
            if (s.halfWeights) [ce setBuffer:s.halfWeights offset:0 atIndex:3];
            if (n.winograd) [ce setBuffer:s.winogradWeights offset:0 atIndex:4];
            if (s.neuralTileSize) [ce setBuffer:slot.constants offset:kNeuralTile+n.offset atIndex:5];
        }
        [enc setComputePipelineState:n.pso];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(width,n.tileX),ceil_div(height,n.tileY),1)
            threadsPerThreadgroup:MTLSizeMake(n.threads,1,1)]; barrier(enc,m4);
        if(slot.stageProfiler) slot.stageProfiler->end_stage(enc);
    }
};
} // namespace fsr411

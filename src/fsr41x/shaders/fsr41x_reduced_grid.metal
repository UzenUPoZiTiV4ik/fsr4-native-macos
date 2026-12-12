// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

constant bool kDepth5Tap [[function_constant(0)]];
constant bool kHistory5Tap [[function_constant(1)]];
constant bool kSkippedFrame [[function_constant(2)]];
constant bool kUseColorTile [[function_constant(3)]];
constant bool kInvertedDepth [[function_constant(4)]];
constant bool kLowResMV [[function_constant(5)]];
constant bool kJitteredMV [[function_constant(6)]];
constant bool kAutoExposure [[function_constant(7)]];
constant bool kRcas [[function_constant(8)]];
constant bool kUsePreTonemapped [[function_constant(9)]];
constant bool kNonLinear [[function_constant(10)]];
constant bool kSkipParticleRule [[function_constant(11)]];
constant bool kLiteDepth [[function_constant(13)]];
constant bool kInlineResolve [[function_constant(12)]];

struct RgMotionDisplayConstants {
    uint renderWidth;
    uint renderHeight;
    uint outputWidth;
    uint outputHeight;
};

struct RgPrepareConstants {
    uint renderWidth;
    uint renderHeight;
    float preExposure;
    uint autoExposure;
};

struct RgHeadsConstants {
    uint gridWidth;
    uint gridHeight;
    uint scratchBaseByte;
    uint scratchRowBytes;
};

struct RgHeadsTable {
    float4 weights[128];
    int biases[32];
    float scaleLog2E;
    uint pad[3];
};

struct RgFinalConstants {
    uint outputWidth;
    uint outputHeight;
    uint renderWidth;
    uint renderHeight;
    float2 jitter;
    float2 mvScale;
    float2 kuScale;
    float preExposure;
    float previousPreExposure;
    float motionClampGate;
    uint reset;
    float2 jitterCancel;
    uint mvWidth;
    uint mvHeight;
    float historyStoreBias;
    uint skipRuleMask;
};

struct RgWarpConstants {
    uint gridOutWidth;
    uint gridOutHeight;
    uint renderWidth;
    uint renderHeight;
    float2 mvScale;
    float2 jitterCancel;
    uint mvWidth;
    uint mvHeight;
    uint pad[2];
};

static_assert(sizeof(RgMotionDisplayConstants) == 16, "motion display ABI");
static_assert(sizeof(RgPrepareConstants) == 16, "prepare ABI");
static_assert(sizeof(RgHeadsConstants) == 16, "heads ABI");
static_assert(sizeof(RgHeadsTable) == 2192, "CT2D table ABI");
static_assert(sizeof(RgFinalConstants) == 80, "final ABI");
static_assert(sizeof(RgWarpConstants) == 48, "warp ABI");

constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);

static float3 tm(float3 color, float gain) {
    return max(log2(max(color * gain, 0.0f) + 1.0f) * 0.08137547969818115234375f, 0.0f);
}

static float3 itm(float3 color) {
    return max((exp2(max(color, 0.0f) * 12.28870391845703125f) - 1.0f)
               * 0.006666666828095912933349609375f, 0.0f);
}

static float loadExposure(bool automatic, texture2d<float, access::read> input,
                          texture2d<float, access::read> internal) {
    float exposure = automatic ? internal.read(uint2(0)).x : input.read(uint2(0)).x;
    return !automatic && exposure == 0.0f ? 1.0f : exposure;
}

// Beta 3 MVD: downsample display-resolution motion vectors to render size so stock
// AMD PRE runs with LOW_RES_MV=1 while keeping exact UV scaling via mv_scale.
kernel void fsr41x_rg_motion_display(
    constant RgMotionDisplayConstants &c [[buffer(0)]],
    texture2d<float, access::read> r_mv_display [[texture(0)]],
    texture2d<float, access::write> rw_mv_render [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= uint2(c.renderWidth, c.renderHeight))) return;
    float2 outSize = float2(c.outputWidth, c.outputHeight);
    float2 renderSize = float2(c.renderWidth, c.renderHeight);
    uint2 src = clamp(uint2((float2(gid) + 0.5f) * outSize / renderSize),
                      uint2(0), uint2(c.outputWidth, c.outputHeight) - 1u);
    rw_mv_render.write(float4(r_mv_display.read(src).xy, 0.0f, 0.0f), gid);
}

kernel void fsr41x_rg_prepare_color(
    constant RgPrepareConstants &c [[buffer(0)]],
    texture2d<float, access::read> r_input_color [[texture(0)]],
    texture2d<float, access::read> r_input_exposure [[texture(1)]],
    texture2d<float, access::read> r_auto_exposure [[texture(2)]],
    texture2d<float, access::write> rw_prepared_color [[texture(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= uint2(c.renderWidth, c.renderHeight))) return;
    float exposure = loadExposure(c.autoExposure != 0, r_input_exposure, r_auto_exposure);
    float gain = (exposure / c.preExposure) * 150.0f;
    float3 color = tm(r_input_color.read(gid).rgb, gain);
    // Only the pre-tonemapped final variant uses this RGBA16F cache.
    rw_prepared_color.write(float4(color, 1.0f), gid);
}

kernel void fsr41x_rg_heads(
    constant RgHeadsConstants &c [[buffer(0)]],
    constant RgHeadsTable &tbl [[buffer(1)]],
    device const uint *scratch [[buffer(2)]],
    texture2d<float, access::write> rw_recurrent [[texture(0)]],
    texture2d<float, access::write> rw_heads [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint2 outSize = uint2(c.gridWidth, c.gridHeight) * 2u;
    if (any(gid >= outSize)) return;
    uint2 cell = gid >> 1u;
    uint pk = (gid.x & 1u) | ((gid.y & 1u) << 1u);
    uint index = (c.scratchBaseByte + cell.y * c.scratchRowBytes + cell.x * 16u) >> 2u;
    uint4 packed = *reinterpret_cast<device const packed_uint4 *>(scratch + index);
    float4 v0 = float4(as_type<char4>(packed.x));
    float4 v1 = float4(as_type<char4>(packed.y));
    float4 v2 = float4(as_type<char4>(packed.z));
    float4 v3 = float4(as_type<char4>(packed.w));

    constant float4 *weights = tbl.weights + pk * 32u;
    constant int *biases = tbl.biases + pk * 8u;
    float raw[8];
    #pragma clang loop unroll(full)
    for (uint ch = 0; ch < 8; ++ch) {
        constant float4 *w = weights + ch * 4u;
        raw[ch] = float(biases[ch]) + dot(v0, w[0]) + dot(v1, w[1])
                + dot(v2, w[2]) + dot(v3, w[3]);
    }
    float4 rec = float4(raw[0], raw[1], raw[2], raw[3]);
    float4 heads = float4(raw[4], raw[5], raw[6], raw[7]);
    // Let the texture unit round directly to UNorm8 / RGBA16F. Explicit half
    // conversion changes the stored bits of both outputs on Apple GPUs.
    rw_recurrent.write(1.0f / (1.0f + exp2(rec * -tbl.scaleLog2E)), gid);
    rw_heads.write(heads * tbl.scaleLog2E, gid);
}

static int2 renderPixel(float2 pos, float2 scale) {
    return int2(rint((scale * 0.5f - 0.5f) + scale * pos));
}

static float loadDepth(texture2d<float, access::read> depth, int2 pos, int2 renderMax,
                       threadgroup const float (*tile)[16], int2 origin) {
    // HLSL Texture2D.Load returns zero outside, also for a tiled depth lookup.
    if (any(pos < 0) || any(pos > renderMax)) return 0.0f;
    int2 offset = pos - origin;
    return tile ? tile[offset.y][offset.x] : depth.read(uint2(pos)).x;
}

static int2 dilatedPixel(texture2d<float, access::read> depth, float2 pos,
                         float2 scale, int2 renderMax, threadgroup const float (*tile)[16], int2 origin) {
    int2 center = renderPixel(pos, scale);
    int2 lo = renderPixel(pos - 1.0f, scale);
    int2 hi = renderPixel(pos + 1.0f, scale);
    if (kLiteDepth && kDepth5Tap && kInvertedDepth && !kUseColorTile) {
        // Preserve the original x-major order on ties. Invalid taps have
        // depth zero, and the center wins unless a corner is strictly nearer.
        float dc = loadDepth(depth, center, renderMax, nullptr, origin);
        float4 z = float4(loadDepth(depth, lo, renderMax, nullptr, origin),
                          loadDepth(depth, int2(lo.x, hi.y), renderMax, nullptr, origin),
                          loadDepth(depth, int2(hi.x, lo.y), renderMax, nullptr, origin),
                          loadDepth(depth, hi, renderMax, nullptr, origin));
        float2 columns = max(z.xz, z.yw);
        bool right = columns.y > columns.x;
        bool bottom = right ? z.w > z.z : z.y > z.x;
        int2 winner = int2(right ? hi.x : lo.x, bottom ? hi.y : lo.y);
        return max(columns.x, columns.y) > dc ? winner : center;
    }
    int2 best = center;
    float nearest = loadDepth(depth, center, renderMax, tile, origin);
    int3 xs = int3(lo.x, center.x, hi.x);
    int3 ys = int3(lo.y, center.y, hi.y);
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            if ((x == 1 && y == 1) || (kDepth5Tap && (x == 1 || y == 1))) continue;
            int2 samplePos = int2(xs[x], ys[y]);
            float value = loadDepth(depth, samplePos, renderMax, tile, origin);
            if (kInvertedDepth ? value > nearest : value < nearest) {
                best = samplePos;
                nearest = value;
            }
        }
    }
    return best;
}

struct Reprojection {
    float2 mv;
    float2 pos;
    int2 pixel;
    bool valid;
    bool inside;
    bool zeroMotion;
};

static int2 motionPixelForRender(int2 renderPx, int2 renderSize, int2 mvSize) {
    if (kLowResMV) return renderPx;
    return clamp(int2((float2(renderPx) + 0.5f) * float2(mvSize) / float2(renderSize)), int2(0), mvSize - 1);
}

static float2 sampleMotion(texture2d<float, access::read> vectors, int2 pixel, int2 mvSize,
                           float2 mvScale, float2 jitterCancel) {
    bool inVectors = all(pixel >= 0) && all(pixel < mvSize);
    float2 mv = inVectors ? vectors.read(uint2(pixel)).xy * mvScale : float2(0.0f);
    if (kJitteredMV) mv -= jitterCancel;
    return mv;
}

template<bool applyDeadzone, bool useDepthDilation>
static Reprojection reproject(texture2d<float, access::read> vectors,
                              texture2d<float, access::read> depth, float2 pos,
                              float2 outSize, int2 renderSize, int2 mvSize,
                              int2 highResPixel, float2 mvScale, float2 jitterCancel,
                              threadgroup const float (*tile)[16] = nullptr, int2 origin = int2(0)) {
    int2 pixel = highResPixel;
    int2 mvCoord = highResPixel;
    if (useDepthDilation) {
        pixel = dilatedPixel(depth, pos, float2(renderSize) / outSize, renderSize - 1, tile, origin);
        mvCoord = motionPixelForRender(pixel, renderSize, mvSize);
    }
    float2 mv = sampleMotion(vectors, mvCoord, mvSize, mvScale, jitterCancel);
    // Bit-level finite test stays intact under MTLMathModeFast.
    bool finiteMv = all((as_type<uint2>(mv) & 0x7f800000u) != 0x7f800000u);
    bool valid = finiteMv && all(mv <= 1e6f);
    if (!valid) mv = float2(0.0f);
    float2 clean = applyDeadzone ? select(mv, float2(0.0f), abs(mv) <= 0.03125f / outSize) : mv;
    float2 historyPos = clean * outSize + pos;
    bool inside = valid && all(historyPos >= 0.0f) && all(historyPos <= outSize - 1.0f);
    return {mv, historyPos, pixel, valid, inside, all(clean == 0.0f)};
}

kernel void fsr41x_rg_warp_features(
    constant RgWarpConstants &c [[buffer(0)]],
    texture2d<float, access::read> r_mv [[texture(0)]],
    texture2d<float, access::read> r_depth [[texture(1)]],
    texture2d<float, access::sample> r_recurrent [[texture(2)]],
    texture2d<float, access::write> rw_recurrent [[texture(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(c.gridOutWidth, c.gridOutHeight);
    if (any(gid >= size)) return;
    float2 outSize = float2(size);
    float2 pos = float2(gid);
    int2 renderSize = int2(c.renderWidth, c.renderHeight);
    int2 renderMax = renderSize - 1;
    int2 mvSize = int2(c.mvWidth, c.mvHeight);
    float2 scale = float2(renderSize) / outSize;
    Reprojection hp = reproject<false, true>(r_mv, r_depth, pos, outSize, renderSize,
                                             mvSize, int2(0), c.mvScale, c.jitterCancel);

    // Beta 2 UF + UFF: detect cells uncovered by a nearer moving occluder and
    // fill recurrent features from just past the uncovered strip when possible.
    bool cov = false;
    float2 hm = float2(0.0f);
    float2 fp = hp.pos;
    bool fok = false;
    if (hp.inside) {
        float dX = loadDepth(r_depth, hp.pixel, renderMax, nullptr, int2(0));
        float R = max(8.0f * outSize.x / 3840.0f, 2.0f);
        float mvThresh = 0.5f * outSize.x / 3840.0f;
        #pragma clang loop unroll(full)
        for (int ci = 0; ci < 5; ++ci) {
            float2 o = ci == 0 ? float2(0.0f)
                     : ci == 1 ? float2(R, 0.0f)
                     : ci == 2 ? float2(-R, 0.0f)
                     : ci == 3 ? float2(0.0f, R)
                               : float2(0.0f, -R);
            float2 src = ci == 0 ? hp.pos : pos + o;
            int2 mt = clamp(renderPixel(src, scale), int2(0), renderMax);
            float2 m2 = sampleMotion(r_mv, motionPixelForRender(mt, renderSize, mvSize),
                                     mvSize, c.mvScale, c.jitterCancel);
            if (any(abs((m2 - hp.mv) * outSize) > mvThresh)) {
                int2 qt = renderPixel(hp.pos - m2 * outSize, scale);
                if (all(qt >= 0) && all(qt <= renderMax)) {
                    float2 m3 = sampleMotion(r_mv, motionPixelForRender(qt, renderSize, mvSize),
                                             mvSize, c.mvScale, c.jitterCancel);
                    float dq = r_depth.read(uint2(qt)).x;
                    bool nr = kInvertedDepth ? (dq > dX * 1.02f) : ((1.0f - dq) > (1.0f - dX) * 1.02f);
                    bool hit = nr && all(abs((m3 - m2) * outSize) <= mvThresh);
                    if (hit && !cov) hm = m2;
                    cov = cov || hit;
                }
            }
        }
        if (cov) {
            constexpr float kUffMargin = 1.5f;
            float2 rel = (hm - hp.mv) * outSize;
            float L = length(rel);
            float2 st = rel * ((L + kUffMargin) / max(L, 1e-3f));
            #pragma clang loop unroll(full)
            for (int k = 0; k < 2; ++k) {
                float2 p = hp.pos + (k == 0 ? st : -st);
                if (!fok && all(p >= 0.0f) && all(p <= outSize - 1.0f)) {
                    int2 qt = renderPixel(p - hm * outSize, scale);
                    bool occ = false;
                    if (all(qt >= 0) && all(qt <= renderMax)) {
                        float2 m3 = sampleMotion(r_mv, motionPixelForRender(qt, renderSize, mvSize),
                                                 mvSize, c.mvScale, c.jitterCancel);
                        float dq = r_depth.read(uint2(qt)).x;
                        bool nr = kInvertedDepth ? (dq > dX * 1.02f) : ((1.0f - dq) > (1.0f - dX) * 1.02f);
                        occ = nr && all(abs((m3 - hm) * outSize) <= mvThresh);
                    }
                    if (!occ) {
                        fp = p;
                        fok = true;
                    }
                }
            }
        }
    }
    float4 value = (hp.inside && (!cov || fok))
        ? r_recurrent.sample(linClamp, (fp + 0.5f) / outSize, level(0.0f))
        : float4(0.0f);
    rw_recurrent.write(value, gid);
}

static float3 historyTap(texture2d<float, access::sample> history, float x, float y) {
    return history.sample(linClamp, float2(x, y), level(0.0f)).rgb;
}

static float3 historyRow(texture2d<float, access::sample> history, float3 x, float y, float3 weights) {
    return historyTap(history, x.y, y) * weights.y + historyTap(history, x.x, y) * weights.x +
           historyTap(history, x.z, y) * weights.z;
}

static float3 sampleHistory(texture2d<float, access::sample> history, float2 pos, float2 size) {
    float2 base = floor(pos) + 0.5f;
    float2 f = fract(pos);
    float2 w0 = -0.5f * f * (1.0f - f) * (1.0f - f);
    float2 w3 = -0.5f * f * f * (1.0f - f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w12 = 1.0f - w0 - w3;
    float2 invSize = 1.0f / size;
    float2 lowUV = (base - 1.0f) * invSize;
    float2 midUV = (base + w2 / w12) * invSize;
    float2 highUV = (base + 2.0f) * invSize;
    if (kHistory5Tap) {
        float center = w12.x * w12.y;
        float left = w0.x * w12.y;
        float right = w3.x * w12.y;
        float top = w12.x * w0.y;
        float bottom = w12.x * w3.y;
        return (historyTap(history, midUV.x, midUV.y) * center + historyTap(history, lowUV.x, midUV.y) * left +
                historyTap(history, highUV.x, midUV.y) * right + historyTap(history, midUV.x, lowUV.y) * top +
                historyTap(history, midUV.x, highUV.y) * bottom) / (center + left + right + top + bottom);
    }
    float3 x = float3(lowUV.x, midUV.x, highUV.x);
    float3 weights = float3(w0.x, w12.x, w3.x);
    return historyRow(history, x, midUV.y, weights) * w12.y + historyRow(history, x, lowUV.y, weights) * w0.y +
           historyRow(history, x, highUV.y, weights) * w3.y;
}

static float2 jitteredPosition(uint2 pixel, float2 scale, float2 jitter) {
    return (scale * 0.5f - 0.5f) + scale * float2(pixel) + jitter;
}

static float3 loadColor(texture2d<float, access::read> color, uint2 pos, float gain) {
    float3 sample = color.read(pos).rgb;
    return (kNonLinear || kUsePreTonemapped) ? sample : tm(sample, gain);
}

static float3 readHistory(texture2d<float, access::sample> history, Reprojection hp,
                          float2 pos, float2 size) {
    // Clamp slightly off-screen history to the edge during camera pans.
    return hp.zeroMotion ? float3(history.sample(linClamp, (pos + 0.5f) / size, level(0.0f)).rgb)
                         : sampleHistory(history, clamp(hp.pos, 0.0f, size - 1.0f), size);
}

kernel void fsr41x_rg_final(
    constant RgFinalConstants &c [[buffer(0)]],
    texture2d<float, access::sample> r_history [[texture(0)]],
    texture2d<float, access::read> r_mv [[texture(1)]],
    texture2d<float, access::read> r_depth [[texture(2)]],
    texture2d<float, access::read> r_color [[texture(3)]],
    texture2d<float, access::read> r_input_exposure [[texture(4)]],
    texture2d<float, access::sample> r_heads [[texture(5)]],
    texture2d<float, access::read> r_auto_exposure [[texture(6)]],
    texture2d<float, access::write> rw_history [[texture(7)]],
    texture2d<float, access::write> rw_output [[texture(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 groupSize [[threads_per_threadgroup]]) {
    uint2 size = uint2(c.outputWidth, c.outputHeight);
    if (!kInlineResolve && !kUseColorTile && any(gid >= size)) return;
    float2 outSize = float2(size);
    int2 renderSize = int2(c.renderWidth, c.renderHeight);
    int2 renderMax = renderSize - 1;
    float2 scale = float2(renderSize) / outSize;
    float2 invScale = outSize / float2(renderSize);
    float ex = kNonLinear ? 1.0f : loadExposure(kAutoExposure, r_input_exposure, r_auto_exposure);
    float k = kNonLinear ? 1.0f : ex / c.preExposure;
    float gain = k * 150.0f;

    // Endpoints bound every rounded centre in the group plus its one-texel halo.
    threadgroup half3 inlineTile[8][8];
    threadgroup float3 colorTile[16][16];
    threadgroup float depthTile[16][16];
    int2 tileOrigin = 0;
    int2 depthOrigin = 0;
    bool tiled = false;
    bool depthTiled = false;
    if (kInlineResolve) {
        // All 64 lanes participate, including the padded output edges.
        tileOrigin = int2(rint(jitteredPosition(gid - lid, scale, c.jitter))) - 1;
        int2 src = clamp(tileOrigin + int2(lid), int2(0), renderMax);
        inlineTile[lid.y][lid.x] = half3(tm(r_color.read(uint2(src)).xyz, gain));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (kUseColorTile && all(groupSize == 16u)) {
        uint2 first = min(gid - lid, size - 1u);
        uint2 last = min(first + 15u, size - 1u);
        int2 firstCenter = int2(rint(jitteredPosition(first, scale, c.jitter)));
        int2 lastCenter = int2(rint(jitteredPosition(last, scale, c.jitter)));
        tileOrigin = clamp(firstCenter - 1, int2(0), renderMax);
        int2 extent = clamp(lastCenter + 1, int2(0), renderMax) - tileOrigin + 1;
        tiled = all(extent <= 16);
        if (tiled && all(int2(lid) < extent)) {
            colorTile[lid.y][lid.x] = loadColor(r_color, uint2(tileOrigin) + lid, gain);
        }
        if (kLowResMV) {
            depthOrigin = clamp(renderPixel(float2(first) - 1.0f, scale), int2(0), renderMax);
            int2 depthEnd = clamp(renderPixel(float2(last) + 1.0f, scale), int2(0), renderMax);
            int2 depthExtent = depthEnd - depthOrigin + 1;
            depthTiled = all(depthExtent <= 16);
            if (depthTiled && all(int2(lid) < depthExtent)) {
                depthTile[lid.y][lid.x] = r_depth.read(uint2(depthOrigin) + lid).x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (any(gid >= size)) return;

    float2 pos = float2(gid);
    Reprojection hp = kLowResMV
        ? reproject<true, true>(r_mv, r_depth, pos, outSize, renderSize, int2(c.mvWidth, c.mvHeight),
                                int2(gid), c.mvScale, c.jitterCancel, depthTiled ? depthTile : nullptr, depthOrigin)
        : reproject<true, false>(r_mv, r_depth, pos, outSize, renderSize, int2(c.mvWidth, c.mvHeight),
                                 int2(gid), c.mvScale, c.jitterCancel, depthTiled ? depthTile : nullptr, depthOrigin);
    float4 q = float4(0.0f, 0.0f, 0.0f, -30.0f);
    if (!kSkippedFrame || hp.inside) {
        float2 uv = ((kSkippedFrame ? hp.pos : pos) + 0.5f) / outSize;
        q = float4(r_heads.sample(linClamp, uv, level(0.0f)));
    }
    float e2x = exp2(2.0f * clamp(q.x, -10.0f, 10.0f));
    float corr = (e2x - 1.0f) / (e2x + 1.0f);
    float sx = 2.0f / (exp2(-q.y) + 1.0f);
    float sy = 2.0f / (exp2(-q.z) + 1.0f);
    float alpha = 1.0f / (exp2(-q.w) + 1.0f);
    // Inline resolution excludes skipped frames, so no ghost rule can
    // change alpha. Start the history reads before computing filter weights.
    float3 sampled = 0.0f;
    if (kInlineResolve && hp.valid && !c.reset && alpha > 0.0f) {
        sampled = readHistory(r_history, hp, pos, outSize);
    }
    float cross = corr * 2.0f * sx * sy;
    float sx2 = sx * sx;
    float sy2 = sy * sy;

    constexpr float gaussian = -3.2654933929443359375f;
    float2 j = jitteredPosition(gid, scale, c.jitter);
    int2 center = int2(rint(j));
    int2 topLeft = int2(floor(j));

    float3 filterRows[3];
    if (kInlineResolve) {
        // Divide the stencil by the center weight, which cancels in filtSum/filtNorm.
        float2 frac = float2(center) - j;
        float2 quadratic = gaussian * float2(sx2,sy2) * c.kuScale * c.kuScale;
        float xy = gaussian * cross * c.kuScale.x * c.kuScale.y;
        float2 slope = (2.0f * quadratic) * frac + xy * frac.yx;
        float4 edge = exp2(quadratic.xxyy + float4(-slope.x,slope.x,-slope.y,slope.y));
        float2 skew = exp2(float2(xy,-xy));
        float4 corner = (edge.xyxy * skew.xyyx) * edge.zzww;
        filterRows[0] = float3(corner.x, edge.z, corner.y);
        filterRows[1] = float3(edge.x, 1.0f, edge.y);
        filterRows[2] = float3(corner.z, edge.w, corner.w);
    } else {
        // Factorized 3x3 elliptical Gaussian (algebraically identical to per-tap ellipse).
        float3 dx = float3(center.x - 1, center.x, center.x + 1) - j.x;
        float3 dy = float3(center.y - 1, center.y, center.y + 1) - j.y;
        float3 scaledX = dx * c.kuScale.x;
        float3 scaledY = dy * c.kuScale.y;
        float3 gx = scaledX * scaledX * (gaussian * sx2);
        float3 gy = scaledY * scaledY * (gaussian * sy2);
        float gxy = gaussian * cross * c.kuScale.x * c.kuScale.y;
        #pragma clang loop unroll(full)
        for (int y = 0; y < 3; ++y) {
            filterRows[y] = exp2(gx + gy[y] + dx * (dy[y] * gxy));
        }
    }

    // Factorized 2x2 current-frame Gaussian aligned with the rounded 3x3 stencil.
    float2 f = j - float2(topLeft);
    float2 gInv = gaussian * invScale * invScale;
    float2 w0 = exp2(gInv * f * f);
    float2 w1 = exp2(gInv * (1.0f - f) * (1.0f - f));
    float3 wx = center.x == topLeft.x ? float3(0.0f, w0.x, w1.x) : float3(w0.x, w1.x, 0.0f);
    float3 wy = center.y == topLeft.y ? float3(0.0f, w0.y, w1.y) : float3(w0.y, w1.y, 0.0f);
    float curNorm = (w0.x + w1.x) * (w0.y + w1.y);
    float2 peak1D = max(w0, w1);
    float peak = peak1D.x * peak1D.y;

    float3 filtSum = 0.0f;
    float filtNorm = 0.0f;
    float3 curSum = 0.0f;
    float3 boxMin = INFINITY;
    float3 boxMax = -INFINITY;
    float3 smpMid = 0.0f;
    float3 smpRow = -INFINITY;
    float3 smpCol = -INFINITY;
    #pragma clang loop unroll(full)
    for (int y = 0; y < 3; ++y) {
        #pragma clang loop unroll(full)
        for (int x = 0; x < 3; ++x) {
            int2 tap = center + int2(x, y) - 1;
            float3 color;
            if (kInlineResolve) {
                int2 offset = tap - tileOrigin;
                color = float3(inlineTile[offset.y][offset.x]);
            } else {
                int2 source = clamp(tap, int2(0), renderMax);
                int2 offset = source - tileOrigin;
                color = tiled ? colorTile[offset.y][offset.x] : loadColor(r_color, uint2(source), gain);
            }
            boxMin = min(boxMin, color);
            boxMax = max(boxMax, color);
            if (kSkipParticleRule) {
                if (y == 1 && x == 1) smpMid = color;
                else if (y == 1) smpRow = max(smpRow, color);
                else if (x == 1) smpCol = max(smpCol, color);
            }

            // Upstream discards negative taps but repeats the right/bottom edge.
            float weight = all(tap >= 0) ? filterRows[y][x] : 0.0f;
            filtSum += weight * color;
            filtNorm += weight;
            curSum += (wx[x] * wy[y]) * color;
        }
    }
    float3 smpUp = kSkipParticleRule ? min(smpMid, min(smpRow, smpCol)) : float3(0.0f);
    // Extremely large jitter / scale can put every weighted tap outside or underflow it.
    float3 cur = curNorm > 0.0f ? curSum / curNorm : loadColor(r_color, uint2(clamp(center, int2(0), renderMax)), gain);
    float3 filt = filtNorm > 0.0f ? filtSum / filtNorm : cur;
    float wm = peak * 0.1f;

    float3 pre = c.reset ? cur : float3(0.0f);
    if (hp.valid && !c.reset) {
        int2 mvSize = int2(c.mvWidth, c.mvHeight);
        bool ghostRule = kSkippedFrame && c.motionClampGate > 0.0f && (c.skipRuleMask & 1u) != 0u;
        bool edgeDiff = false;
        if (ghostRule) {
            // Beta 2 U1 ghost fix: zero history trust on areas uncovered by a nearer moving occluder.
            // Reuse the 4 X+-8 motion comparisons for G1 below so those reads are never duplicated.
            bool cov = false;
            int2 depthPx = kLowResMV ? hp.pixel : clamp(renderPixel(pos, scale), int2(0), renderMax);
            float dX = loadDepth(r_depth, depthPx, renderMax, depthTiled ? depthTile : nullptr, depthOrigin);
            #pragma clang loop unroll(full)
            for (int ci = 0; ci < 5; ++ci) {
                float2 o = ci == 0 ? float2(0.0f)
                         : ci == 1 ? float2(8.0f, 0.0f)
                         : ci == 2 ? float2(-8.0f, 0.0f)
                         : ci == 3 ? float2(0.0f, 8.0f)
                                   : float2(0.0f, -8.0f);
                float2 src = ci == 0 ? hp.pos : pos + o;
                int2 mt = clamp(renderPixel(src, scale), int2(0), renderMax);
                float2 m2 = sampleMotion(r_mv, motionPixelForRender(mt, renderSize, mvSize),
                                         mvSize, c.mvScale, c.jitterCancel);
                bool diff = any(abs((m2 - hp.mv) * outSize) > 0.5f);
                if (ci > 0) edgeDiff = edgeDiff || diff;
                if (diff) {
                    int2 qt = renderPixel(hp.pos - m2 * outSize, scale);
                    if (all(qt >= 0) && all(qt <= renderMax)) {
                        float2 m3 = sampleMotion(r_mv, motionPixelForRender(qt, renderSize, mvSize),
                                                 mvSize, c.mvScale, c.jitterCancel);
                        float dq = r_depth.read(uint2(qt)).x;
                        bool nr = kInvertedDepth ? (dq > dX * 1.02f) : ((1.0f - dq) > (1.0f - dX) * 1.02f);
                        cov = cov || (nr && all(abs((m3 - m2) * outSize) <= 0.5f));
                    }
                }
            }
            if (cov) alpha = 0.0f;
        }
        if (alpha > 0.0f) {
            if (!kInlineResolve) {
                sampled = readHistory(r_history, hp, pos, outSize);
            }
            float3 hc = max(sampled, 0.0f);
            float3 mapped = hc;
            if (!kNonLinear) {
                // fsr411_exposure maintains (1,0) for manual exposure as well.
                float prevEx = r_auto_exposure.read(uint2(1, 0)).x;
                float pe = (prevEx > 0.0f ? prevEx : ex) /
                           (c.previousPreExposure > 0.0f ? c.previousPreExposure : c.preExposure);
                mapped = abs(k - pe) <= 1e-6f * max(k, 1.0f) ? hc : tm(itm(hc) / pe, gain);
            }
            pre = mapped * (1.0f - wm) + wm * cur;
            if (ghostRule) {
                // Beta 2 G1 + G1H plate fix: clamp history strictly to 3x3 box near motion edges at X or hp.
                bool df = edgeDiff;
                if (!df && !hp.zeroMotion) {
                    #pragma clang loop unroll(full)
                    for (int d = 0; d < 4; ++d) {
                        float2 o = d == 0 ? float2(8.0f, 0.0f)
                                 : d == 1 ? float2(-8.0f, 0.0f)
                                 : d == 2 ? float2(0.0f, 8.0f)
                                          : float2(0.0f, -8.0f);
                        int2 mt4 = clamp(renderPixel(hp.pos + o, scale), int2(0), renderMax);
                        float2 m4 = sampleMotion(r_mv, motionPixelForRender(mt4, renderSize, mvSize),
                                                 mvSize, c.mvScale, c.jitterCancel);
                        df = df || any(abs((m4 - hp.mv) * outSize) > 0.5f);
                    }
                }
                if (df) pre = clamp(pre, boxMin, boxMax);
            }
            if (c.motionClampGate > 0.0f && any(abs(hp.mv * outSize) > 0.25f)) {
                pre = clamp(pre, boxMin - c.motionClampGate, boxMax + c.motionClampGate);
            }
        }
    }
    if (kSkipParticleRule && hp.valid && !c.reset && c.motionClampGate > 0.0f && hp.inside
        && alpha > 0.0f && (c.skipRuleMask & 2u) != 0u) {
        // Beta 2 SMP + SMPUP + SMPHALF: bright changed content without MVs (sparks, particles).
        // Exact early-out: hmax >= hv_center and th >= 0.05, so if smpUp <= hv_center + 0.0499 in
        // every channel then (smpUp - hmax) - th <= 0 is guaranteed without reading the 8 neighbors.
        int2 outMax = int2(size) - 1;
        int2 hq = clamp(int2(rint(hp.pos)), int2(0), outMax);
        float3 hvCenter = r_history.read(uint2(hq)).rgb;
        if (any(smpUp > hvCenter + 0.0499f)) {
            float3 hmin = hvCenter;
            float3 hmax = hvCenter;
            for (int yy = -1; yy <= 1; ++yy) {
                for (int xx = -1; xx <= 1; ++xx) {
                    if (xx == 0 && yy == 0) continue;
                    float3 hv = r_history.read(uint2(clamp(hq + int2(xx, yy), int2(0), outMax))).rgb;
                    hmin = min(hmin, hv);
                    hmax = max(hmax, hv);
                }
            }
            float3 rg = hmax - hmin;
            float3 th = 2.0f * rg + 0.05f;
            float3 ov = max((smpUp - hmax) - th, 0.0f);
            float3 frac = saturate(ov / max(rg, 1e-4f)) * 0.5f;
            alpha *= 1.0f - max(frac.x, max(frac.y, frac.z));
        }
    }
    float3 hn = pre * alpha + (1.0f - alpha) * filt;
    rw_history.write(float4(hn * (1.0f - c.historyStoreBias), hn.x), gid);
    if (!kRcas) {
        float3 outColor = kNonLinear ? clamp(hn, 0.0f, 64000.0f) : clamp(itm(hn) / k, 0.0f, 64000.0f);
        rw_output.write(float4(outColor, 1.0f), gid);
    }
}

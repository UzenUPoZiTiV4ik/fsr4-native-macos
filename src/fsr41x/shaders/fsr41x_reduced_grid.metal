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
    uint pad[2];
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
    // Stock PRE also consumes this RGBA16F texture. Preserve its rounding on store.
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

static int2 renderPixel(float2 pos, float2 scale, int2 renderMax) {
    return clamp(int2(rint((scale * 0.5f - 0.5f) + scale * pos)), int2(0), renderMax);
}

static float loadDepth(texture2d<float, access::read> depth, int2 pos,
                       threadgroup const float (*tile)[16], int2 origin) {
    int2 offset = pos - origin;
    return tile ? tile[offset.y][offset.x] : depth.read(uint2(pos)).x;
}

static int2 dilatedPixel(texture2d<float, access::read> depth, float2 pos,
                         float2 scale, int2 renderMax, threadgroup const float (*tile)[16], int2 origin) {
    int2 center = renderPixel(pos, scale, renderMax);
    int2 lo = renderPixel(pos - 1.0f, scale, renderMax);
    int2 hi = renderPixel(pos + 1.0f, scale, renderMax);
    int2 best = center;
    float nearest = loadDepth(depth, center, tile, origin);
    int3 xs = int3(lo.x, center.x, hi.x);
    int3 ys = int3(lo.y, center.y, hi.y);
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            if ((x == 1 && y == 1) || (kDepth5Tap && (x == 1 || y == 1))) continue;
            int2 samplePos = int2(xs[x], ys[y]);
            float value = loadDepth(depth, samplePos, tile, origin);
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
    bool valid;
    bool inside;
    bool zeroMotion;
};

static Reprojection reproject(texture2d<float, access::read> vectors,
                              texture2d<float, access::read> depth, float2 pos,
                              float2 outSize, int2 renderSize, int2 mvSize,
                              int2 highResPixel, float2 mvScale, float2 jitterCancel,
                              threadgroup const float (*tile)[16] = nullptr, int2 origin = int2(0)) {
    int2 pixel = highResPixel;
    if (kLowResMV) pixel = dilatedPixel(depth, pos, float2(renderSize) / outSize, renderSize - 1, tile, origin);
    float2 mv = vectors.read(uint2(clamp(pixel, int2(0), mvSize - 1))).xy * mvScale;
    if (kJitteredMV) mv -= jitterCancel;
    // IEEE bit comparison also rejects both infinities and all NaNs under fast math.
    bool valid = all((as_type<uint2>(mv) & 0x7fffffffu) <= as_type<uint>(1e6f));
    if (!valid) mv = float2(0.0f);
    float2 clean = select(mv, float2(0.0f), abs(mv) <= 0.03125f / outSize);
    float2 historyPos = clean * outSize + pos;
    bool inside = valid && all(historyPos >= 0.0f) && all(historyPos <= outSize - 1.0f);
    return {mv, historyPos, valid, inside, all(clean == 0.0f)};
}

kernel void fsr41x_rg_warp_features(
    constant RgWarpConstants &c [[buffer(0)]],
    texture2d<float, access::read> r_mv [[texture(0)]],
    texture2d<float, access::read> r_depth [[texture(1)]],
    texture2d<half, access::sample> r_recurrent [[texture(2)]],
    texture2d<float, access::write> rw_recurrent [[texture(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(c.gridOutWidth, c.gridOutHeight);
    if (any(gid >= size)) return;
    float2 pos = float2(gid);
    int2 mvSize = int2(c.mvWidth, c.mvHeight);
    int2 mvPixel = int2((pos + 0.5f) * float2(mvSize) / float2(size));
    Reprojection hp = reproject(r_mv, r_depth, pos, float2(size), int2(c.renderWidth, c.renderHeight),
                                mvSize, mvPixel, c.mvScale, c.jitterCancel);
    half4 value = half4(0.0h);
    if (hp.inside) value = r_recurrent.sample(linClamp, (hp.pos + 0.5f) / float2(size), level(0.0f));
    rw_recurrent.write(float4(value), gid);
}

static float3 sampleHistory(texture2d<half, access::sample> history, float2 pos, float2 size) {
    float2 base = floor(pos) + 0.5f;
    float2 f = fract(pos);
    float2 w0 = -0.5f * f * (1.0f - f) * (1.0f - f);
    float2 w3 = -0.5f * f * f * (1.0f - f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w12 = 1.0f - w0 - w3;
    float2 uv[3] = {(base - 1.0f) / size, (base + w2 / w12) / size, (base + 2.0f) / size};
    float2 weights[3] = {w0, w12, w3};
    // Accumulate only the correction in half: repeatedly rounding the much
    // larger DC component here leaves a visible bias in reprojected history.
    half3 center = history.sample(linClamp, uv[1], level(0.0f)).rgb;
    half3 correction = 0.0h;
    float weightSum = 0.0f;
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            if (kHistory5Tap && x != 1 && y != 1) continue;
            float weight = weights[x].x * weights[y].y;
            if (x != 1 || y != 1) {
                float2 tap = float2(uv[x].x, uv[y].y);
                correction += half(weight) * (history.sample(linClamp, tap, level(0.0f)).rgb - center);
            }
            weightSum += weight;
        }
    }
    return float3(center) + (kHistory5Tap ? float3(correction) / weightSum : float3(correction));
}

static float2 jitteredPosition(uint2 pixel, float2 scale, float2 jitter) {
    return (scale * 0.5f - 0.5f) + scale * float2(pixel) + jitter;
}

static half3 loadColor(texture2d<half, access::read> color, int2 pos,
                       threadgroup const half3 (*tile)[16], int2 origin) {
    int2 offset = pos - origin;
    return tile ? tile[offset.y][offset.x] : color.read(uint2(pos)).rgb;
}

kernel void fsr41x_rg_final(
    constant RgFinalConstants &c [[buffer(0)]],
    texture2d<half, access::sample> r_history [[texture(0)]],
    texture2d<float, access::read> r_mv [[texture(1)]],
    texture2d<float, access::read> r_depth [[texture(2)]],
    texture2d<half, access::read> r_prepared_color [[texture(3)]],
    texture2d<float, access::read> r_input_exposure [[texture(4)]],
    texture2d<half, access::sample> r_heads [[texture(5)]],
    texture2d<float, access::read> r_auto_exposure [[texture(6)]],
    texture2d<float, access::write> rw_history [[texture(7)]],
    texture2d<float, access::write> rw_output [[texture(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 groupSize [[threads_per_threadgroup]]) {
    uint2 size = uint2(c.outputWidth, c.outputHeight);
    float2 outSize = float2(size);
    int2 renderSize = int2(c.renderWidth, c.renderHeight);
    int2 renderMax = renderSize - 1;
    float2 scale = float2(renderSize) / outSize;
    float2 invScale = outSize / float2(renderSize);

    // Endpoints bound every rounded centre in the group plus its one-texel halo.
    threadgroup half3 colorTile[16][16];
    threadgroup float depthTile[16][16];
    int2 tileOrigin = 0;
    int2 depthOrigin = 0;
    bool tiled = false;
    bool depthTiled = false;
    if (kUseColorTile && all(groupSize == 16u)) {
        uint2 first = min(gid - lid, size - 1u);
        uint2 last = min(first + 15u, size - 1u);
        int2 firstCenter = int2(rint(jitteredPosition(first, scale, c.jitter)));
        int2 lastCenter = int2(rint(jitteredPosition(last, scale, c.jitter)));
        tileOrigin = clamp(firstCenter - 1, int2(0), renderMax);
        int2 extent = clamp(lastCenter + 1, int2(0), renderMax) - tileOrigin + 1;
        tiled = all(extent <= 16);
        if (tiled && all(int2(lid) < extent)) {
            colorTile[lid.y][lid.x] = r_prepared_color.read(uint2(tileOrigin) + lid).rgb;
        }
        if (kLowResMV) {
            depthOrigin = renderPixel(float2(first) - 1.0f, scale, renderMax);
            int2 depthExtent = renderPixel(float2(last) + 1.0f, scale, renderMax) - depthOrigin + 1;
            depthTiled = all(depthExtent <= 16);
            if (depthTiled && all(int2(lid) < depthExtent)) {
                depthTile[lid.y][lid.x] = r_depth.read(uint2(depthOrigin) + lid).x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (any(gid >= size)) return;

    float2 pos = float2(gid);
    Reprojection hp = reproject(r_mv, r_depth, pos, outSize, renderSize, int2(c.mvWidth, c.mvHeight),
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
    float cross = corr * 2.0f * sx * sy;
    float sx2 = sx * sx;
    float sy2 = sy * sy;

    constexpr float gaussian = -3.2654933929443359375f;
    float2 j = jitteredPosition(gid, scale, c.jitter);
    int2 center = int2(rint(j));
    int2 topLeft = int2(floor(j));
    float3 dx = float3(center.x - 1, center.x, center.x + 1) - j.x;
    float3 dy = float3(center.y - 1, center.y, center.y + 1) - j.y;
    float3 scaledX = dx * c.kuScale.x;
    float3 scaledY = dy * c.kuScale.y;
    float3 gx = scaledX * scaledX * (gaussian * sx2);
    float3 gy = scaledY * scaledY * (gaussian * sy2);
    float gxy = gaussian * cross * c.kuScale.x * c.kuScale.y;
    float3 filterRows[3];
    #pragma clang loop unroll(full)
    for (int y = 0; y < 3; ++y) {
        filterRows[y] = exp2(gx + gy[y] + dx * (dy[y] * gxy));
    }

    // Align the two current-frame taps on each axis with the rounded 3x3 stencil.
    float2 f = j - float2(topLeft);
    float2 gInv = gaussian * invScale * invScale;
    float2 w0 = exp2(gInv * f * f);
    float2 w1 = exp2(gInv * (1.0f - f) * (1.0f - f));
    float3 wx = center.x == topLeft.x ? float3(0, w0.x, w1.x) : float3(w0.x, w1.x, 0);
    float3 wy = center.y == topLeft.y ? float3(0, w0.y, w1.y) : float3(w0.y, w1.y, 0);
    float curWeight = (w0.x + w1.x) * (w0.y + w1.y);
    float2 peak1D = max(w0, w1);
    float peak = peak1D.x * peak1D.y;

    half3 filtSum = 0.0h;
    float filtWeight = 0.0f;
    half3 curSum = 0.0h;
    half3 lower = half(INFINITY);
    half3 upper = half(-INFINITY);
    threadgroup const half3 (*cachedColor)[16] = tiled ? colorTile : nullptr;
    half3 nearestColor = loadColor(r_prepared_color, clamp(center, int2(0), renderMax), cachedColor, tileOrigin);
    #pragma clang loop unroll(full)
    for (int y = 0; y < 3; ++y) {
        #pragma clang loop unroll(full)
        for (int x = 0; x < 3; ++x) {
            int2 tap = center + int2(x, y) - 1;
            int2 source = clamp(tap, int2(0), renderMax);
            half3 color = x == 1 && y == 1 ? nearestColor : loadColor(r_prepared_color, source, cachedColor, tileOrigin);
            lower = min(lower, color);
            upper = max(upper, color);
            float weight = all(tap == source) ? filterRows[y][x] : 0.0f;
            half3 delta = color - nearestColor;
            filtSum += half(weight) * delta;
            filtWeight += weight;
            curSum += half(wx[x] * wy[y]) * delta;
        }
    }
    float3 filt = float3(nearestColor) + (filtWeight > 1e-6f ? float3(filtSum) / max(filtWeight, 1e-6f) : 0.0f);
    float3 cur = float3(nearestColor) + (curWeight > 1e-6f ? float3(curSum) / max(curWeight, 1e-6f) : 0.0f);
    float wm = peak * 0.1f;

    float ex = loadExposure(kAutoExposure, r_input_exposure, r_auto_exposure);
    float k = ex / c.preExposure;
    float3 pre = c.reset ? cur : float3(0.0f);
    if (hp.valid && !c.reset) {
        float3 mapped = 0.0f;
        if (hp.inside) {
            float3 sampled = hp.zeroMotion ? float3(r_history.sample(linClamp, (pos + 0.5f) / outSize, level(0.0f)).rgb)
                                           : sampleHistory(r_history, hp.pos, outSize);
            float3 hc = max(sampled, 0.0f);
            // fsr411_exposure maintains (1,0) for manual exposure as well.
            float prevEx = r_auto_exposure.read(uint2(1, 0)).x;
            float pe = (prevEx > 0.0f ? prevEx : ex) /
                       (c.previousPreExposure > 0.0f ? c.previousPreExposure : c.preExposure);
            mapped = abs(k - pe) <= 1e-6f * max(k, 1.0f) ? hc : tm(itm(hc) / pe, k * 150.0f);
        }
        pre = mapped * (1.0f - wm) + wm * cur;
        if (c.motionClampGate > 0.0f && any(abs(hp.mv * outSize) > 0.25f)) {
            pre = clamp(pre, float3(lower) - c.motionClampGate, float3(upper) + c.motionClampGate);
        }
    }
    float3 hn = pre * alpha + (1.0f - alpha) * filt;
    // Both temporal consumers need the texture unit's float -> RGBA16F rounding.
    rw_history.write(float4(hn, hn.x), gid);
    float3 outCol = kRcas ? hn : clamp(itm(hn) / k, 0.0f, 64000.0f);
    rw_output.write(float4(outCol, 1.0f), gid);
}

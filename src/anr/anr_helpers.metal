// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
struct AnrConvert {
    uint width,height,renderWidth,renderHeight;
    uint encoding,depthReversed;float whiteNits;uint uiMode;
    float uiNoiseFloor;
    uint colorSrgb, outputSrgb, uiSrgb;
    uint colorX, colorY, depthX, depthY, motionX, motionY, outputX, outputY;
    uint historyValid, lumaParity;
    float motionScaleX, motionScaleY, qMax;
};
inline float3 pq_encode(float3 linear,float nits) {
    float3 y=max(linear,0.f)*(nits/10000.f);
    float3 p=pow(clamp(y,0.f,1.f),float3(2610.f/16384.f));
    return pow((3424.f/4096.f+(2413.f/128.f)*p)/(1.f+(2392.f/128.f)*p),float3(2523.f/32.f));
}
inline float3 pq_decode(float3 code,float nits) {
    float3 p=pow(clamp(code,0.f,1.f),float3(32.f/2523.f));
    return pow(max(p-3424.f/4096.f,0.f)/max(2413.f/128.f-(2392.f/128.f)*p,1.e-7f),float3(16384.f/2610.f))*(10000.f/nits);
}
inline float3 srgb_decode(float3 v){return select(pow((max(v,0.f)+.055f)/1.055f,float3(2.4f)),v/12.92f,v<=.04045f);}
inline float3 srgb_encode(float3 v){return select(1.055f*pow(max(v,0.f),float3(1.f/2.4f))-.055f,12.92f*v,v<=.0031308f);}
// encoding bits 0..1: 0=linear HDR, 1=SDR code, 2=PQ10 code.
// encoding bit 3 (8): V.B20 native passthrough (skip color transfer conversion).
inline uint2 depth_motion_coord(uint2 gid, constant AnrConvert &p) {
    if (p.renderWidth == p.width && p.renderHeight == p.height) return gid;
    return min(uint2((float2(gid)+.5f)*float2(p.renderWidth,p.renderHeight)/float2(p.width,p.height)),
               uint2(p.renderWidth-1,p.renderHeight-1));
}

inline void import_dm(uint2 gid, constant AnrConvert &p,
                      texture2d<float,access::read> depth, texture2d<float,access::read> motion,
                      texture2d<float,access::write> depthCopy, texture2d<float,access::write> motionCopy) {
    const bool renderGrid = (p.encoding & 16u) != 0u;
    const uint2 size = renderGrid ? uint2(p.renderWidth,p.renderHeight) : uint2(p.width,p.height);
    if (any(gid >= size)) return;
    const uint2 source = renderGrid ? gid : depth_motion_coord(gid,p);
    float z = depth.read(source + uint2(p.depthX, p.depthY)).x;
    if (!isfinite(z)) z = p.depthReversed ? 0 : 1;
    depthCopy.write(float4(z,0,0,0),gid);
    float2 mv = motion.read(source + uint2(p.motionX, p.motionY)).xy;
    mv = select(mv,float2(0),!isfinite(mv));
    motionCopy.write(float4(mv,0,0),gid);
}

kernel void anr_import(texture2d<float,access::read> color [[texture(0)]],
                       texture2d<float,access::read> depth [[texture(1)]],
                       texture2d<float,access::read> motion [[texture(2)]],
                       texture2d<float,access::write> pq [[texture(3)]],
                       texture2d<float,access::write> depthCopy [[texture(4)]],
                       texture2d<float,access::write> motionCopy [[texture(5)]],
                       constant AnrConvert &p [[buffer(0)]],uint2 gid [[thread_position_in_grid]]) {
    if(gid.x>=p.width||gid.y>=p.height)return;
    const uint enc=p.encoding&3u;
    const bool nativePass=(p.encoding&8u)!=0u;
    float3 rgb=color.read(gid + uint2(p.colorX, p.colorY)).rgb;
    if (p.colorSrgb && enc == 1u) rgb = srgb_encode(rgb);
    if(!nativePass){
        if(enc==1u)rgb=srgb_decode(rgb);
        if(enc!=2u)rgb=pq_encode(rgb,p.whiteNits);
    }
    rgb=select(rgb,float3(0),!isfinite(rgb));pq.write(float4(rgb,1),gid);
    import_dm(gid,p,depth,motion,depthCopy,motionCopy);
}

// Fast depth/motion-only import when color is passed directly to V.B20 without conversion.
kernel void anr_import_dm(texture2d<float,access::read> depth [[texture(1)]],
                          texture2d<float,access::read> motion [[texture(2)]],
                          texture2d<float,access::write> depthCopy [[texture(4)]],
                          texture2d<float,access::write> motionCopy [[texture(5)]],
                          constant AnrConvert &p [[buffer(0)]],uint2 gid [[thread_position_in_grid]]) {
    import_dm(gid,p,depth,motion,depthCopy,motionCopy);
}

inline float max_abs(float3 v) {
    return max3(abs(v.x), abs(v.y), abs(v.z));
}

inline bool finite_rgb(float3 v) {
    return all((as_type<uint3>(v) & 0x7f800000u) != 0x7f800000u);
}

inline float3 clean_rgb(texture2d<float, access::read> color, uint2 pos, constant AnrConvert &p) {
    float3 raw = color.read(pos + uint2(p.colorX, p.colorY)).rgb;
    return p.colorSrgb && (p.encoding & 3u) == 1u ? srgb_encode(saturate(raw)) : raw;
}

inline float4 ui_rgba(texture2d<float, access::read> ui, uint2 pos, constant AnrConvert &p) {
    float4 hud = ui.read(pos);
    if (p.uiSrgb && (p.encoding & 3u) == 1u) hud.rgb = srgb_encode(saturate(hud.rgb));
    return hud;
}

inline float noise_threshold(float3 hud, constant AnrConvert &p) {
    return p.uiNoiseFloor * (1.f + max_abs(hud));
}

inline float3 alternative_transfer(float3 raw, constant AnrConvert &p) {
    switch (p.encoding & 3u) {
        case 1u: return srgb_encode(saturate(raw));
        case 2u: return pq_encode(raw, p.whiteNits);
        default: return srgb_decode(saturate(raw));
    }
}

kernel void anr_hudless_match(constant AnrConvert &p [[buffer(0)]],
                              device atomic_uint *votes [[buffer(2)]],
                              texture2d<float, access::read> clean [[texture(2)]],
                              texture2d<float, access::read> ui [[texture(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint2 pos = gid * 4u + 2u;
    bool inside = all(pos < uint2(p.width, p.height));
    uint4 vote = 0;
    if (inside) {
        float3 raw = clean_rgb(clean, pos, p);
        float3 other = alternative_transfer(raw, p);
        float3 hud = ui_rgba(ui, pos, p).rgb;
        float floor = noise_threshold(hud, p);
        bool distinct = max_abs(raw - other) > floor;
        vote = uint4(1u, distinct, distinct && max_abs(raw - hud) <= floor,
                     distinct && max_abs(other - hud) <= floor);
    }
    vote = simd_sum(vote);
    if (simd_is_first()) {
        for (uint i = 0; i < 4; ++i) {
            if (vote[i]) atomic_fetch_add_explicit(votes + i, vote[i], memory_order_relaxed);
        }
    }
}

inline float3 matched_clean(float3 raw, float3 hud, device const uint *votes, constant AnrConvert &p) {
    // Only discriminating samples vote. Require real screen support: a few
    // chance matches inside a HUD must not switch the whole scene's transfer.
    bool convert = votes[3] > votes[2] && votes[3] > votes[1] / 2u;
    float3 clean = convert ? alternative_transfer(raw, p) : raw;
    if (!finite_rgb(clean)) clean = float3(0);
    clean = p.qMax > 0 ? saturate(clean) : clamp(clean, -65000.f, 65000.f);
    if (finite_rgb(hud) && max_abs(clean - hud) <= noise_threshold(hud, p)) clean = hud;
    return p.qMax > 0 ? round(clean * p.qMax) / p.qMax : clean;
}

kernel void anr_hudless_convert(constant AnrConvert &p [[buffer(0)]], device const uint *votes [[buffer(2)]],
                                texture2d<float, access::read> color [[texture(2)]],
                                texture2d<float, access::read> ui [[texture(3)]],
                                texture2d<float, access::write> dest [[texture(4)]],
                                uint2 pos [[thread_position_in_grid]]) {
    if (any(pos >= uint2(p.width, p.height))) return;
    float3 clean = matched_clean(clean_rgb(color, pos, p), ui_rgba(ui, pos, p).rgb, votes, p);
    if (!(p.encoding & 8u) && (p.encoding & 3u) != 2u) {
        clean = pq_encode((p.encoding & 3u) == 1u ? srgb_decode(clean) : clean, p.whiteNits);
    }
    dest.write(float4(clean, 1), pos);
}

struct TileFit {
    float4 model;
    float4 confidence;
};

kernel void anr_ui_fit(constant AnrConvert &p [[buffer(0)]], device const uint *votes [[buffer(2)]],
                       device TileFit *tiles [[buffer(3)]], texture2d<float, access::read> color [[texture(2)]],
                       texture2d<float, access::read> ui [[texture(3)]], uint2 tile [[threadgroup_position_in_grid]],
                       uint2 xy [[thread_position_in_threadgroup]], uint lane [[thread_index_in_threadgroup]],
                       uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup float sums[10][8];
    uint2 pos = tile * 16u + xy * 2u;
    bool valid = all(pos < uint2(p.width, p.height));
    float3 hud = 0;
    float3 clean = 0;
    if (valid) {
        hud = ui_rgba(ui, pos, p).rgb;
        clean = matched_clean(clean_rgb(color, pos, p), hud, votes, p);
        valid = finite_rgb(hud);
        hud = valid ? hud - .5f : 0.f;
        clean = valid ? clean - .5f : 0.f;
    }
    float moments[] = {float(valid), hud.x, hud.y, hud.z, clean.x, clean.y, clean.z,
                       dot(clean, clean), dot(hud, clean), dot(hud, hud)};
    for (uint i = 0; i < 10; ++i) {
        float sum = simd_sum(moments[i]);
        if (simd_is_first()) sums[i][lane / simdWidth] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) return;
    for (uint i = 0; i < 10; ++i) {
        moments[i] = 0;
        for (uint j = 0; j < (64u + simdWidth - 1u) / simdWidth; ++j) moments[i] += sums[i][j];
    }
    float count = max(moments[0], 1.f);
    float3 sumHud(moments[1], moments[2], moments[3]);
    float3 sumClean(moments[4], moments[5], moments[6]);
    float varClean = max(moments[7] - dot(sumClean, sumClean) / count, 0.f);
    float cov = moments[8] - dot(sumHud, sumClean) / count;
    float varHud = max(moments[9] - dot(sumHud, sumHud) / count, 0.f);
    float3 meanHud = sumHud / count + .5f;
    float3 meanClean = sumClean / count + .5f;
    float floor = noise_threshold(meanHud, p);
    float prior = saturate(dot(meanHud, float3(1)) / max(dot(meanClean, float3(1)), 1.e-6f));
    float regularizer = 3.f * count * floor * floor;
    float slope = saturate((cov + regularizer * prior) / (varClean + regularizer));
    float rms = sqrt(max(varHud - 2.f * slope * cov + slope * slope * varClean, 0.f) / (3.f * count));
    uint index = tile.y * ((p.width + 15u) / 16u) + tile.x;
    tiles[index].model = float4(slope, meanHud - meanClean * slope);
    tiles[index].confidence = float4(saturate(2.f - rms / floor), 0, 0, 0);
}

inline float3 ui_history_common(constant AnrConvert &p, device atomic_uint *stats,
                                device const uint *votes, device const TileFit *tiles,
                                device uint *history, device half *slopes,
                                device const uint &cut, texture2d<float, access::read> color,
                                texture2d<float, access::read> ui, uint2 pos,
                                uint2 tile, uint lane,
                                threadgroup uint *oldMask, threadgroup atomic_uint *newMask) {
    uint2 grid = (uint2(p.width, p.height) + 15u) / 16u;
    uint maskBase = 3u * p.width * p.height + 8u * (tile.y * grid.x + tile.x);
    if (lane < 8u) {
        oldMask[lane] = (p.historyValid & 1u) && !cut ? history[maskBase + lane] : 0u;
        atomic_store_explicit(newMask + lane, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 clean = 0.f;
    if (all(pos < uint2(p.width, p.height))) {
        float3 hud = ui_rgba(ui, pos, p).rgb;
        float3 raw = clean_rgb(color, pos, p);
        clean = matched_clean(raw, hud, votes, p);
        uint index = pos.y * p.width + pos.x;
        float floor = noise_threshold(hud, p);
        bool active = finite_rgb(hud) && max_abs(clean - hud) > floor;
        float slope = 1.f;
        if (active) {
            uint bit = 1u << (lane % 32u);
            atomic_fetch_or_explicit(newMask + lane / 32u, bit, memory_order_relaxed);
            slope = 0.f;
            device uint *pixel = history + 3u * index;
            if (oldMask[lane / 32u] & bit) {
                float2 a = float2(as_type<half2>(pixel[0]));
                float2 b = float2(as_type<half2>(pixel[1]));
                float2 c = float2(as_type<half2>(pixel[2]));
                float3 delta = float3(b.y, c) - clean;
                float squared = dot(delta, delta);
                if (squared > 1.e-10f && max_abs(delta) > max(4.f * p.uiNoiseFloor, .02f)) {
                    slope = saturate(dot(float3(a, b.x) - hud, delta) / squared);
                }
            }
            float2 uv = clamp((float2(pos) + .5f) / 16.f - .5f, 0.f, float2(grid - 1u));
            uint2 lo = uint2(uv);
            uint2 hi = min(lo + 1u, grid - 1u);
            float2 w = uv - float2(lo);
            TileFit a = tiles[lo.y * grid.x + lo.x];
            TileFit b = tiles[lo.y * grid.x + hi.x];
            TileFit c = tiles[hi.y * grid.x + lo.x];
            TileFit d = tiles[hi.y * grid.x + hi.x];
            float4 model = mix(mix(a.model, b.model, w.x), mix(c.model, d.model, w.x), w.y);
            float confidence = mix(mix(a.confidence.x, b.confidence.x, w.x), mix(c.confidence.x, d.confidence.x, w.x), w.y);
            float residual = max_abs(hud - (model.yzw + model.x * clean));
            slope = mix(slope, model.x, confidence * saturate(2.f - residual / floor));
            pixel[0] = as_type<uint>(half2(hud.xy));
            pixel[1] = as_type<uint>(half2(hud.z, clean.x));
            pixel[2] = as_type<uint>(half2(clean.yz));
        }
        // Negative means bypass entirely (within noise / invalid UI), not a zero-opacity colour grade.
        slopes[index] = active ? half(slope) : half(-1);
        if ((p.uiMode & 256u) && !(pos.x & 31u) && !(pos.y & 31u)) {
            float opacity = 1.f - slope;
            atomic_fetch_add_explicit(stats, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(stats + 1, uint(max_abs(raw - hud) > p.uiNoiseFloor), memory_order_relaxed);
            atomic_fetch_add_explicit(stats + 2, uint(opacity > 0.f && opacity < .999f), memory_order_relaxed);
            atomic_fetch_add_explicit(stats + 3, uint(opacity >= .999f), memory_order_relaxed);
            atomic_fetch_add_explicit(stats + 4, uint(round(opacity * 4096.f)), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8u) history[maskBase + lane] = atomic_load_explicit(newMask + lane, memory_order_relaxed);
    return clean;
}

kernel void anr_ui_history(constant AnrConvert &p [[buffer(0)]], device atomic_uint *stats [[buffer(1)]],
                           device const uint *votes [[buffer(2)]], device const TileFit *tiles [[buffer(3)]],
                           device uint *history [[buffer(4)]], device half *slopes [[buffer(5)]],
                           device const uint &cut [[buffer(6)]], texture2d<float, access::read> color [[texture(2)]],
                           texture2d<float, access::read> ui [[texture(3)]], uint2 pos [[thread_position_in_grid]],
                           uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint oldMask[8];
    threadgroup atomic_uint newMask[8];
    ui_history_common(p, stats, votes, tiles, history, slopes, cut, color, ui, pos, tile, lane, oldMask, newMask);
}

// Fused hudless convert + UI history pass: avoids a duplicate full-screen read of color and ui.
kernel void anr_ui_history_convert(constant AnrConvert &p [[buffer(0)]], device atomic_uint *stats [[buffer(1)]],
                                   device const uint *votes [[buffer(2)]], device const TileFit *tiles [[buffer(3)]],
                                   device uint *history [[buffer(4)]], device half *slopes [[buffer(5)]],
                                   device const uint &cut [[buffer(6)]], texture2d<float, access::read> color [[texture(2)]],
                                   texture2d<float, access::read> ui [[texture(3)]],
                                   texture2d<float, access::write> dest [[texture(4)]],
                                   uint2 pos [[thread_position_in_grid]], uint2 tile [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint oldMask[8];
    threadgroup atomic_uint newMask[8];
    float3 clean = ui_history_common(p, stats, votes, tiles, history, slopes, cut, color, ui, pos, tile, lane, oldMask, newMask);
    if (all(pos < uint2(p.width, p.height))) {
        if (!(p.encoding & 8u) && (p.encoding & 3u) != 2u) {
            clean = pq_encode((p.encoding & 3u) == 1u ? srgb_decode(clean) : clean, p.whiteNits);
        }
        dest.write(float4(clean, 1), pos);
    }
}

kernel void anr_export(constant AnrConvert &p [[buffer(0)]], device const uint *votes [[buffer(2)]],
                       device const half *slopes [[buffer(5)]], device const uint &cut [[buffer(6)]],
                       texture2d<float, access::read> generated [[texture(0)]],
                       texture2d<float, access::write> output [[texture(1)]],
                       texture2d<float, access::read> color [[texture(2)]],
                       texture2d<float, access::read> ui [[texture(3)]], uint2 pos [[thread_position_in_grid]]) {
    if (any(pos >= uint2(p.width, p.height))) return;
    uint enc = p.encoding & 3u;
    uint mode = p.uiMode & 255u;
    float3 rgb;
    if (cut) {
        if (mode == 2u) {
            float3 hud = ui_rgba(ui, pos, p).rgb;
            rgb = finite_rgb(hud) ? hud : clean_rgb(color, pos, p);
        } else {
            rgb = clean_rgb(color, pos, p);
            if (mode == 1u) {
                float4 hud = ui_rgba(ui, pos, p);
                if (finite_rgb(hud.rgb) && isfinite(hud.a) && hud.a > 0) {
                    rgb = hud.rgb + (1.f - saturate(hud.a)) * rgb;
                }
            }
        }
    } else {
        rgb = generated.read(pos).rgb;
        if (!(p.encoding & 8u) && enc != 2u) {
            rgb = pq_decode(rgb, p.whiteNits);
            if (enc == 1u) rgb = srgb_encode(rgb);
        }
        if (mode == 2u) {
            // Skip reading the UI and scene textures on ~90-95% of non-HUD pixels.
            float slope = float(slopes[pos.y * p.width + pos.x]);
            if (slope >= 0.f) {
                float3 hud = ui_rgba(ui, pos, p).rgb;
                if (finite_rgb(hud)) {
                    float3 clean = matched_clean(clean_rgb(color, pos, p), hud, votes, p);
                    rgb = hud + slope * (rgb - clean);
                    if (!finite_rgb(rgb)) rgb = hud;
                }
            }
        } else if (mode == 1u) {
            float4 hud = ui_rgba(ui, pos, p);
            if (finite_rgb(hud.rgb) && isfinite(hud.a) && hud.a > 0) {
                rgb = hud.rgb + (1.f - saturate(hud.a)) * rgb;
            }
        }
    }
    if (p.qMax > 0.f) rgb = round(saturate(rgb) * p.qMax) / p.qMax;
    if (p.outputSrgb && enc == 1u) rgb = srgb_decode(rgb);
    output.write(float4(rgb, 1), pos + uint2(p.outputX, p.outputY));
}

inline void copy_cut_pixel(constant AnrConvert &p, texture2d<float, access::write> output,
                           texture2d<float, access::read> color, uint2 pos) {
    float3 rgb = clean_rgb(color, pos, p);
    if (p.qMax > 0.f) rgb = round(saturate(rgb) * p.qMax) / p.qMax;
    if (p.outputSrgb && (p.encoding & 3u) == 1u) rgb = srgb_decode(rgb);
    output.write(float4(rgb, 1), pos + uint2(p.outputX, p.outputY));
}

// A running v5.0 hook can still load this library after an update.
kernel void anr_cut_copy(constant AnrConvert &p [[buffer(0)]], device const uint &cut [[buffer(6)]],
                         texture2d<float, access::write> output [[texture(1)]],
                         texture2d<float, access::read> color [[texture(2)]],
                         uint2 pos [[thread_position_in_grid]]) {
    if (!cut || any(pos >= uint2(p.width, p.height))) return;
    copy_cut_pixel(p, output, color, pos);
}

// A 16x16 group covers 16x64 pixels. Most frames only read the cut flag.
kernel void anr_cut_copy_16x64(constant AnrConvert &p [[buffer(0)]], device const uint &cut [[buffer(6)]],
                               texture2d<float, access::write> output [[texture(1)]],
                               texture2d<float, access::read> color [[texture(2)]],
                               uint2 tile [[threadgroup_position_in_grid]],
                               uint2 local [[thread_position_in_threadgroup]]) {
    if (!cut) return;
    const uint2 origin = tile * uint2(16, 64) + local;
    if (origin.x >= p.width) return;
    for (uint row = 0; row < 64; row += 16) {
        const uint2 pos = origin + uint2(0, row);
        if (pos.y >= p.height) break;
        copy_cut_pixel(p, output, color, pos);
    }
}
kernel void anr_retire(device atomic_uint *done [[buffer(0)]]) {
    atomic_store_explicit(done,1u,memory_order_relaxed);
}

// Each of the 30x18 groups owns one rectangular patch of the 320x180 luma grid.
// Per-cell histograms avoid device atomics and a global last-group protocol.
struct CutCell {
    uint hist[128];
    uint sums[2];
    uint valid;
    uint padding;
};

kernel void anr_cut_luma(constant AnrConvert &p [[buffer(0)]], device ushort *luma [[buffer(1)]],
                         device CutCell *cells [[buffer(2)]], device const uint *votes [[buffer(3)]],
                         texture2d<float, access::read> color [[texture(0)]], texture2d<float, access::read> ui [[texture(2)]],
                         texture2d<float, access::read> motion [[texture(1)]], uint2 tile [[threadgroup_position_in_grid]],
                         uint2 xy [[thread_position_in_threadgroup]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[128];
    threadgroup atomic_uint sums[3];
    if (lane < 128) atomic_store_explicit(hist + lane, 0u, memory_order_relaxed);
    if (lane < 3) atomic_store_explicit(sums + lane, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 grid(320, 180);
    const uint2 groups(30, 18);
    uint2 pos = tile * grid / groups + xy;
    uint3 sample = 0;
    if (all(pos < (tile + 1u) * grid / groups)) {
        uint2 extent(p.width, p.height);
        uint2 pixel = ((2u * pos + 1u) * extent) / (2u * grid);
        float3 rgb = clean_rgb(color, pixel, p);
        if ((p.uiMode & 255u) == 2u) rgb = matched_clean(rgb, ui_rgba(ui, pixel, p).rgb, votes, p);
        if (!finite_rgb(rgb)) rgb = 0;
        const float3 rec709(.2126f, .7152f, .0722f);
        float light = (p.encoding & 3u) == 0u ? pq_encode(float3(dot(rgb, rec709)), p.whiteNits).x
                                                : dot(saturate(rgb), rec709);
        uint current = uint(round(saturate(light) * 65535.f));
        luma[p.lumaParity * 57600u + pos.y * 320u + pos.x] = ushort(current);
        if (p.historyValid & 2u) {
            float2 center = float2(pixel) + .5f;
            uint2 render(p.renderWidth, p.renderHeight);
            uint2 mvPixel = min(uint2(center / float2(extent) * float2(render)), render - 1u);
            float2 mv = motion.read(mvPixel + uint2(p.motionX, p.motionY)).xy * float2(p.motionScaleX, p.motionScaleY);
            float2 warped = (center + mv * (float2(extent) / float2(render))) * float2(grid) / float2(extent) - .5f;
            if (all(warped >= 0.f) && all(warped <= float2(grid - 1u))) {
                uint2 lo = min(uint2(warped), grid - 2u);
                float2 w = warped - float2(lo);
                device const ushort *prev = luma + (1u - p.lumaParity) * 57600u + lo.y * 320u + lo.x;
                float past = mix(mix(float(prev[0]), float(prev[1]), w.x), mix(float(prev[320]), float(prev[321]), w.x), w.y);
                uint binPrev = min(uint(past * (64.f / 65535.f)), 63u);
                uint binCur = min(uint(float(current) * (64.f / 65535.f)), 63u);
                atomic_fetch_add_explicit(hist + binPrev, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(hist + 64u + binCur, 1u, memory_order_relaxed);
                sample = uint3(round(past * (1024.f / 65535.f)), round(float(current) * (1024.f / 65535.f)), 1u);
            }
        }
    }
    sample = simd_sum(sample);
    if (simd_is_first()) {
        for (uint i = 0; i < 3; ++i) atomic_fetch_add_explicit(sums + i, sample[i], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device CutCell &cell = cells[tile.y * 30u + tile.x];
    if (lane < 128) cell.hist[lane] = atomic_load_explicit(hist + lane, memory_order_relaxed);
    if (lane < 2) cell.sums[lane] = atomic_load_explicit(sums + lane, memory_order_relaxed);
    if (!lane) cell.valid = atomic_load_explicit(sums + 2, memory_order_relaxed);
}

kernel void anr_cut_decide(constant AnrConvert &p [[buffer(0)]], device CutCell *cells [[buffer(2)]],
                           device uint &cut [[buffer(3)]], device uint *hardFrame [[buffer(4)]],
                           device uint &previousCut [[buffer(5)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint regional[18][64];
    threadgroup uint global[2][64];
    threadgroup float rank[2][64];
    threadgroup float regionRank[18];
    threadgroup uint count[18];
    threadgroup atomic_uint edges[4];
    if (lane < 4) atomic_store_explicit(edges + lane, 0u, memory_order_relaxed);
    for (uint i = lane; i < 18u * 64u; i += 256u) {
        uint region = (i / 64u) % 9u;
        uint first = region / 3u * 180u + region % 3u * 10u;
        uint bin = i % 64u + i / 576u * 64u;
        uint sum = 0u;
        for (uint y = 0; y < 6u; ++y) {
            for (uint x = 0; x < 10u; ++x) sum += cells[first + y * 30u + x].hist[bin];
        }
        regional[i / 64u][i % 64u] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 128u) {
        uint sum = 0u;
        for (uint r = 0; r < 9; ++r) sum += regional[(lane / 64u) * 9u + r][lane % 64u];
        global[lane / 64u][lane % 64u] = sum;
    }
    uint4 flips = 0;
    for (uint i = lane; i < 540u; i += 256u) {
        for (uint axis = 0; axis < 2u; ++axis) {
            if (axis ? i >= 510u : i % 30u == 29u) continue;
            device const CutCell &a = cells[i];
            device const CutCell &b = cells[i + (axis ? 30u : 1u)];
            if (min(a.valid, b.valid) < 32u) continue;
            float2 delta = float2(b.sums[0], b.sums[1]) / float(b.valid) - float2(a.sums[0], a.sums[1]) / float(a.valid);
            if (any(abs(delta) > (1024.f * 4.f / 1023.f))) {
                flips[2u * axis] += uint(sign(delta.x) != sign(delta.y));
                flips[2u * axis + 1u]++;
            }
        }
    }
    flips = simd_sum(flips);
    if (simd_is_first()) {
        for (uint i = 0; i < 4; ++i) atomic_fetch_add_explicit(edges + i, flips[i], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 128u) {
        uint side = lane / 64u;
        uint bin = lane % 64u;
        uint total = 0;
        uint prefix = 0;
        for (uint b = 0; b < 64; ++b) {
            total += global[side][b];
            if (b <= bin) prefix += global[side][b];
        }
        rank[side][bin] = (float(prefix) - .5f * global[side][bin]) / max(float(total), 1.f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 18u) {
        float weighted = 0;
        uint valid = 0;
        for (uint b = 0; b < 64; ++b) {
            weighted += float(regional[lane][b]) * rank[lane / 9u][b];
            valid += regional[lane][b];
        }
        regionRank[lane] = weighted / max(float(valid), 1.f);
        count[lane] = valid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) return;
    float difference = 0;
    uint regions = 0;
    uint valid = 0;
    for (uint r = 0; r < 9; ++r) {
        if (!count[r]) continue;
        difference += abs(regionRank[r] - regionRank[9u + r]);
        valid += count[r];
        ++regions;
    }
    uint peak = 0;
    for (uint b = 0; b < 64; ++b) peak = max(peak, max(global[0][b], global[1][b]));
    float gradient = 0;
    for (uint axis = 0; axis < 2; ++axis) {
        uint changed = atomic_load_explicit(edges + 2u * axis, memory_order_relaxed);
        uint total = atomic_load_explicit(edges + 2u * axis + 1u, memory_order_relaxed);
        gradient += .5f * changed / max(float(total), 1.f);
    }
    bool comparable = (p.historyValid & 2u) != 0u;
    bool structureChanged = difference > .14f * regions && gradient > .40f && peak <= .85f * valid;
    cut = comparable && (valid < .15f * 57600.f || structureChanged);
    // V.B20 also invalidates pair state immediately after a cut; only the
    // cut frame itself bypasses interpolation at export.
    if (cut || (comparable && previousCut)) hardFrame[8] &= ~256u;
    previousCut = cut;
}

// Fullscreen triangle render blit for 3x extra-frame presentation onto any CAMetalDrawable
// (handles framebufferOnly=YES, Retina scaling, and cross-format swapchains).
struct PresentVert {
    float4 pos [[position]];
    float2 uv;
};
vertex PresentVert anr_present_vs(uint vid [[vertex_id]]) {
    PresentVert out;
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    out.uv = float2(uv.x, 1.0f - uv.y);
    out.pos = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}
// Copies the finished frame into an output that shaders cannot write to.
// Texel fetch keeps every pixel exact; there is no filtering or scaling here.
fragment float4 anr_output_fs(PresentVert in [[stage_in]], constant uint2 &origin [[buffer(0)]],
                              texture2d<float, access::read> frame [[texture(0)]]) {
    return frame.read(uint2(in.pos.xy) - origin);
}
fragment float4 anr_present_fs(PresentVert in [[stage_in]],
                               texture2d<float, access::sample> src [[texture(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float4 c = src.sample(s, in.uv);
    return float4(c.rgb, 1.0f);
}

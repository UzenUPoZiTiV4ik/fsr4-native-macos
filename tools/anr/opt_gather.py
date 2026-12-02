# SPDX-License-Identifier: MIT
"""Local Metal specializations of three hash-pinned V.B20 compute passes."""
import hashlib
import re
import sys


# IDs below refer to SPIRV-Cross temporaries, not stable Slang symbols. Use
# the generic translator if a different version emits a different function.
_LANDING_KEY = "fg_lite_landing.slang:trust_phase_neither"
_PHASE_KEY = "fg.slang:phase_gather_sil_pd"
_SOURCE_HASH = {
    _LANDING_KEY: "09a776e7d1777211c161f9d1a3a9ffe94c8f9d2558a3184bafc6e8327996640c",
    _PHASE_KEY: "af5790dcdb3ccf22bb598aff41e008a430ca4af6b38b6e2513f91241030d7a96",
    "fg.slang:reverse_gather": "f64b6e32c9910020466921959b5fa920a55178da5ee7876f95a92840a8186b18",
}


_LANDING = r"""
struct Footprint {
    uint4 indices;
    float4 weights;
};

inline Footprint footprint(float2 coord, uint2 size) {
    float2 pos = clamp(coord, 0.0f, float2(size - 1u));
    uint2 base = uint2(pos);
    uint2 next = min(base + 1u, size - 1u);
    float2 frac = pos - float2(base);
    float2 inv = 1.0f - frac;
    // A tap beyond the clamped edge already has zero weight.
    uint row0 = size.x * base.y;
    uint row1 = size.x * next.y;
    return { uint4(row0 + base.x, row0 + next.x, row1 + base.x, row1 + next.x),
             float4(inv.x * inv.y, frac.x * inv.y, inv.x * frac.y, frac.x * frac.y) };
}

template<typename T>
inline float2 sample_motion(Footprint fp, const device T *values) {
    float2 sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint tap = 0; tap < 4; ++tap) {
        sum += float2(values[fp.indices[tap]]) * fp.weights[tap];
    }
    return sum;
}

inline float2 landing_motion(constant spvDescriptorSetBuffer0 &d, Footprint fp, uint mode, float scale) {
    if (!mode) return sample_motion(fp, d.m_11->_m0);
    if (mode != 2u) return sample_motion(fp, (const device short2 *)d.m_9->_m0) * scale;
    // The affine motion decode commutes with the normalized four-tap sum.
    const device float *params = d.m_10->_m0;
    uint flags = as_type<uint>(params[6]);
    float2 value = sample_motion(fp, (const device half2 *)d.m_9->_m0) * float2(params[0], params[1]);
    if (flags & 1u) value += float2(params[2], params[3]);
    if (flags & 2u) value.x *= params[4];
    if (flags & 4u) value.y *= params[5];
    return value * 0.5f;
}

inline float landing_log(float value) {
    float shifted = 1.0f + value;
    return shifted == 1.0f ? value : log(shifted);
}

kernel void ENTRY(constant spvDescriptorSetBuffer0 &d [[buffer(0)]],
                  uint2 group [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    constant auto &params = *d.m_23;
    if (tid == 0u && all(group == 0u)) d.m_3->_m0[0] = 0u;

    threadgroup float4 partials[32];
    uint2 pixel = group * 16u + uint2(tid & 15u, tid >> 4);
    uint2 size(params._m19, params._m18);
    float4 stats = 0.0f;
    if (all(pixel < size)) {
        uint index = pixel.y * size.x + pixel.x;
        bool packed = params._m44 != 0u;
        bool needsScale = packed || params._m29 || (params._m28 && params._m28 != 2u);
        float scale = needsScale ? max(2.0f * as_type<float>(d.m_5->_m0[0]), 64.0f) / 32767.0f : 0.0f;
        float4 displacement;
        if (packed) {
            uint2 bits = d.m_6->_m0[index];
            displacement = float4(as_type<short4>(bits)) * scale;
        } else {
            displacement = d.m_4->_m0[index];
        }
        Footprint prev = footprint(float2(pixel) + displacement.xy, size);
        Footprint curr = footprint(float2(pixel) + displacement.zw, size);
        float2 prevMotion = params._m29 ? sample_motion(prev, (const device short2 *)d.m_7->_m0) * scale
                                        : sample_motion(prev, d.m_8->_m0);
        float2 currMotion = landing_motion(d, curr, params._m28, scale);
        float2 confidence = packed ? float2(d.m_13->_m0[index]) : d.m_14->_m0[index];
        float2 missing = 1.0f - min(confidence * 4.0f, 1.0f);
        stats = float4(length(displacement.xy + prevMotion * params._m24),
                       length(displacement.zw + currMotion * (1.0f - params._m24)),
                       1.0f, missing.x * missing.y);
    }
    stats += simd_shuffle_xor(stats, 1);
    stats += simd_shuffle_xor(stats, 2);
    stats += simd_shuffle_xor(stats, 16);
    // Each SIMD32 owns two adjacent 16-pixel rows; four lanes publish 4x2 sums.
    if ((tid & 19u) == 0u) partials[(tid / 32u) * 4u + (tid & 15u) / 4u] = stats;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 16u) return;
    uint partial = (tid / 4u) * 8u + (tid & 3u);
    stats = partials[partial] + partials[partial + 4u];
    uint2 coarse = group * 4u + uint2(tid & 3u, tid >> 2);
    uint2 coarseSize(params._m21, params._m20);
    if (any(coarse >= coarseSize)) return;
    uint dst = coarse.y * coarseSize.x + coarse.x;
    Footprint color = footprint(float2(coarse) + d.m_16->_m0[dst].zw * 0.25f, coarseSize);
    float3 warped = 0.0f;
    #pragma clang loop unroll(full)
    for (uint tap = 0; tap < 4; ++tap) {
        warped += d.m_17->_m0[color.indices[tap]].xyz * color.weights[tap];
    }
    d.m_18->_m0[dst] = float4(warped, landing_log(stats.x / stats.z));
    d.m_18->_m0[coarseSize.x * coarseSize.y + dst] = float4(d.m_17->_m0[dst].xyz, landing_log(stats.y / stats.z));
    d.m_19->_m0[dst] = stats.w / stats.z;
}
"""


def _readonly(msl, ids):
    fields = "|".join(str(field) for field in ids)
    return re.sub(r"    device (\w+\* m_(?:" + fields + r") )", r"    const device \1", msl)


_PHASE = r"""
// Seven 8x8 source blocks fit with full-precision bilinear fractions. The
// remaining threads still clear bins, gather both result rows and synchronize.
enum : uint { kBatchBlocks = 7, kBatchSamples = kBatchBlocks * 64 };
struct BinBatch {
    float4 samples[kBatchSamples];
    atomic_uint heads[33 * 33];
    float2 fractions[kBatchSamples];
    ushort links[kBatchSamples];
};

struct PhaseOverflow {
    float sums[5 * 512];
    uint list[512];
};

struct PhaseFinalReduce {
    float partial[7 * 128];
};

union GatherTile {
    BinBatch bins;
    PhaseOverflow overflow;
    PhaseFinalReduce finalReduce;
};

static_assert(sizeof(GatherTile) <= 16380, "phase gather exceeds the 16 KB occupancy target");

struct PhaseSampleValue {
    float2 motion;
    float depth;
    float weight;
};

template<int PASS>
inline float2 phase_motion(constant spvDescriptorSetBuffer0 &d, uint index) {
    constant auto &params = *d.m_35;
    if (PASS == 0) {
        if (params._m11 != 0u) {
            const uint packed = d.m_3->_m0[index];
            const float scale = precise::max(2.0 * as_type<float>(d.m_4->_m0[0]), 64.0) * 3.0518509447574615478515625e-05;
            return float2(float(int(packed << uint(16)) >> 16), float(int(packed) >> 16)) * scale;
        }
        return d.m_5->_m0[index];
    }

    if (params._m10 == 2u) {
        const float4 affine = float4(d.m_7->_m0[0], d.m_7->_m0[1], d.m_7->_m0[2], d.m_7->_m0[3]);
        const uint flags = as_type<uint>(d.m_7->_m0[6]);
        const uint packed = d.m_6->_m0[index];
        float2 value = spvFMul(float2(float(as_type<half>(ushort(packed & 65535u))),
                                      float(as_type<half>(ushort(packed >> uint(16))))), affine.xy);
        if ((flags & 1u) != 0u) value = spvFAdd(value, affine.zw);
        if ((flags & 2u) != 0u) value.x = spvFMul(value.x, d.m_7->_m0[4]);
        if ((flags & 4u) != 0u) value.y = spvFMul(value.y, d.m_7->_m0[5]);
        return value * float2(0.5);
    }
    if (params._m10 != 0u) {
        const uint packed = d.m_6->_m0[index];
        const float scale = precise::max(2.0 * as_type<float>(d.m_4->_m0[0]), 64.0) * 3.0518509447574615478515625e-05;
        return float2(float(int(packed << uint(16)) >> 16), float(int(packed) >> 16)) * scale;
    }
    return d.m_8->_m0[index];
}

template<int PASS>
inline PhaseSampleValue phase_sample(constant spvDescriptorSetBuffer0 &d, uint index, float depthBias) {
    constant auto &params = *d.m_35;
    const float timeScale = PASS == 0 ? params._m8 : 1.0f - params._m8;
    const float2 motion = phase_motion<PASS>(d, index) * timeScale;
    const uint pairIndex = index * 8u;
    float2 confidence;
    float sourceDepth;
    if (PASS == 0) {
        confidence = as_type<float2>(uint2(d.m_9->_m0[pairIndex / 4u], d.m_9->_m0[(pairIndex + 4u) / 4u]));
        sourceDepth = d.m_10->_m0[index];
    } else {
        confidence = as_type<float2>(uint2(d.m_11->_m0[pairIndex / 4u], d.m_11->_m0[(pairIndex + 4u) / 4u]));
        sourceDepth = d.m_12->_m0[index];
    }
    const float scaledDepth = timeScale * sourceDepth;
    const float sigmoidInput = ((confidence.x - depthBias) - (params._m21 * scaledDepth)) * 0.066666670143604278564453125;
    const float weight = exp(30.0 * (1.0 - (2.0 / (exp(fast::clamp(sigmoidInput, -30.0, 30.0)) + 1.0))));
    return { motion, confidence.y + scaledDepth, weight };
}

inline void phase_scatter_sample(threadgroup float *sums,
                                 uint halfIndex,
                                 int2 tileOrigin,
                                 uint2 imageSize,
                                 float2 pos,
                                 PhaseSampleValue sample) {
    const float2 base = floor(pos);
    const float2 frac = pos - base;
    const float2 inv = 1.0f - frac;
    const float weights[4] = { inv.x * inv.y, frac.x * inv.y, inv.x * frac.y, frac.x * frac.y };
    const int2 localBase = int2(clamp(base - float2(tileOrigin), float2(-2.0), float2(33.0)));
    const int halfStart = int(halfIndex * 16u);
    const float4 payload = float4((-sample.motion) * sample.weight, sample.weight, 1.0);

    #pragma clang loop unroll(full)
    for (uint tap = 0; tap < 4; ++tap) {
        const int2 local = localBase + int2(int(tap & 1u), int(tap >> 1u));
        const bool inTile = all(local >= int2(0)) && all(local < int2(32));
        const bool inImage = inTile && all((tileOrigin + local) < int2(imageSize));
        const float tapWeight = weights[tap];
        if (!inImage || tapWeight == 0.0f || local.y < halfStart || local.y >= halfStart + 16) {
            continue;
        }
        const uint dst = (uint(local.y - halfStart) * 32u) + uint(local.x);
        const float4 contribution = payload * tapWeight;
        tg_atomic_add_f32_void(&sums[dst], contribution.x);
        tg_atomic_add_f32_void(&sums[dst + 512u], contribution.y);
        tg_atomic_add_f32_void(&sums[dst + 1024u], contribution.z);
        tg_atomic_add_f32_void(&sums[dst + 1536u], contribution.w);
        tg_atomic_add_f32_void(&sums[dst + 2048u], (sample.depth * sample.weight) * tapWeight);
    }
}

template<int PASS>
inline void phase_fast_batch(constant spvDescriptorSetBuffer0 &d,
                             uint3 gl_WorkGroupID,
                             uint tid,
                             uint tileIndex,
                             uint count,
                             float depthBias,
                             threadgroup GatherTile &storage,
                             thread float4 (&accum)[2],
                             thread float (&depth)[2]) {
    constant auto &params = *d.m_35;
    threadgroup auto &bins = storage.bins;
    for (uint first = 0; first < count; first += kBatchBlocks) {
        for (uint bin = tid; bin < 1089u; bin += 512u) {
            atomic_store_explicit(&bins.heads[bin], 512u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint item = first + tid / 64u;
        if (tid < kBatchSamples && item < count) {
            const uint block = d.m_17->_m0[tileIndex * 128u + item];
            const uint sx = (block % params._m25) * 8u + (tid & 7u);
            const uint sy = (block / params._m25) * 8u + ((tid >> 3) & 7u);
            if (sx < params._m24 && sy < params._m23) {
                const uint index = sy * params._m1 + sx;
                const PhaseSampleValue sample = phase_sample<PASS>(d, index, depthBias);
                const float2 pos = float2(sx, sy) + sample.motion;
                const float2 base = floor(pos);
                const int2 local = int2(clamp(base - float2(gl_WorkGroupID.xy * 32u), -2.0f, 33.0f));
                if (all(local >= -1) && all(local < 32)) {
                    const uint bin = uint(local.y + 1) * 33u + uint(local.x + 1);
                    bins.links[tid] = ushort(atomic_exchange_explicit(&bins.heads[bin], tid, memory_order_relaxed));
                    bins.fractions[tid] = pos - base;
                    bins.samples[tid] = float4((-sample.motion) * sample.weight,
                                               sample.weight,
                                               sample.depth * sample.weight);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint x = tid & 31u;
        const uint rowGroup = tid >> 5;
        const uint y0 = 2u * rowGroup;
        const uint row0Offset = y0 * 33u + x;
        #pragma clang loop unroll(full)
        for (uint dx = 0; dx < 2u; ++dx) {
            const uint bx = row0Offset + (1u - dx);
            const float wx = dx ? 1.0f : -1.0f; // multiplier applied via frac/inv below
            (void)wx;
            // Top halo bin (by = y0): contributes to row 0 with wy = frac.y.
            {
                uint node = atomic_load_explicit(&bins.heads[bx], memory_order_relaxed);
                while (node != 512u) {
                    const float2 frac = bins.fractions[node];
                    const float fx = dx ? frac.x : (1.0f - frac.x);
                    const float weight = fx * frac.y;
                    if (weight != 0.0f) {
                        const float4 sample = bins.samples[node];
                        accum[0] += float4(sample.xyz, 1.0f) * weight;
                        depth[0] += sample.w * weight;
                    }
                    node = bins.links[node];
                }
            }
            // Shared middle bin (by = y0 + 1): loaded once for both row 0 (1 - frac.y) and row 1 (frac.y).
            {
                uint node = atomic_load_explicit(&bins.heads[bx + 33u], memory_order_relaxed);
                while (node != 512u) {
                    const float2 frac = bins.fractions[node];
                    const float fx = dx ? frac.x : (1.0f - frac.x);
                    if (fx != 0.0f) {
                        const float4 sample = bins.samples[node];
                        const float4 s4 = float4(sample.xyz, 1.0f) * fx;
                        const float dw = sample.w * fx;
                        const float w0 = 1.0f - frac.y;
                        const float w1 = frac.y;
                        if (w0 != 0.0f) {
                            accum[0] += s4 * w0;
                            depth[0] += dw * w0;
                        }
                        if (w1 != 0.0f) {
                            accum[1] += s4 * w1;
                            depth[1] += dw * w1;
                        }
                    }
                    node = bins.links[node];
                }
            }
            // Bottom halo bin (by = y0 + 2): contributes to row 1 with wy = 1 - frac.y.
            {
                uint node = atomic_load_explicit(&bins.heads[bx + 66u], memory_order_relaxed);
                while (node != 512u) {
                    const float2 frac = bins.fractions[node];
                    const float fx = dx ? frac.x : (1.0f - frac.x);
                    const float weight = fx * (1.0f - frac.y);
                    if (weight != 0.0f) {
                        const float4 sample = bins.samples[node];
                        accum[1] += float4(sample.xyz, 1.0f) * weight;
                        depth[1] += sample.w * weight;
                    }
                    node = bins.links[node];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline bool phase_block_intersects(constant spvDescriptorSetBuffer0 &d,
                                   uint3 gl_WorkGroupID,
                                   uint block,
                                   uint boundsIndex,
                                   float filterScale) {
    constant auto &params = *d.m_35;
    const uint sx = (block % params._m25) * 8u;
    const uint sy = (block / params._m25) * 8u;
    const float4 bounds = d.m_19->_m0[boundsIndex];
    const float2 farCorner = float2(float(max(params._m24, params._m23)) + 2.0);
    const float2 lowPos = float2(float(sx) + filterScale * bounds.x,
                                 float(sy) + filterScale * bounds.y);
    const float2 highPos = float2(float(min(sx + 8u, params._m24) - 1u) + filterScale * bounds.z,
                                  float(min(sy + 8u, params._m23) - 1u) + filterScale * bounds.w);
    const int2 lower = max(int2(fast::clamp(floor(lowPos), float2(-2.0), farCorner)), int2(0));
    const int2 upper = min(int2(fast::clamp(floor(highPos) + float2(1.0), float2(-2.0), farCorner)),
                           int2(int(params._m24 - 1u), int(params._m23 - 1u)));
    if (any(lower > upper)) {
        return false;
    }
    const int2 group = int2(gl_WorkGroupID.xy);
    return all(group >= lower / int2(32)) && all(group <= upper / int2(32));
}

template<int PASS>
inline void phase_scan_overflow(constant spvDescriptorSetBuffer0 &d,
                                uint3 gl_WorkGroupID,
                                uint tid,
                                bool shortList,
                                float depthBias,
                                threadgroup GatherTile &storage,
                                threadgroup uint &scanCount,
                                thread float4 (&accum)[2],
                                thread float (&depth)[2]) {
    constant auto &params = *d.m_35;
    const uint totalTiles = params._m27 * params._m28;
    const uint totalBlocks = params._m25 * params._m26;
    const uint scanTotal = shortList ? d.m_15->_m0[2u * totalTiles + uint(PASS)] : totalBlocks;
    const float filterScale = params._m30 == 0u ? 1.0f
        : (PASS == 0 ? params._m31 : 1.0f - params._m31);
    threadgroup float *sums = &storage.overflow.sums[0];

    for (uint chunk = 0; chunk < scanTotal; chunk += 512u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            scanCount = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint candidate = chunk + tid;
        if (candidate < scanTotal) {
            const uint listOffset = PASS == 0 ? 0u : totalBlocks;
            const uint block = shortList ? d.m_18->_m0[listOffset + candidate] : candidate;
            const uint boundsIndex = PASS == 0 ? block : totalBlocks + block;
            if (phase_block_intersects(d, gl_WorkGroupID, block, boundsIndex, filterScale)) {
                const uint slot = atomic_fetch_add_explicit((threadgroup atomic_uint *)&scanCount, 1u, memory_order_relaxed);
                storage.overflow.list[slot] = block;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nearbyCount = scanCount;

        for (uint halfPass = 0; halfPass < 2; ++halfPass) {
            for (uint index = tid; index < 5u * 512u; index += 512u) {
                sums[index] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint item = tid / 64u; item < nearbyCount; item += 8u) {
                const uint block = storage.overflow.list[item];
                const uint sx = (block % params._m25) * 8u + (tid & 7u);
                const uint sy = (block / params._m25) * 8u + ((tid >> 3) & 7u);
                if (sx < params._m24 && sy < params._m23) {
                    const uint index = sy * params._m1 + sx;
                    const PhaseSampleValue sample = phase_sample<PASS>(d, index, depthBias);
                    const float2 pos = float2(sx, sy) + sample.motion;
                    phase_scatter_sample(sums, halfPass, int2(gl_WorkGroupID.xy * 32u),
                                         uint2(params._m24, params._m23), pos, sample);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint rowGroup = tid >> 5;
            const uint threadHalf = rowGroup < 8u ? 0u : 1u;
            if (threadHalf == halfPass) {
                const uint x = tid & 31u;
                #pragma clang loop unroll(full)
                for (uint row = 0; row < 2; ++row) {
                    const uint y = 2u * rowGroup + row - halfPass * 16u;
                    const uint dst = y * 32u + x;
                    accum[row] += float4(sums[dst], sums[dst + 512u], sums[dst + 1024u], sums[dst + 1536u]);
                    depth[row] += sums[dst + 2048u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template<int PASS>
inline void phase_accumulate_pass(constant spvDescriptorSetBuffer0 &d,
                                  uint3 gl_WorkGroupID,
                                  uint tid,
                                  float depthBias,
                                  threadgroup GatherTile &storage,
                                  threadgroup uint &scanCount,
                                  thread float4 (&accum)[2],
                                  thread float (&depth)[2]) {
    constant auto &params = *d.m_35;
    const uint totalTiles = params._m27 * params._m28;
    const uint tileIndex = (PASS == 0 ? 0u : totalTiles) + gl_WorkGroupID.y * params._m27 + gl_WorkGroupID.x;
    if (tid == 0u) {
        scanCount = d.m_15->_m0[tileIndex];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = scanCount;
    const bool shortList = count <= 128u;
    if (shortList) {
        phase_fast_batch<PASS>(d, gl_WorkGroupID, tid, tileIndex, count, depthBias, storage, accum, depth);
    }
    phase_scan_overflow<PASS>(d, gl_WorkGroupID, tid, shortList, depthBias, storage, scanCount, accum, depth);
}

inline void phase_write_mip_stats(constant spvDescriptorSetBuffer0 &d,
                                  uint3 gl_WorkGroupID,
                                  uint tid,
                                  threadgroup GatherTile &storage,
                                  thread float (&stats)[7]) {
    constant auto &params = *d.m_35;
    // Reduce each 4x2 strip in registers before touching threadgroup memory
    // (cuts TG footprint from 14 KB to 3.5 KB and removes the 4x4 mip barrier).
    #pragma clang loop unroll(full)
    for (uint component = 0; component < 7; ++component) {
        float v = stats[component];
        v += simd_shuffle_xor(v, 1u);
        v += simd_shuffle_xor(v, 2u);
        stats[component] = v;
    }
    threadgroup float *partial = &storage.finalReduce.partial[0];
    if ((tid & 3u) == 0u) {
        const uint slot = (tid >> 2) * 7u;
        #pragma clang loop unroll(full)
        for (uint component = 0; component < 7; ++component) {
            partial[slot + component] = stats[component];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint x = tid & 7u;
        const uint y = tid >> 3;
        const uint src0 = (2u * y * 8u + x) * 7u;
        const uint src1 = ((2u * y + 1u) * 8u + x) * 7u;
        float sum[7];
        #pragma clang loop unroll(full)
        for (uint component = 0; component < 7; ++component) {
            sum[component] = partial[src0 + component] + partial[src1 + component];
        }
        if (sum[6] > 0.0f) {
            const uint2 pos = gl_WorkGroupID.xy * uint2(8u) + uint2(x, y);
            const uint dst = pos.y * params._m17 + pos.x;
            d.m_29->_m0[dst] = float4(sum[0], sum[1], sum[2], sum[3]) / float4(sum[6]);
            d.m_30->_m0[dst] = float2(sum[4], sum[5]) / float2(sum[6]);
        }
        if (params._m22 == 0u) {
            // Rows 0..3 are in simdgroup 0 and rows 4..7 are in simdgroup 1;
            // xor 1 merges adjacent X pairs and xor 8 merges adjacent Y pairs in-register.
            #pragma clang loop unroll(full)
            for (uint component = 0; component < 7; ++component) {
                float v = sum[component];
                v += simd_shuffle_xor(v, 1u);
                v += simd_shuffle_xor(v, 8u);
                sum[component] = v;
            }
            if ((tid & 9u) == 0u && sum[6] > 0.0f) {
                const uint2 pos = gl_WorkGroupID.xy * uint2(4u) + uint2(x >> 1, y >> 1);
                const uint dst = pos.y * params._m19 + pos.x;
                d.m_31->_m0[dst] = float4(sum[0], sum[1], sum[2], sum[3]) / float4(sum[6]);
                d.m_32->_m0[dst] = float2(sum[4], sum[5]) / float2(sum[6]);
            }
        }
    }
}

kernel void __ENTRY_NAME__(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]],
                           uint3 gl_WorkGroupID [[threadgroup_position_in_grid]],
                           uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]])
{
    threadgroup GatherTile storage;
    threadgroup uint scanCount;
    const uint tid = gl_LocalInvocationID.x;
    constant auto &params = *spvDescriptorSet0.m_35;

    if (tid == 0u && gl_WorkGroupID.x == 0u && gl_WorkGroupID.y == 0u) {
        spvDescriptorSet0.m_20->_m0[0] = 0u;
    }
    const float depthA = spvDescriptorSet0.m_21->_m0[2];
    const float depthB = spvDescriptorSet0.m_22->_m0[2];
    const float depthBias = params._m21 * (depthA - depthB);

    float4 firstAccum[2] = {};
    float firstDepth[2] = {};
    phase_accumulate_pass<0>(spvDescriptorSet0, gl_WorkGroupID, tid, depthBias,
                             storage, scanCount, firstAccum, firstDepth);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 secondAccum[2] = {};
    float secondDepth[2] = {};
    phase_accumulate_pass<1>(spvDescriptorSet0, gl_WorkGroupID, tid, depthBias,
                             storage, scanCount, secondAccum, secondDepth);

    const uint x = tid & 31u;
    const uint rowGroup = tid >> 5;
    float stats[7] = {};
    #pragma clang loop unroll(full)
    for (uint row = 0; row < 2; ++row) {
        const uint yLocal = 2u * rowGroup + row;
        const uint2 pixel = gl_WorkGroupID.xy * 32u + uint2(x, yLocal);
        if (pixel.x >= params._m1 || pixel.y >= params._m0) {
            continue;
        }
        const uint index = pixel.y * params._m1 + pixel.x;
        const float4 first = firstAccum[row];
        const float4 second = secondAccum[row];
        const float firstCoverage = precise::min(4.0 * first.w, 1.0);
        const float secondCoverage = precise::min(4.0 * second.w, 1.0);
        const bool firstValid = first.z > 0.0f;
        const bool secondValid = second.z > 0.0f;
        const float2 firstFlow = firstValid ? first.xy / float2(first.z) : float2(0.0);
        const float2 secondFlow = secondValid ? second.xy / float2(second.z) : float2(0.0);
        const bool needsFill = firstCoverage < 1.0f || secondCoverage < 1.0f;

        float2 outFirst = firstFlow;
        float2 outSecond = secondFlow;
        if (needsFill) {
            const float2 motionFirst = phase_motion<0>(spvDescriptorSet0, index);
            const float2 motionSecond = phase_motion<1>(spvDescriptorSet0, index);
            const float inverse = 1.0f - params._m8;
            outSecond = (secondFlow * secondCoverage) +
                (((motionFirst * (inverse * inverse)) - (motionSecond * (params._m8 * inverse))) * (1.0f - secondCoverage));
            outFirst = (firstFlow * firstCoverage) +
                (((motionFirst * ((-params._m8) * inverse)) + (motionSecond * (params._m8 * params._m8))) * (1.0f - firstCoverage));
        }

        const float firstConfidence = precise::min(first.w, 1.0);
        const float secondConfidence = precise::min(second.w, 1.0);
        const float firstDepthOut = ((firstConfidence >= 0.25f) ? firstValid : false)
            ? firstDepth[row] / first.z : as_type<float>(0x7f800000u);
        const float secondDepthOut = ((secondConfidence >= 0.25f) ? secondValid : false)
            ? secondDepth[row] / second.z : as_type<float>(0x7f800000u);
        spvDescriptorSet0.m_23->_m0[index] = float2(firstDepthOut, secondDepthOut);

        if (params._m15 != 0u) {
            const float scale = precise::max(2.0 * as_type<float>(spvDescriptorSet0.m_4->_m0[0]), 64.0) * 3.0518509447574615478515625e-05;
            const float2 scale2 = float2(scale);
            const int2 packedFirst = int2(fast::clamp(round(outFirst / scale2), float2(-32767.0), float2(32767.0)));
            const int2 packedSecond = int2(fast::clamp(round(outSecond / scale2), float2(-32767.0), float2(32767.0)));
            spvDescriptorSet0.m_24->_m0[index] = uint2((uint(packedFirst.x) & 65535u) | (uint(packedFirst.y) << uint(16)),
                                                       (uint(packedSecond.x) & 65535u) | (uint(packedSecond.y) << uint(16)));
            spvDescriptorSet0.m_25->_m0[index] = half2(float2(firstConfidence, secondConfidence));
        } else {
            spvDescriptorSet0.m_26->_m0[index] = float4(outFirst, outSecond);
            spvDescriptorSet0.m_27->_m0[2u * index] = firstConfidence;
            spvDescriptorSet0.m_27->_m0[2u * index + 1u] = secondConfidence;
        }

        const float values[7] = { outFirst.x, outFirst.y, outSecond.x, outSecond.y,
                                  firstConfidence, secondConfidence, 1.0f };
        #pragma clang loop unroll(full)
        for (uint component = 0; component < 7; ++component) {
            stats[component] += values[component];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    phase_write_mip_stats(spvDescriptorSet0, gl_WorkGroupID, tid, storage, stats);
}
"""


_CODEC = r"""
struct MotionCodec {
    float4 affine;
    float2 stretch;
    uint flags;
    float scale;
};

inline MotionCodec load_codec(uint mode, bool needsScale, const device uint *peak, const device float *params) {
    MotionCodec codec = {};
    if (mode == 2u) {
        codec.affine = float4(*(const device packed_float4 *)params);
        codec.stretch = float2(*(const device packed_float2 *)(params + 4));
        codec.flags = as_type<uint>(params[6]);
    }
    if (needsScale) codec.scale = precise::max(2.0f * as_type<float>(peak[0]), 64.0f) * (1.0f / 32767.0f);
    return codec;
}

inline float2 decode_affine(float2 raw, MotionCodec codec) {
    float2 value = raw * codec.affine.xy;
    if (codec.flags & 1u) value += codec.affine.zw;
    if (codec.flags & 2u) value.x *= codec.stretch.x;
    if (codec.flags & 4u) value.y *= codec.stretch.y;
    return value * 0.5f;
}
"""



_BIN_WALK = r"""
// One lane owns one source column. Keep the two output rows in registers;
// the adjacent SIMD lane consumes the right-hand bilinear contributions.
struct BinSums {
    float4 value[2];
    float depth[2];
};

inline float4 bin_sample(float4 sample) { return sample; }
inline float4 bin_sample(packed_float3 sample) { return float4(float3(sample), 0.0f); }

template<bool WithDepth, uint BinRow>
inline void add_bin_sample(thread BinSums &sum, float4 sample, float fx, float fy) {
    if (fx == 0.0f) return;
    float4 value = float4(sample.xyz, 1.0f);
    if (BinRow == 1u) {
        value *= fx;
        const float depth = sample.w * fx;
        if (fy != 1.0f) {
            sum.value[0] += value * (1.0f - fy);
            if (WithDepth) sum.depth[0] += depth * (1.0f - fy);
        }
        if (fy != 0.0f) {
            sum.value[1] += value * fy;
            if (WithDepth) sum.depth[1] += depth * fy;
        }
    } else {
        const uint row = BinRow / 2u;
        const float weight = fx * (BinRow == 0u ? fy : 1.0f - fy);
        if (weight != 0.0f) {
            sum.value[row] += value * weight;
            if (WithDepth) sum.depth[row] += sample.w * weight;
        }
    }
}

template<bool WithDepth, bool Halo, uint BinRow, typename Batch>
inline void walk_bin(threadgroup const Batch &bins, uint column,
                     thread BinSums &self, thread BinSums &right) {
    uint node = bins.heads[column + BinRow * 33u];
    while (node != 512u) {
        const float2 frac = bins.fractions[node];
        const float4 sample = bin_sample(bins.samples[node]);
        if (!Halo) add_bin_sample<WithDepth, BinRow>(self, sample, 1.0f - frac.x, frac.y);
        add_bin_sample<WithDepth, BinRow>(right, sample, frac.x, frac.y);
        node = bins.links[node];
    }
}

template<bool WithDepth, bool Halo, typename Batch>
inline void walk_column(threadgroup const Batch &bins, uint column,
                        thread BinSums &self, thread BinSums &right) {
    walk_bin<WithDepth, Halo, 0>(bins, column, self, right);
    walk_bin<WithDepth, Halo, 1>(bins, column, self, right);
    walk_bin<WithDepth, Halo, 2>(bins, column, self, right);
}

template<bool WithDepth, typename Batch>
inline void gather_columns(threadgroup const Batch &bins, uint tid, thread BinSums &sum) {
    const uint lane = tid & 31u;
    const uint column = (tid >> 5u) * 66u + lane;
    BinSums right = {};
    walk_column<WithDepth, false>(bins, column + 1u, sum, right);
    BinSums left = {};
    #pragma clang loop unroll(full)
    for (uint row = 0; row < 2; ++row) {
        left.value[row] = simd_shuffle_up(right.value[row], 1u);
        if (WithDepth) left.depth[row] = simd_shuffle_up(right.depth[row], 1u);
    }
    if (lane == 0u) {
        left = {};
        walk_column<WithDepth, true>(bins, column, sum, left);
    }
    #pragma clang loop unroll(full)
    for (uint row = 0; row < 2; ++row) {
        sum.value[row] += left.value[row];
        if (WithDepth) sum.depth[row] += left.depth[row];
    }
}
"""



_REVERSE = r"""
struct BinBatch {
    // No depth component in the reverse pass. Use those four bytes for the
    // original float2 interpolation fraction rather than quantizing it.
    packed_float3 samples[512];
    uint heads[33 * 33];
    float2 fractions[512];
    ushort links[512];
};

struct ReverseOverflow {
    float sums[4 * 512];
    uint list[512];
};

struct ReverseMip {
    packed_float3 first[256];
    packed_float3 fourth[4];
};

union GatherTile {
    BinBatch bins;
    ReverseOverflow overflow;
    ReverseMip mip;
};

static_assert(sizeof(GatherTile) <= 16380, "reverse gather exceeds the 16 KB occupancy target");

struct ReverseSampleValue {
    float2 motion;
    float weight;
};

inline float2 reverse_motion(constant spvDescriptorSetBuffer0 &d, uint index, MotionCodec codec) {
    constant auto &params = *d.m_29;
    if (params._m10 == 2u) {
        return decode_affine(float2(as_type<half2>(d.m_27->_m0[index])), codec);
    }
    if (params._m10 != 0u) return float2(as_type<short2>(d.m_27->_m0[index])) * codec.scale;
    return d.m_26->_m0[index];
}

inline ReverseSampleValue reverse_sample(constant spvDescriptorSetBuffer0 &d, uint index, MotionCodec codec) {
    const float2 motion = reverse_motion(d, index, codec);
    const float confidence = d.m_24->_m0[index];
    const float bias = d.m_25->_m0[2];
    const float logit = (log(precise::max(confidence, 9.9999999747524270787835121154785e-07)) - bias) * -0.3333333432674407958984375;
    const float weight = exp(30.0 * precise::tanh(fast::clamp(logit, -15.0, 15.0)));
    return { motion, weight };
}

inline void reverse_fast_batch(constant spvDescriptorSetBuffer0 &d,
                               uint3 gl_WorkGroupID,
                               uint tid,
                               uint tileIndex,
                               uint count,
                               MotionCodec codec,
                               threadgroup GatherTile &storage,
                               thread float4 (&accum)[2]) {
    constant auto &params = *d.m_29;
    threadgroup auto &bins = storage.bins;
    for (uint first = 0; first < count; first += 8u) {
        for (uint bin = tid; bin < 1089u; bin += 512u) {
            bins.heads[bin] = 512u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint item = first + tid / 64u;
        if (item < count) {
            const uint block = d.m_7->_m0[tileIndex * 128u + item];
            const uint sx = (block % params._m25) * 8u + (tid & 7u);
            const uint sy = (block / params._m25) * 8u + ((tid >> 3) & 7u);
            if (sx < params._m24 && sy < params._m23) {
                const uint index = sy * params._m1 + sx;
                const ReverseSampleValue sample = reverse_sample(d, index, codec);
                const float2 pos = float2(sx, sy) + sample.motion;
                const float2 base = floor(pos);
                const int2 local = int2(clamp(base - float2(gl_WorkGroupID.xy * 32u), -2.0f, 33.0f));
                if (all(local >= -1) && all(local < 32)) {
                    const uint bin = uint(local.y + 1) * 33u + uint(local.x + 1);
                    bins.links[tid] = ushort(atomic_exchange_explicit((threadgroup atomic_uint *)&bins.heads[bin], tid, memory_order_relaxed));
                    bins.fractions[tid] = pos - base;
                    bins.samples[tid] = packed_float3(float3((-sample.motion) * sample.weight, sample.weight));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        BinSums sum = {};
        #pragma clang loop unroll(full)
        for (uint row = 0; row < 2; ++row) {
            sum.value[row] = accum[row];
        }
        gather_columns<false>(bins, tid, sum);
        #pragma clang loop unroll(full)
        for (uint row = 0; row < 2; ++row) {
            accum[row] = sum.value[row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline bool reverse_block_intersects(constant spvDescriptorSetBuffer0 &d,
                                     uint3 gl_WorkGroupID,
                                     uint block,
                                     float filterScale) {
    constant auto &params = *d.m_29;
    const uint totalBlocks = params._m25 * params._m26;
    const uint sx = (block % params._m25) * 8u;
    const uint sy = (block / params._m25) * 8u;
    const float4 bounds = d.m_9->_m0[totalBlocks + block];
    const float2 farCorner = float2(float(max(params._m24, params._m23)) + 2.0);
    const float2 lowPos = float2(float(sx) + filterScale * bounds.x,
                                 float(sy) + filterScale * bounds.y);
    const float2 highPos = float2(float(min(sx + 8u, params._m24) - 1u) + filterScale * bounds.z,
                                  float(min(sy + 8u, params._m23) - 1u) + filterScale * bounds.w);
    const int2 lower = max(int2(fast::clamp(floor(lowPos), float2(-2.0), farCorner)), int2(0));
    const int2 upper = min(int2(fast::clamp(floor(highPos) + float2(1.0), float2(-2.0), farCorner)),
                           int2(int(params._m24 - 1u), int(params._m23 - 1u)));
    if (any(lower > upper)) {
        return false;
    }
    const int2 group = int2(gl_WorkGroupID.xy);
    return all(group >= lower / int2(32)) && all(group <= upper / int2(32));
}

inline void reverse_scatter_sample(threadgroup float *sums,
                                   uint halfIndex,
                                   int2 tileOrigin,
                                   uint2 imageSize,
                                   float2 pos,
                                   ReverseSampleValue sample) {
    const float2 base = floor(pos);
    const float2 frac = pos - base;
    const float2 inv = 1.0f - frac;
    const float weights[4] = { inv.x * inv.y, frac.x * inv.y, inv.x * frac.y, frac.x * frac.y };
    const int2 localBase = int2(clamp(base - float2(tileOrigin), float2(-2.0), float2(33.0)));
    const int halfStart = int(halfIndex * 16u);
    const float4 payload = float4((-sample.motion) * sample.weight, sample.weight, 1.0);

    #pragma clang loop unroll(full)
    for (uint tap = 0; tap < 4; ++tap) {
        const int2 local = localBase + int2(int(tap & 1u), int(tap >> 1u));
        const bool inTile = all(local >= int2(0)) && all(local < int2(32));
        const bool inImage = inTile && all((tileOrigin + local) < int2(imageSize));
        const float tapWeight = weights[tap];
        if (!inImage || tapWeight == 0.0f || local.y < halfStart || local.y >= halfStart + 16) {
            continue;
        }
        const uint dst = (uint(local.y - halfStart) * 32u) + uint(local.x);
        const float4 contribution = payload * tapWeight;
        tg_atomic_add_f32_void(&sums[dst], contribution.x);
        tg_atomic_add_f32_void(&sums[dst + 512u], contribution.y);
        tg_atomic_add_f32_void(&sums[dst + 1024u], contribution.z);
        tg_atomic_add_f32_void(&sums[dst + 1536u], contribution.w);
    }
}

inline void reverse_scan_overflow(constant spvDescriptorSetBuffer0 &d,
                                  uint3 gl_WorkGroupID,
                                  uint tid,
                                  bool shortList,
                                  MotionCodec codec,
                                  threadgroup GatherTile &storage,
                                  threadgroup uint &scanCount,
                                  thread float4 (&accum)[2]) {
    constant auto &params = *d.m_29;
    const uint totalTiles = params._m27 * params._m28;
    const uint totalBlocks = params._m25 * params._m26;
    const uint scanTotal = shortList ? d.m_5->_m0[2u * totalTiles + 1u] : totalBlocks;
    const float filterScale = params._m30 == 0u ? 1.0f : 1.0f - params._m31;
    threadgroup float *sums = &storage.overflow.sums[0];

    for (uint chunk = 0; chunk < scanTotal; chunk += 512u) {
        if (tid == 0u) {
            scanCount = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint candidate = chunk + tid;
        if (candidate < scanTotal) {
            const uint block = shortList ? d.m_8->_m0[totalBlocks + candidate] : candidate;
            if (reverse_block_intersects(d, gl_WorkGroupID, block, filterScale)) {
                const uint slot = atomic_fetch_add_explicit((threadgroup atomic_uint *)&scanCount, 1u, memory_order_relaxed);
                storage.overflow.list[slot] = block;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nearbyCount = scanCount;

        for (uint halfPass = 0; halfPass < 2; ++halfPass) {
            for (uint index = tid; index < 4u * 512u; index += 512u) {
                sums[index] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint item = tid / 64u; item < nearbyCount; item += 8u) {
                const uint block = storage.overflow.list[item];
                const uint sx = (block % params._m25) * 8u + (tid & 7u);
                const uint sy = (block / params._m25) * 8u + ((tid >> 3) & 7u);
                if (sx < params._m24 && sy < params._m23) {
                    const uint index = sy * params._m1 + sx;
                    const ReverseSampleValue sample = reverse_sample(d, index, codec);
                    const float2 pos = float2(sx, sy) + sample.motion;
                    reverse_scatter_sample(sums, halfPass, int2(gl_WorkGroupID.xy * 32u),
                                           uint2(params._m24, params._m23), pos, sample);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint rowGroup = tid >> 5;
            const uint threadHalf = rowGroup < 8u ? 0u : 1u;
            if (threadHalf == halfPass) {
                const uint x = tid & 31u;
                #pragma clang loop unroll(full)
                for (uint row = 0; row < 2; ++row) {
                    const uint y = 2u * rowGroup + row - halfPass * 16u;
                    const uint dst = y * 32u + x;
                    accum[row] += float4(sums[dst], sums[dst + 512u], sums[dst + 1024u], sums[dst + 1536u]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void reverse_write_fullres(constant spvDescriptorSetBuffer0 &d,
                                  uint index,
                                  float2 flow,
                                  float weight, float invScale) {
    if (d.m_29->_m12) {
        const uint byteIndex = index * 8u;
        const int2 packedFlow = int2(fast::clamp(round(flow * invScale), float2(-32767.0), float2(32767.0)));
        d.m_11->_m0[byteIndex / 4u] = (uint(packedFlow.x) & 65535u) | (uint(packedFlow.y) << uint(16));
        d.m_11->_m0[(byteIndex + 4u) / 4u] = uint(as_type<ushort>(half(weight)));
    } else {
        const uint byteIndex = index * 12u;
        const uint3 bits = as_type<uint3>(float3(flow, weight));
        d.m_11->_m0[byteIndex / 4u] = bits.x;
        d.m_11->_m0[(byteIndex + 4u) / 4u] = bits.y;
        d.m_11->_m0[(byteIndex + 8u) / 4u] = bits.z;
    }
}

inline void reverse_write_level(constant spvDescriptorSetBuffer0 &d,
                                uint level,
                                uint index,
                                float2 flow,
                                float weight) {
    switch (level) {
        case 1u:
            d.m_12->_m0[index] = flow;
            d.m_13->_m0[index] = weight;
            break;
        case 2u:
            d.m_14->_m0[index] = flow;
            d.m_15->_m0[index] = weight;
            break;
        case 3u:
            d.m_16->_m0[index] = flow;
            d.m_17->_m0[index] = weight;
            break;
        case 4u:
            d.m_18->_m0[index] = flow;
            d.m_19->_m0[index] = weight;
            break;
        default:
            d.m_20->_m0[index] = flow;
            d.m_21->_m0[index] = weight;
            break;
    }
}

inline float3 mip_reduce(float3 a, float3 b, float3 c, float3 d) {
    float2 sum = a.xy * a.z;
    sum += b.xy * b.z;
    sum += c.xy * c.z;
    sum += d.xy * d.z;
    const float weight = ((a.z + b.z) + c.z) + d.z;
    return float3(sum / precise::max(weight, 1e-8f), precise::min(weight, 1.0f));
}

template<uint Level>
inline void mip_store(constant spvDescriptorSetBuffer0 &d, uint2 group, uint2 local, float3 v) {
    const uint scale = 1u << Level;
    const uint2 size = (uint2(d.m_29->_m1, d.m_29->_m0) + scale - 1u) / scale;
    const uint2 pos = group * (32u / scale) + local;
    if (Level <= d.m_29->_m13 && all(pos < size))
        reverse_write_level(d, Level, pos.y * size.x + pos.x, v.xy, v.z);
}

kernel void __ENTRY_NAME__(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]],
                           uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]],
                           uint3 gl_WorkGroupID [[threadgroup_position_in_grid]])
{
    threadgroup GatherTile storage;
    threadgroup uint scanCount;
    const uint tid = gl_LocalInvocationID.x;
    constant auto &params = *spvDescriptorSet0.m_29;
    const uint totalTiles = params._m27 * params._m28;
    const uint tileIndex = totalTiles + gl_WorkGroupID.y * params._m27 + gl_WorkGroupID.x;

    const uint count = spvDescriptorSet0.m_5->_m0[tileIndex];
    const bool shortList = count <= 128u;

    const bool needsScale = params._m12 || (params._m10 && params._m10 != 2u);
    const MotionCodec codec = load_codec(params._m10, needsScale, spvDescriptorSet0.m_10->_m0, spvDescriptorSet0.m_28->_m0);
    const float invScale = params._m12 ? 1.0f / codec.scale : 0.0f;
    float4 accum[2] = {};
    if (shortList) {
        reverse_fast_batch(spvDescriptorSet0, gl_WorkGroupID, tid, tileIndex, count, codec, storage, accum);
    }
    reverse_scan_overflow(spvDescriptorSet0, gl_WorkGroupID, tid, shortList, codec, storage, scanCount, accum);

    float3 base[2];
    const uint x = tid & 31u;
    const uint yTop = tid >> 5;
    #pragma clang loop unroll(full)
    for (uint row = 0; row < 2; ++row) {
        const uint y = 2u * yTop + row;
        const uint2 pixel = gl_WorkGroupID.xy * 32u + uint2(x, y);
        if (any(pixel >= uint2(params._m24, params._m23))) {
            accum[row] = 0.0f;
        }
        float2 flow = 0.0f;
        if (accum[row].z > 0.0f) {
            flow = accum[row].xy / float2(accum[row].z);
        }
        const float weight = precise::min(accum[row].w, 1.0);
        base[row] = all(pixel < uint2(params._m1, params._m0)) ? float3(flow, weight) : float3(0.0f);

        if (pixel.x < params._m1 && pixel.y < params._m0) {
            const uint index = pixel.y * params._m1 + pixel.x;
            reverse_write_fullres(spvDescriptorSet0, index, flow, weight, invScale);
        }
    }

    float3 top = base[0];
    float3 bottom = base[1];
    float3 first = mip_reduce(top, simd_shuffle_xor(top, 1u), bottom, simd_shuffle_xor(bottom, 1u));
    if ((x & 1u) == 0u) {
        storage.mip.first[yTop * 16u + x / 2u] = packed_float3(first);
        mip_store<1>(spvDescriptorSet0, gl_WorkGroupID.xy, uint2(x / 2u, yTop), first);
    }
    if (params._m13 <= 1u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint2 local(tid & 7u, tid >> 3u);
        const uint i = local.y * 32u + local.x * 2u;
        float3 v = mip_reduce(storage.mip.first[i], storage.mip.first[i+1],
                              storage.mip.first[i+16], storage.mip.first[i+17]);
        mip_store<2>(spvDescriptorSet0, gl_WorkGroupID.xy, local, v);
        if (params._m13 >= 3u) {
            v = mip_reduce(v, simd_shuffle_xor(v, 1u), simd_shuffle_xor(v, 8u), simd_shuffle_xor(v, 9u));
            if (!(tid & 9u)) mip_store<3>(spvDescriptorSet0, gl_WorkGroupID.xy, local / 2u, v);
        }
        if (params._m13 >= 4u) {
            v = mip_reduce(v, simd_shuffle_xor(v, 2u), simd_shuffle_xor(v, 16u), simd_shuffle_xor(v, 18u));
            if (!(tid & 27u)) {
                storage.mip.fourth[(local.y / 4u) * 2u + local.x / 4u] = packed_float3(v);
                mip_store<4>(spvDescriptorSet0, gl_WorkGroupID.xy, local / 4u, v);
            }
        }
    }
    if (params._m13 < 5u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        threadgroup const packed_float3 *last = storage.mip.fourth;
        mip_store<5>(spvDescriptorSet0, gl_WorkGroupID.xy, uint2(0u), mip_reduce(last[0], last[1], last[2], last[3]));
    }
}
"""


def optimize_gather_msl(kernel_key, msl_code):
    if kernel_key not in _SOURCE_HASH:
        return msl_code
    canonical = re.sub(r"kernel void \w+\(", "kernel void ENTRY(", msl_code)
    if hashlib.sha256(canonical.encode()).hexdigest() != _SOURCE_HASH[kernel_key]:
        print(f"ANR: using generic translation for unrecognized {kernel_key} MSL", file=sys.stderr)
        return msl_code
    header, body = msl_code.split("kernel void ", 1)
    entry_name = body.split("(", 1)[0]
    if kernel_key == _LANDING_KEY:
        header = _readonly(header, (4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17))
        return header + _LANDING.replace("ENTRY", entry_name)
    if kernel_key == _PHASE_KEY:
        header = _readonly(header, (*range(3, 13), 15, 17, 18, 19, 21, 22))
        return header + _PHASE.replace("__ENTRY_NAME__", entry_name)
    header = _readonly(header, (5, 7, 27, 28, 10, 26, 24, 25, 8, 9))
    return header + _CODEC + _BIN_WALK + _REVERSE.replace("__ENTRY_NAME__", entry_name)

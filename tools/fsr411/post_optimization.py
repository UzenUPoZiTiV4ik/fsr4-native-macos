#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cache POST's float32 input transform and filter one output pixel per lane.

Apply after external_post_cnb / apply_lossy_post and before the portability
conversion. The native CNB cache is required. The imported model sources stay
unchanged. CT2D uses exact float32 integer products and sums; their absolute
partial-sum bound is below 2^24 for every pinned normal/UP table. The original
filter arithmetic and tap order stay intact.

Host dispatch is ceil(outputWidth / 16), ceil(outputHeight / 16), 1 with the
same 256x1x1 threadgroup. Record post_pixels_per_group=16 in variant metadata
and include this module in the build cache identity when enabling it.
"""

import re

POST_PIXELS_PER_GROUP = 16
POST_CACHE_SIDE = 20
MARKER = ("// fsr411-generated-post-color-cache: output-tile=16 cache-side=20 active-load=1 exact-float-ct2d=1"
          " shared-ct2d=half\n")
# Lanes 160..191 copy the 32 (phase, channel) CT2D rows into threadgroup
# memory before the existing barrier. They load one colour-cache entry at
# most; lanes 192..255 classify lossy cells. Row r = phase * 8 + channel
# starts at element (phase * 9 + channel) * 4: the pad row moves the four
# phases a simdgroup reads at once into different banks.
CT2D_COPY_FIRST_LANE = 160
CT2D_PHASE_ROWS = 9


def _replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError("POST color-cache transform expected one expression: " + before[:120])
    return source.replace(before, after)


CT2D_HELPER = r"""
// Each signed INT8 product is an exact float32 integer. For every channel
// in the pinned normal/UP tables, abs(bias) + 128 * sum(abs(weights)) is at
// most 110151/87727. This bounds every partial sum, including any dot-product
// reduction order, below 2^24; the original int32 result is preserved exactly.
// Keep float32 here: half products/accumulation do not have this property.
float Fsr411PostDot4Exact(uint a, uint b, float acc)
{
    return dot(float4(unpack_s8s32(a)), float4(unpack_s8s32(b))) + acc;
}

// The same float32 dot product with the weight bytes already widened. A
// signed INT8 value is an exact half, and widening half to float is exact, so
// every operand, product and sum equals Fsr411PostDot4Exact's.
float Fsr411PostDot4Shared(half4 a, uint b, float acc)
{
    return dot(float4(a), float4(unpack_s8s32(b))) + acc;
}
"""


def _float32_ct2d(source):
    # Accept only the two pinned forms: exact uses its own phase and packed
    # CNB; lossy may reproject the CNB and select another CT2D phase. Retain
    # all indexing and the four dot products in their original order.
    phase, values = ("cnbPixel", "pixelCnb") if "ct[ch] = CT2D_S[cnbPixel * 8 + ch];" in source else ("pk", "packedVss")
    block = """        int ct[8];
        [unroll] for (uint ch = 0; ch < 8; ch++) ct[ch] = CT2D_S[PHASE * 8 + ch];
        [unroll] for (uint ch2 = 0; ch2 < 8; ch2++)
        {
            int b = (PHASE * 32 + ch2 * 4);
            ct[ch2] = dot4add_i8packed(CT2D_W[b], VALUES[0], ct[ch2]);
            ct[ch2] = dot4add_i8packed(CT2D_W[b + 1], VALUES[1], ct[ch2]);
            ct[ch2] = dot4add_i8packed(CT2D_W[b + 2], VALUES[2], ct[ch2]);
            ct[ch2] = dot4add_i8packed(CT2D_W[b + 3], VALUES[3], ct[ch2]);
        }""".replace("PHASE", phase).replace("VALUES", values)
    # Read the same table values from threadgroup memory. The phase differs
    # between neighbouring lanes: per-lane constant-buffer indexing and the
    # per-lane INT8 unpack of all 128 weight words cost about 0.15 ms per
    # 1712x1112 POST on M5. Operands and their order stay intact.
    replacement = """        float ct[8];
        [unroll] for (uint ch = 0; ch < 8; ch++) ct[ch] = Fsr411PostCt2dS[PHASE * 8 + ch];
        [unroll] for (uint ch2 = 0; ch2 < 8; ch2++)
        {
            uint w = (PHASE * ROWSu + ch2) * 4u;
            ct[ch2] = Fsr411PostDot4Shared(Fsr411PostCt2dW[w], VALUES[0], ct[ch2]);
            ct[ch2] = Fsr411PostDot4Shared(Fsr411PostCt2dW[w + 1u], VALUES[1], ct[ch2]);
            ct[ch2] = Fsr411PostDot4Shared(Fsr411PostCt2dW[w + 2u], VALUES[2], ct[ch2]);
            ct[ch2] = Fsr411PostDot4Shared(Fsr411PostCt2dW[w + 3u], VALUES[3], ct[ch2]);
        }""".replace("PHASE", phase).replace("VALUES", values).replace("ROWS", str(CT2D_PHASE_ROWS))
    return _replace(source, block, replacement)


COLOR_FILL_STRIDED = """        [loop] for (uint index = lane; index < FSR411_POST_CACHE_SIDE * FSR411_POST_CACHE_SIDE; index += 256u)
        {
            int2 p = origin + int2(index % FSR411_POST_CACHE_SIDE, index / FSR411_POST_CACHE_SIDE);
            int2 pc = clamp(p, int2(0, 0), int2((int)width_lr - 1, (int)height_lr - 1));
            // The allocation keeps the native-scale footprint, but upscaling
            // uses a smaller rectangle: e.g. 13x13 instead of 20x20 near 2x.
            // The four-texel margin covers rounding and jitter at tile edges.
            if (all(uint2(index % FSR411_POST_CACHE_SIDE, index / FSR411_POST_CACHE_SIDE) <
                        uint2(ceil(inv_scale * 16.0f)) + 4u))
                Fsr411PostColor[index] = ApplyMuLaw411(r_input_color[pc], exposure);
        }"""

COLOR_FILL_DENSE = """        const uint2 activeExtent = uint2(ceil(inv_scale * 16.0f)) + 4u;
        const uint2 offset = uint2(lane & 15u, lane >> 4u);
        if (all(offset < activeExtent))
        {
            const int2 p = origin + int2(offset);
            const int2 pc = clamp(p, int2(0, 0), int2((int)width_lr - 1, (int)height_lr - 1));
            Fsr411PostColor[offset.y * FSR411_POST_CACHE_SIDE + offset.x] =
                ApplyMuLaw411(r_input_color[pc], exposure);
        }"""


CACHE_HELPERS = r"""
// A 16x16 output tile shares overlapping 3x3 input footprints. Store the
// original transform in float32; introducing half here changes the model.
#define FSR411_POST_CACHE_SIDE 20
groupshared float3 Fsr411PostColor[FSR411_POST_CACHE_SIDE * FSR411_POST_CACHE_SIDE];
groupshared int2 Fsr411PostColorOrigin;
// CT2D_W row r = phase * 8 + channel: CT2D_W[r * 4 + word] widened to half4.
groupshared half4 Fsr411PostCt2dW[4 * CT2D_ROWS * 4];
groupshared int Fsr411PostCt2dS[32];

void Fsr411CachePostColor(uint lane, uint2 outputOrigin, float exposure)
{
    // Keep this conservative origin separate from lr_f's half-pixel
    // expression: sharing that expression can change FMA contraction.
    const int2 origin = int2(floor(float2(outputOrigin) * inv_scale + jitter)) - 2;
    if (lane == 0u)
        Fsr411PostColorOrigin = origin;
    if (all(inv_scale <= 1.0f))
    {
""" + COLOR_FILL_STRIDED + """
    }
    if (lane - CT2D_FIRSTu < 32u)
    {
        uint row = lane - CT2D_FIRSTu;
        uint first = ((row >> 3u) * CT2D_ROWSu + (row & 7u)) * 4u;
        [unroll] for (uint word = 0u; word < 4u; ++word)
            Fsr411PostCt2dW[first + word] = half4(unpack_s8s32(uint(CT2D_W[row * 4u + word])));
        Fsr411PostCt2dS[row] = CT2D_S[row];
    }
    // All lanes, including those outside a partial output tile, reach this.
    GroupMemoryBarrierWithGroupSync();
}
"""


def apply_post_dense_color_fill(source):
    """Specialize optimized POST for color footprints no larger than 16x16."""
    return _replace(source, COLOR_FILL_STRIDED, COLOR_FILL_DENSE)

def apply_post_adaptive_color_fill(source):
    """Use the dense fill on eligible tiles while preserving the general path."""
    dense = "\n".join("    " + line for line in COLOR_FILL_DENSE.splitlines())
    strided = "\n".join("    " + line for line in COLOR_FILL_STRIDED.splitlines())
    return _replace(source, COLOR_FILL_STRIDED,
                    "        if (all(uint2(ceil(inv_scale * 16.0f)) + 4u <= 16u))\n"
                    "        {\n" + dense + "\n        }\n        else\n        {\n" +
                    strided + "\n        }")



EXPOSURE = """#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    float exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#else
    float exposure = 1.0f;
#endif
"""


COORDINATES = """    uint gx = GID.x, gy = GID.y;
    uint lane = GTID.x;
    uint x = (gx << 4) | (lane & 1u) | (((lane >> 1) & 14u));
    uint y = (gy << 4) + ((((lane >> 5) << 1) | ((lane >> 1) & 1u)));
    int ix = (int)x, iy = (int)y;
    int w2 = (int)width / 2, h2 = (int)height / 2;
    if (ix >= w2 || iy >= h2)
        return;
"""


def apply_post_direct_output(source: str) -> str:
    """Offset only the destination write. History and filters stay on the upscaler grid."""
    constants = "    float pad;\n};"
    store = "        rw_mlsr_output_color[tid] = final_color;"
    if source.count(constants) != 1 or source.count(store) != 1:
        raise ValueError("unexpected Full POST rectangle shader layout")
    return source.replace(constants, "    float pad;\n    uint2 output_origin;\n    uint2 output_extent;\n};").replace(
        store,
        "        if (all(uint2(tid) < output_extent))\n"
        "            rw_mlsr_output_color[uint2(tid) + output_origin] = final_color;",
    )



def apply_rcas_history_post(source: str) -> str:
    """Emit a POST variant that stores temporal state for a separate RCAS dispatch."""
    result, count = re.subn(
        r"        float3 final_color = res;\n"
        r"(?:        // [^\n]*\n)*"
        r"        if \(convert\)\n"
        r"            final_color = RemoveMuLaw411\(final_color\) / exposure;\n"
        r"        final_color = clamp\(final_color, 0\.0f, 64000\.0f\);\n"
        r"        rw_mlsr_output_color\[tid\] = final_color;\n",
        "", source,
    )
    if count != 1:
        raise ValueError("unexpected Full POST output store for RCAS history")
    return result


def apply_rcas_history_load(source: str) -> str:
    """Preserve the old POST output clamp on each RCAS input tap."""
    load = "    return float4(r_rcas_input[p], 0.f);"
    if source.count(load) != 1:
        raise ValueError("unexpected RCAS input load")
    # Both clamp endpoints are exactly representable in binary16. Moving the
    # clamp after the FP16 store gives the same clamped value for finite RGB.
    return source.replace(load, "    return float4(clamp(r_rcas_input[p], 0.0f, 64000.0f), 0.f);")



def apply_post_optimization(source):
    """Return generated exact/lossy POST with 16x16 output dispatch geometry.

    Source shapes must match the pinned common or Ultra Performance import.
    The original three taps per axis, MuLaw expression, CT2D phase selection,
    float32 normalization, blend, recurrence and output conversion remain.
    """
    if source.startswith(MARKER):
        return source
    if "fsr411-generated-post-color-cache:" in source:
        raise ValueError("POST was already transformed with another cache policy")
    if "    uint4 externalCnb = ScratchBuffer.Load4(" not in source or "    int acc[16];" in source:
        raise ValueError("POST color caching requires the native external CNB cache")
    source = _float32_ct2d(source)

    # Move the unchanged exposure load above the first possible return so
    # every lane participates in loading and synchronizing the shared tile.
    source = _replace(source, EXPOSURE, "")
    coordinates = (
        EXPOSURE +
        "    uint2 outputPixel = GID.xy * 16u + uint2(GTID.x & 15u, GTID.x >> 4u);\n"
        "    Fsr411CachePostColor(GTID.x, GID.xy * 16u, exposure);\n"
        "    if (outputPixel.x >= width || outputPixel.y >= height)\n"
        "        return;\n"
        "    int ix = int(outputPixel.x >> 1u), iy = int(outputPixel.y >> 1u);\n"
        "    int w2 = (int)width / 2, h2 = (int)height / 2;\n"
        "    uint pk = (outputPixel.x & 1u) | ((outputPixel.y & 1u) << 1u);\n"
    )
    source = _replace(source, COORDINATES, coordinates)
    helpers = (CACHE_HELPERS.replace("CT2D_ROWS", str(CT2D_PHASE_ROWS))
               .replace("CT2D_FIRST", str(CT2D_COPY_FIRST_LANE)))
    source = _replace(source, "[numthreads(256, 1, 1)]", CT2D_HELPER + helpers + "\n[numthreads(256, 1, 1)]")
    source = source.replace("    // ---- CT2D 2x2 + epilogue per output px ----\n", "")
    source = _replace(source, "    [unroll] for (uint pk = 0; pk < 4; pk++)\n",
                      "    // ---- CT2D for this output pixel's phase + original epilogue ----\n")

    # Cache coordinates use the original unclamped footprint. Only loading
    # the shared value clamps to the actual render viewport, exactly as each
    # direct tap did. The Gaussian still uses its original unclamped p.
    source = _replace(source, "        int2 lr_i = (int2)round(lr_f);",
                      "        int2 lr_i = (int2)round(lr_f);\n"
                      "        const int2 cachedOrigin = lr_i - 1 - Fsr411PostColorOrigin;\n"
                      "        const bool cachedFilter = all(inv_scale <= 1.0f) && all(cachedOrigin >= 0)\n"
                      "            && all(cachedOrigin < min(int2(ceil(inv_scale * 16.0f)) + 4, int2(20,20)) - 2);\n")
    cache_sample = """                float3 currentSample;
                if (cachedFilter)
                    currentSample = Fsr411PostColor[(cachedOrigin.y + dy) * FSR411_POST_CACHE_SIDE + cachedOrigin.x + dx];
                else
                    currentSample = ApplyMuLaw411(r_input_color[pc], exposure);"""
    direct = "                up += ApplyMuLaw411(r_input_color[pc], exposure) * g;"
    lossy = "                float3 currentSample = ApplyMuLaw411(r_input_color[pc], exposure);"
    if direct in source:
        source = _replace(source, direct, cache_sample + "\n                up += currentSample * g;")
    else:
        source = _replace(source, lossy, cache_sample)
    return MARKER + source

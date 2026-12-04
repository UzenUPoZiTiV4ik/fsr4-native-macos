#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate Metal-portable PRE/POST with selected upstream temporal repairs.

Fresh HLSL helpers operate on the MIT import. No GPL shader rewriter is
included or executed. These transformations require the native POST-CNB
cache; they preserve the exact imported files and a separate exact profile.
The network's October 7 folding/rounding policy stays in lossy.py. The
history rules below incorporate motion-boundary clamping and at-rest content
tests documented through dll-2026-10-14. The lossy2 path also adapts the
dll-2026-11-22 spark and depth-edge rules; this is not whole-release parity.

Host contract: b2 is four uints (skip, block width, block height, reserved).
u12 is a dense uint4 per 4x4 output block (signed motion x/y, signed-depth
bits, depth-valid flag). u13 is one uint per block and must be cleared before
every skipped PRE, with a buffer memory barrier between PRE and POST.
The extents use the aligned output viewport. No scratch aliasing is used for
motion or the ownership plane. The existing appended POST-CNB cache survives
skipped frames; the host must force a full frame until that cache is valid.
"""

SCRATCH_BYTES = {1080: 20880256, 2160: 83232256, 4320: 332352256}
CONSTANT_BYTES = 16


def _tier(tier):
    if tier not in SCRATCH_BYTES:
        raise ValueError("unknown FSR 4.1.1 tensor tier")
    return (1080, 2160, 4320).index(tier)


def _replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError("lossy shader transform expected one expression: " + before[:100])
    return source.replace(before, after)


def _declarations(tier):
    index = _tier(tier)
    # The original release quantizes nearness according to the maximum size
    # class, even if a frame occupies a smaller viewport. Keep its precision
    # and tie ordering while using independent dense buffers on Metal.
    xbits = 9 + index
    idbits = 18 + 2 * index
    mantissa = 9 - 2 * index
    return """
// Independent Metal storage; the original October 7 buffer ABI is retained.
cbuffer Fsr411LossyConstants : register(b2)
{
    uint lossySkip;
    uint lossyBlockWidth;
    uint lossyBlockHeight;
    uint lossyReserved;
};
RWStructuredBuffer<uint4> Fsr411LossyMotion : register(u12);
RWByteAddressBuffer Fsr411LossyPlane : register(u13);
static const uint FSR411_LOSSY_X_BITS = %du;
static const uint FSR411_LOSSY_ID_BITS = %du;
static const uint FSR411_LOSSY_DEPTH_SHIFT = %du;
static const uint FSR411_LOSSY_DEPTH_BIAS = %du;
static const uint FSR411_LOSSY_DEPTH_MAX = %du;
""" % (xbits, idbits, 23 - mantissa, (127 - 31) << mantissa, (1 << (32 - idbits)) - 1)


PRE_HELPERS = r"""
void Fsr411LossyRecord(uint2 pixel, float2 velocity, int2 selectedDepth, bool invalidMotion)
{
    if (lossySkip == 0u || ((pixel.x | pixel.y) & 3u) != 0u)
        return;
    uint2 block = pixel >> 2u;
    if (block.x >= lossyBlockWidth || block.y >= lossyBlockHeight)
        return;
    int2 displacement = invalidMotion ? int2(0, 0) :
        int2(clamp(round(velocity * float2(width, height)), -254.0f, 254.0f));
    float rawDepth = 0.0f;
    float signedDepth = 0.0f;
    uint validDepth = 0u;
#if FFX_MLSR_LOW_RES_MV
    int2 safeDepth = clamp(selectedDepth, int2(0, 0), int2(width_lr, height_lr) - 1);
    rawDepth = InValidRegion(selectedDepth) ? r_depth[safeDepth] : 0.0f;
#if FFX_MLSR_DEPTH_INVERTED
    signedDepth = -rawDepth;
#else
    signedDepth = rawDepth;
#endif
    validDepth = (!invalidMotion && isfinite(rawDepth) && asuint(signedDepth) != 0u) ? 1u : 0u;
#endif
    Fsr411LossyMotion[block.y * lossyBlockWidth + block.x] =
        uint4(asuint(displacement), asuint(signedDepth), validDepth);
    // The published policy still scatters normal depth zero. Its winner
    // masks farther owners, then POST rejects its zero depth bits. Keep
    // that behavior at sky/geometry boundaries; -0 for inverted depth is
    // a present depth because the upstream sentinel test uses raw bits.
#if FFX_MLSR_LOW_RES_MV
    if (invalidMotion || !isfinite(rawDepth))
        return;
#else
    return;
#endif

#if FFX_MLSR_DEPTH_INVERTED
    float nearness = rawDepth;
#else
    float nearness = 1.0f - rawDepth;
#endif
    int compressed = int(asuint(nearness) >> FSR411_LOSSY_DEPTH_SHIFT) - int(FSR411_LOSSY_DEPTH_BIAS);
    uint depthKey = uint(clamp(compressed, 1, int(FSR411_LOSSY_DEPTH_MAX)));
    uint owner = (block.y << FSR411_LOSSY_X_BITS) | block.x;
    uint candidate = (depthKey << FSR411_LOSSY_ID_BITS) | owner;
    int2 previousOrigin = int2(pixel) + displacement;
    int2 first = previousOrigin >> 2;
    int2 last = (previousOrigin + 3) >> 2;
    // A translated 4x4 footprint intersects at most four 4x4 blocks.
    [loop] for (int row = first.y; row <= last.y; ++row)
        [loop] for (int column = first.x; column <= last.x; ++column)
            if (column >= 0 && row >= 0 && column < int(lossyBlockWidth) && row < int(lossyBlockHeight))
            {
                uint ignored;
                Fsr411LossyPlane.InterlockedMax((uint(row) * lossyBlockWidth + uint(column)) * 4u,
                                                candidate, ignored);
            }
}
"""


POST_COMMON = r"""
uint4 Fsr411LossyReadMotion(int2 cell)
{
    int2 clampedCell = clamp(cell, int2(0, 0), int2(width / 2u, height / 2u) - 1);
    uint2 block = uint2(clampedCell) >> 1u;
    return Fsr411LossyMotion[block.y * lossyBlockWidth + block.x];
}

bool Fsr411LossyDifferentMotion(int2 a, int2 b)
{
    int2 difference = abs(a - b);
    return max(difference.x, difference.y) > 1;
}

void Fsr411LossyClassify(int2 cell, uint4 own, out bool atRest, out bool uncovered,
                       out bool otherMotion)
{
    int2 displacement = asint(own.xy);
    // The release probes in units of 2x2 output-pixel cells, not blocks.
    static const int2 offsets[8] = {
        int2(3, 0), int2(-3, 0), int2(0, 3), int2(0, -3),
        int2(8, 0), int2(-8, 0), int2(0, 8), int2(0, -8)
    };
    // Every probe is a clamped, side-effect-free read. Evaluate all nine and
    // OR the results without short-circuiting, so their loads issue together
    // instead of one after another; the boolean result is the same.
    uint differs = Fsr411LossyDifferentMotion(displacement,
        asint(Fsr411LossyReadMotion(cell + (displacement >> 1)).xy)) ? 1u : 0u;
    [unroll] for (uint probe = 0u; probe < 8u; ++probe)
        differs |= Fsr411LossyDifferentMotion(displacement,
            asint(Fsr411LossyReadMotion(cell + offsets[probe]).xy)) ? 1u : 0u;
    otherMotion = differs != 0u;
    atRest = all(displacement == int2(0, 0)) && !otherMotion;
    uncovered = false;

    int2 previousBlock = ((cell * 2) + displacement) >> 2;
    if (own.w != 0u && all(previousBlock >= int2(0, 0)) &&
        previousBlock.x < int(lossyBlockWidth) && previousBlock.y < int(lossyBlockHeight))
    {
        uint key = Fsr411LossyPlane.Load((uint(previousBlock.y) * lossyBlockWidth + uint(previousBlock.x)) * 4u);
        uint idMask = (1u << FSR411_LOSSY_ID_BITS) - 1u;
        uint owner = key & idMask;
        uint2 previousOwner = uint2(owner & ((1u << FSR411_LOSSY_X_BITS) - 1u),
                                    owner >> FSR411_LOSSY_X_BITS);
        if (key != 0u && previousOwner.x < lossyBlockWidth && previousOwner.y < lossyBlockHeight)
        {
            uint4 surface = Fsr411LossyMotion[previousOwner.y * lossyBlockWidth + previousOwner.x];
            uncovered = surface.w != 0u && asfloat(surface.z) < asfloat(own.z) &&
                Fsr411LossyDifferentMotion(asint(surface.xy), displacement);
        }
    }
}

float3 Fsr411LossyResolve(float3 current, float3 history, float3 minimum, float3 maximum,
                         float networkWeight, bool atRest, bool otherMotion, bool uncovered)
{
    float currentWeight = networkWeight * networkWeight;
    if (atRest)
    {
        float3 span = maximum - minimum;
        float3 difference = abs(current - history);
        // A zero motion vector does not imply unchanged colour: particles
        // and translucent effects often have no vectors of their own.
        bool changed = any(history < minimum) || any(history > maximum) ||
                       any(difference > span * 0.25f + 0.05f);
        [unroll] for (uint channel = 0u; channel < 3u; ++channel)
        {
            bool oneSided = abs(minimum[channel] + maximum[channel] - 2.0f * history[channel]) >
                            span[channel] * 0.85f;
            changed = changed || (oneSided && difference[channel] > span[channel] * 0.05f + 0.01f);
        }
        // Keep the original rest suppression on stable detail. A very high
        // network weight is independent evidence that the history is stale.
        float response = changed ? 1.0f : saturate((networkWeight - 0.95f) / 0.045f);
        currentWeight *= response;
    }
    currentWeight = min(currentWeight, 1.0f);
    float historyWeight = 1.0f - currentWeight;
    float3 result = current * currentWeight + history * historyWeight;
    // Uniform motion and rest must retain subpixel detail absent from the
    // current samples. Only a motion boundary needs the tight history limit.
    if (otherMotion)
        result += (clamp(history, minimum, maximum) - history) * historyWeight;
    // Nothing scrolls in where the picture does not move, so the dark-band
    // guard only applies beside motion (dll-2026-10-15 change 2).
    bool darkEdge = !atRest && all(history <= max(current * 0.1f, 0.0f));
    return (darkEdge || uncovered) ? current : result;
}

// FSR 4.1.2 Lossy (dll-2026-10-29): a block whose depth differs by more than
// 2% from a cell 1..3 cells away along x or y, or whose own depth is absent
// (full-resolution motion vectors record none), counts as a depth edge.
bool Fsr411LossyDepthEdge(int2 cell, uint4 own)
{
    if (own.z == 0u)
        return true;
    float depth = abs(asfloat(own.z));
    static const int2 offsets[12] = {
        int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
        int2(2, 0), int2(-2, 0), int2(0, 2), int2(0, -2),
        int2(3, 0), int2(-3, 0), int2(0, 3), int2(0, -3)
    };
    // Non-short-circuit OR of side-effect-free probes, as in Classify.
    uint edge = 0u;
    [unroll] for (uint probe = 0u; probe < 12u; ++probe)
    {
        uint neighbour = Fsr411LossyReadMotion(cell + offsets[probe]).z;
        float other = asfloat(neighbour);
        edge |= (neighbour != 0u && abs(other - asfloat(own.z)) > max(abs(other), depth) * 0.02f) ? 1u : 0u;
    }
    return edge != 0u;
}

"""

# Preserve the legacy lossy POST source, including its inactive speck helper.
POST_HELPERS = POST_COMMON + r"""// At a depth edge in motion, keep a skipped frame's result within 0.9x..1.5x
// of the history unless the nine current samples moved that far themselves.
// This removes dark and bright specks that the reused weights leave in
// foliage against a distant background.
float3 Fsr411LossySpeck(float3 result, float3 current, float3 history, float3 mean,
                        bool atRest, bool uncovered, bool depthEdge)
{
    bool darkEdge = !atRest && all(history <= max(current * 0.1f, 0.0f));
    if (atRest || uncovered || darkEdge || !depthEdge)
        return result;
    [unroll] for (uint channel = 0u; channel < 3u; ++channel)
    {
        if (mean[channel] >= history[channel] * 0.7f)
            result[channel] = max(result[channel], history[channel] * 0.9f);
        if (mean[channel] <= history[channel] * 1.7f)
            result[channel] = min(result[channel], history[channel] * 1.5f);
    }
    return result;
}
"""


NOV22_SPECK = r"""// Full POST has one reprojected color, not Lite's history neighborhood.
// Use the current footprint's span as a conservative contrast threshold.
float3 Fsr411LossySpeck(float3 result, float3 current, float3 history, float3 mean,
                        float3 samples[9], float3 span, bool atRest, bool otherMotion,
                        bool uncovered, bool depthEdge)
{
    bool darkEdge = !atRest && all(history <= max(current * 0.1f, 0.0f));
    if (uncovered || darkEdge)
        return current;

    // Require support on both axes: a wire or isolated glint is not a blob.
    float3 blob = min(samples[4], min(max(samples[3], samples[5]), max(samples[1], samples[7])));
    // Full's linear-input mu-law is 0.1174 * ln(1 + 150 * exposedColor).
    // A 0.08 difference is almost a doubling in its bright log range.
    float3 spark = saturate((max(blob - history, history - samples[4]) - (2.0f * span + 0.08f)) / (span + 0.08f));
    float sparkShare = max(spark.x, max(spark.y, spark.z));
    result = lerp(result, current, sparkShare);
    if (atRest || !depthEdge)
        return result;

    float3 lower = 0.9f * history;
    float3 upper = 1.5f * history;
    bool3 applyFloor = mean >= 0.7f * history;
    bool3 applyCeiling = mean <= 1.7f * history;
    if (otherMotion)
    {
        // A newly revealed surface is not a speck: clamp only an isolated
        // center whose eight neighbors all support the history bound.
        float3 neighborMin = samples[0];
        float3 neighborMax = samples[0];
        [unroll] for (uint i = 1u; i < 9u; ++i)
        {
            if (i == 4u) continue;
            neighborMin = min(neighborMin, samples[i]);
            neighborMax = max(neighborMax, samples[i]);
        }
        [unroll] for (uint c = 0u; c < 3u; ++c)
        {
            applyFloor[c] = applyFloor[c] && samples[4][c] < lower[c] && neighborMin[c] >= lower[c];
            applyCeiling[c] = applyCeiling[c] && samples[4][c] > upper[c] && neighborMax[c] <= upper[c];
        }
    }
    [unroll] for (uint channel = 0u; channel < 3u; ++channel)
    {
        if (applyFloor[channel]) result[channel] = max(result[channel], lower[channel]);
        if (applyCeiling[channel]) result[channel] = min(result[channel], upper[channel]);
    }
    return result;
}
"""


def apply_lossy_pre(source, tier):
    """Call after optional quad routing and before portability conversion."""
    _tier(tier)
    marker = "// fsr411-generated-lossy-pre: tier=%d\n" % tier
    if source.startswith(marker):
        return source
    if "fsr411-generated-lossy-pre:" in source:
        raise ValueError("PRE already transformed for a different tier")
    source = _replace(source, "[numthreads(GROUP_SIZE_*GROUP_SIZE_, 1, 1)]",
                      _declarations(tier) + PRE_HELPERS + "\n[numthreads(GROUP_SIZE_*GROUP_SIZE_, 1, 1)]")
    deadzone = "    velocity.y = abs(velocity.y) <= inv_size.y * 0.03125f ? 0.0f : velocity.y;"
    source = _replace(source, deadzone, deadzone +
                      "\n    Fsr411LossyRecord(dtid, velocity, mv_dialated_pos, disocclusion);")
    history_store = "    rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);"
    source = _replace(source, history_store, history_store + "\n\n"
                      "    // The cached POST-CNB owns skipped frames; leave every neural tensor intact.\n"
                      "    if (lossySkip != 0u) return;")
    return marker + source


def reuse_only_pre(source):
    """Specialize the skipped PRE so its unused neural inputs disappear.

    This is a separate pipeline, selected by the host's existing cache-valid
    decision. Preserve the constant-buffer layout and every history/motion
    expression; DXC removes the unreachable network input and recurrent read.
    """
    marker = "// fsr411-generated-reuse-only-pre\n"
    if source.startswith(marker):
        return source
    if "fsr411-generated-lossy-pre:" not in source:
        raise ValueError("reuse-only PRE requires the lossy PRE transform")
    source = _replace(source, "    uint lossySkip;", "    uint lossyUnused;")
    declaration = "RWStructuredBuffer<uint4> Fsr411LossyMotion : register(u12);"
    source = _replace(source, declaration, "static const uint lossySkip = 1u;\n" + declaration)
    return marker + source


def apply_lossy_post(source, tier, speck=False):
    """Consume original or externally split POST; read its native CNB cache.

    Per destination pixel p, select CNB cell floor((p + D) / 2) and the CT2D
    coefficients for parity(p + D). Clamping applies to the cell, preserving
    parity for odd motion at the viewport edge as in the reference policy.
    speck adds the Nov 22 spark and depth-edge rules (lossy2 profile).
    """
    _tier(tier)
    marker = "// fsr411-generated-lossy-post: tier=%d speck=%d\n" % (tier, int(speck))
    if source.startswith(marker):
        return source
    if "fsr411-generated-lossy-post:" in source:
        raise ValueError("POST already transformed for a different tier")
    if "    int acc[16];" in source:
        start = source.index("    int acc[16];")
    elif "    uint4 externalCnb = ScratchBuffer.Load4(" in source:
        start = source.index("    uint4 externalCnb = ScratchBuffer.Load4(")
    else:
        raise ValueError("POST is missing its original or external CNB body")
    end = source.index("#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR", start)
    offset = (SCRATCH_BYTES[tier] + 255) & ~255
    stride = tier * 8 // 9 * 16
    initial = """    // Native CNB computes this on a full frame; skipped frames preserve it.
    uint4 externalCnb = ScratchBuffer.Load4(%du + uint(iy) * %du + uint(ix) * 16u);
    uint packedVss[4] = {externalCnb.x, externalCnb.y, externalCnb.z, externalCnb.w};
    uint4 lossyOwn = uint4(0u, 0u, 0u, 0u);
    bool lossyAtRest = false, lossyUncovered = false, lossyOtherMotion = false, lossyDepthEdge = false;
    if (lossySkip != 0u)
    {
        lossyOwn = Fsr411LossyReadMotion(int2(ix, iy));
        Fsr411LossyClassify(int2(ix, iy), lossyOwn, lossyAtRest, lossyUncovered, lossyOtherMotion);
        if (FSR411_LOSSY_SPECK)
            lossyDepthEdge = Fsr411LossyDepthEdge(int2(ix, iy), lossyOwn);
    }

""" % (offset, stride)
    source = source[:start] + initial + source[end:]
    source = _replace(source, "[numthreads(256, 1, 1)]",
                      _declarations(tier) + "static const bool FSR411_LOSSY_SPECK = %s;\n" % ("true" if speck else "false")
                      + (POST_COMMON + NOV22_SPECK if speck else POST_HELPERS) + "\n[numthreads(256, 1, 1)]")
    coords = "        uint2 tid = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);"
    displaced = """
        uint4 pixelCnb = uint4(packedVss[0], packedVss[1], packedVss[2], packedVss[3]);
        uint cnbPixel = pk;
        if (lossySkip != 0u)
        {
            int2 sourcePixel = int2(tid) + asint(lossyOwn.xy);
            int2 sourceCell = clamp(sourcePixel >> 1, int2(0, 0), int2(w2, h2) - 1);
            pixelCnb = ScratchBuffer.Load4(%du + uint(sourceCell.y) * %du + uint(sourceCell.x) * 16u);
            cnbPixel = (asuint(sourcePixel.x) & 1u) | ((asuint(sourcePixel.y) & 1u) << 1u);
        }
""" % (offset, stride)
    source = _replace(source, coords, coords + "\n" + displaced)
    source = _replace(source, "ct[ch] = CT2D_S[pk * 8 + ch];", "ct[ch] = CT2D_S[cnbPixel * 8 + ch];")
    source = _replace(source, "int b = (pk * 32 + ch2 * 4);", "int b = (cnbPixel * 32 + ch2 * 4);")
    for word in range(4):
        old = "packedVss[%d], ct[ch2]);" % word
        source = _replace(source, old, "pixelCnb[%d], ct[ch2]);" % word)
    sample_array = "\n        float3 lossySamples[9];" if speck else ""
    capture = "\n                    lossySamples[dy * 3u + dx] = currentSample;" if speck else ""
    source = _replace(source, "        float3 up = 0.0f;", "        float3 up = 0.0f;\n"
                      "        float3 lossyMinimum = 3.402823466e+38f, lossyMaximum = -3.402823466e+38f, lossySum = 0.0f;" + sample_array)
    source = _replace(source, "                up += ApplyMuLaw411(r_input_color[pc], exposure) * g;", """                float3 currentSample = ApplyMuLaw411(r_input_color[pc], exposure);
                up += currentSample * g;
                if (lossySkip != 0u)
                {
                    lossyMinimum = min(lossyMinimum, currentSample);
                    lossyMaximum = max(lossyMaximum, currentSample);
                    lossySum += currentSample;""" + capture + """
                }""")
    mix = "        float3 res = up * (1.0f - bf) + reproj * bf;"
    speck_args = ("lossySamples, lossyMaximum - lossyMinimum, lossyAtRest, lossyOtherMotion, "
                  if speck else "lossyAtRest, ")
    source = _replace(source, mix, mix + "\n" + r"""        if (lossySkip != 0u)
        {
            res = Fsr411LossyResolve(up, reproj, lossyMinimum, lossyMaximum, 1.0f - bf,
                                    lossyAtRest, lossyOtherMotion, lossyUncovered);
            if (FSR411_LOSSY_SPECK)
                res = Fsr411LossySpeck(res, up, reproj, lossySum * (1.0f / 9.0f),
                                       """ + speck_args + """lossyUncovered, lossyDepthEdge);
        }
""")
    return marker + source


CELL_HELPERS = r"""
// One classification per 2x2 output cell, shared by its four output pixels.
// The inputs are the cell's own motion and the probed cells only, so every
// pixel of the cell computed identical integer results before this sharing.
groupshared uint2 Fsr411LossyCellMotion[64];
groupshared uint Fsr411LossyCellFlags[64];

void Fsr411LossyClassifyCells(uint lane, uint2 groupId)
{
    // Lanes 192..255 fill at most one color-cache entry each, so they take
    // the 8x8 cells of this 16x16 output tile before the shared barrier.
    if (lossySkip == 0u || lane < 192u)
        return;
    uint local = lane - 192u;
    int2 cell = int2(groupId * 8u + uint2(local & 7u, local >> 3u));
    uint4 own = Fsr411LossyReadMotion(cell);
    bool atRest, uncovered, otherMotion;
    Fsr411LossyClassify(cell, own, atRest, uncovered, otherMotion);
    Fsr411LossyCellMotion[local] = own.xy;
    bool depthEdge = FSR411_LOSSY_SPECK && Fsr411LossyDepthEdge(cell, own);
    Fsr411LossyCellFlags[local] = (atRest ? 1u : 0u) | (uncovered ? 2u : 0u) | (otherMotion ? 4u : 0u)
                                | (depthEdge ? 8u : 0u);
}
"""


def apply_lossy_post_cells(source):
    """Share per-cell skip classification across a cell's four pixels.

    Call after apply_lossy_post and apply_post_optimization. Classification
    runs in the cache helper before its existing group barrier; only the
    unchanged integer motion/classification values are shared.
    """
    marker = "// fsr411-generated-lossy-post-cells\n"
    if source.startswith(marker):
        return source
    if "fsr411-generated-lossy-post:" not in source or "fsr411-generated-post-color-cache:" not in source:
        raise ValueError("cell classification requires the lossy color-cached POST")
    # The cache helper calls the cell classifier, so declare it first.
    source = _replace(source, "#define FSR411_POST_CACHE_SIDE 20\n", CELL_HELPERS + "#define FSR411_POST_CACHE_SIDE 20\n")
    source = _replace(source,
                      "    // All lanes, including those outside a partial output tile, reach this.\n"
                      "    GroupMemoryBarrierWithGroupSync();",
                      "    Fsr411LossyClassifyCells(lane, outputOrigin >> 4u);\n"
                      "    // All lanes, including those outside a partial output tile, reach this.\n"
                      "    GroupMemoryBarrierWithGroupSync();")
    source = _replace(source,
                      "        lossyOwn = Fsr411LossyReadMotion(int2(ix, iy));\n"
                      "        Fsr411LossyClassify(int2(ix, iy), lossyOwn, lossyAtRest, lossyUncovered, lossyOtherMotion);\n"
                      "        if (FSR411_LOSSY_SPECK)\n"
                      "            lossyDepthEdge = Fsr411LossyDepthEdge(int2(ix, iy), lossyOwn);",
                      "        uint cellIndex = ((outputPixel.y >> 1u) & 7u) * 8u + ((outputPixel.x >> 1u) & 7u);\n"
                      "        lossyOwn.xy = Fsr411LossyCellMotion[cellIndex];\n"
                      "        lossyAtRest = (Fsr411LossyCellFlags[cellIndex] & 1u) != 0u;\n"
                      "        lossyUncovered = (Fsr411LossyCellFlags[cellIndex] & 2u) != 0u;\n"
                      "        lossyOtherMotion = (Fsr411LossyCellFlags[cellIndex] & 4u) != 0u;\n"
                      "        lossyDepthEdge = (Fsr411LossyCellFlags[cellIndex] & 8u) != 0u;")
    return marker + source

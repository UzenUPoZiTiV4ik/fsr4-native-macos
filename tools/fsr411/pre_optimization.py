# SPDX-License-Identifier: MIT
"""Full Exact Fast PRE transforms applied to the generated HLSL only."""


def select_depth_values(source: str) -> str:
    """Read an in-bounds texel, then select zero for an invalid depth tap."""
    signature = "int2 dilate_mv(uint2 tid, float2 origin_offset, Texture2D<float> depth_tex)"
    reads = (
        "InValidRegion(center_pos) ? depth_tex[center_pos] : 0.0f",
        "InValidRegion(pos_depth_neigbour) ? depth_tex[pos_depth_neigbour] : 0.0f",
    )
    if source.count(signature) != 1 or any(source.count(read) != 1 for read in reads):
        raise ValueError("unexpected Full PRE depth helper layout")
    # Limit the change to the generated PRE variant. Other shaders can include
    # this header or use the same helper with a different dispatch contract.
    helper = """float Fsr411ReadPreDepth(Texture2D<float> depthTex, int2 coordinate)
{
    const uint2 index = uint2(coordinate);
    const bool2 valid = index < uint2(width_lr, height_lr);
    const uint2 safe = select(valid, index, uint2(0u, 0u));
    return select(all(valid), depthTex.Load(int3(safe, 0)), 0.0f);
}

"""
    return source.replace(signature, helper + signature).replace(
        reads[0], "Fsr411ReadPreDepth(depth_tex, center_pos)"
    ).replace(reads[1], "Fsr411ReadPreDepth(depth_tex, pos_depth_neigbour)")


def tile_depth_reads(include_source: str) -> str:
    """Route the unchanged depth search through a cooperative tile when it fits."""
    signature = "int2 dilate_mv(uint2 tid, float2 origin_offset, Texture2D<float> depth_tex)"
    reads = ("Fsr411ReadPreDepth(depth_tex, center_pos)",
             "Fsr411ReadPreDepth(depth_tex, pos_depth_neigbour)")
    if include_source.count(signature) != 1 or any(include_source.count(read) != 1 for read in reads):
        raise ValueError("unexpected Full PRE tiled-depth helper layout")
    helper = """groupshared float Fsr411PreDepthTile[256];

float Fsr411ReadPreDepthTap(Texture2D<float> depthTex, int2 coordinate, bool tiled, int2 tileOrigin)
{
    if (tiled) {
        const uint2 offset = uint2(coordinate - tileOrigin);
        return Fsr411PreDepthTile[offset.y * 16u + offset.x];
    }
    return Fsr411ReadPreDepth(depthTex, coordinate);
}

"""
    return include_source.replace(signature, helper + signature[:-1] + ", bool tiled, int2 tileOrigin)").replace(
        reads[0], "Fsr411ReadPreDepthTap(depth_tex, center_pos, tiled, tileOrigin)"
    ).replace(reads[1], "Fsr411ReadPreDepthTap(depth_tex, pos_depth_neigbour, tiled, tileOrigin)")


def prepare_depth_tile(source: str) -> str:
    bounds_exit = "    if (dtid.x >= width || dtid.y >= height)\n"
    dilation = "    int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth);"
    if source.count(bounds_exit) != 1 or source.count(dilation) != 1:
        raise ValueError("unexpected Full PRE workgroup layout")
    # For 16 output pixels at inv_scale <= 0.75, the rounded first and
    # last taps fit 16 depth texels starting two before the tile origin.
    # The outer dispatch permits partial tiles, so the barrier must come
    # before any lane can exit.
    setup = """    const uint2 depthOutputOrigin = gid.xy << 4u;
    const bool useDepthTile = all(inv_scale > 0.0f) && all(inv_scale <= 0.75f)
        && all(depthOutputOrigin < 65536u);
    const int2 depthOrigin = int2(floor(float2(depthOutputOrigin) * inv_scale)) - 2;
    if (useDepthTile) {
        const uint lane = LocalThreadId.x;
        const int2 coordinate = depthOrigin + int2(lane & 15u, lane >> 4u);
        Fsr411PreDepthTile[lane] = Fsr411ReadPreDepth(r_depth, coordinate);
        GroupMemoryBarrierWithGroupSync();
    }

"""
    search = """    int2 mv_dialated_pos;
    if (useDepthTile)
        mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, true, depthOrigin);
    else
        mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, false, depthOrigin);"""
    return source.replace(bounds_exit, setup + bounds_exit).replace(dilation, search)


def sample_integer_history(source: str) -> str:
    """Skip the zero-weight Catmull-Rom taps at integral history coordinates."""
    fraction = "    float2 f = samplePos - texPos1;\n"
    if source.count(fraction) != 1 or source.count("r_history_color.SampleLevel(") != 9:
        raise ValueError("unexpected Full PRE history filter")
    fast_path = """
    if (all(f == float2(0.0f, 0.0f))) {
        history_color = r_history_color.SampleLevel(g_history_sampler, texPos1 / texSize, 0.0f);
        return true;
    }
"""
    return source.replace(fraction, fraction + fast_path)

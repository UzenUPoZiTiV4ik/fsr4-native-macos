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

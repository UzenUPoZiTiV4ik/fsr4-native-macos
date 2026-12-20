# SPDX-License-Identifier: MIT
"""Specializations of the imported, prepared-color Lite PRE and PRE_REUSE."""
import re

from fsr412.optimization import closing, pre_quad_routing


PRE_TILE_SIDE = 16
PRE_WIDE_SIDE = 20
_FRAME = "MLSR_Optimized_Constants"
_CURRENT = "r_auto_exposure_texture.read(uint2(uint2(0u)), 0u).x"
_PREVIOUS = "r_auto_exposure_texture.read(uint2(uint2(1u, 0u)), 0u).x"
_INPUT = "r_input_exposure.read(uint2(uint2(0u)), 0u).x"
_COLOR = re.compile(
    r"r_prepared_color\.read\(uint2\(uint2\(clamp\(int2\(uint2\((_\d+), (_\d+)\)\), int2\(0\), (_\d+)\)\)\), 0u\)\.xyz")
_DEPTH = re.compile(r"r_depth\.read\(uint2\(uint2\((_\d+)\)\), 0u\)")


def pre_exposure(text, skip_roundtrip):
    """Load each exposure once; only approximate the round-trip in lossy modes."""
    current = re.search(r"^        float (_\d+) = [^;\n]+ / MLSR_Optimized_Constants\.preExposure;", text, re.M)
    if not current or text.count(_PREVIOUS) != 1:
        raise ValueError("Lite PRE exposure layout changed")
    if text.count(_INPUT) == 2:
        start = text.index("        if (" + _INPUT)
        text = (text[:start] + f"        const float fsr412InputExposure = {_INPUT};\n" +
                text[start:].replace(_INPUT, "fsr412InputExposure"))
    elif text.count(_CURRENT) == 1 and _INPUT not in text:
        # Gather the red component at the seam of the 2x1 R32Float texture.
        # With edge clamp, the lower and upper rows are identical: x=current,
        # y=previous. Unlike a linear sample this has no rounding or blending.
        load = ("        constexpr sampler fsr412ExposureSampler(coord::normalized, address::clamp_to_edge);\n"
                "        const float2 fsr412Exposures = r_auto_exposure_texture.gather(\n"
                "            fsr412ExposureSampler, float2(0.5)).xy;\n")
        text = text[:current.start()] + load + text[current.start():].replace(_CURRENT, "fsr412Exposures.x").replace(_PREVIOUS, "fsr412Exposures.y")
    else:
        raise ValueError("Lite PRE current exposure changed")
    if not skip_roundtrip:
        return text

    start = text.index("precise::max(log(")
    end = closing(text, text.index("(", start)) + 1
    expr = text[start:end]
    history = re.search(r"exp\((precise::max\(_\d+, float3\(0\.0\)\)) \* 8\.51788043975830078125\)", expr)
    previous = (_PREVIOUS if _PREVIOUS in expr else "fsr412Exposures.y") + f" / {_FRAME}.previous_preExposure"
    if not history or previous not in expr or f" * {current[1]}) * 150.0" not in expr:
        raise ValueError("Lite PRE history MuLaw changed")
    line = text.rindex("\n", 0, start) + 1
    slow = expr.replace(previous, "fsr412PreviousExposure")
    return (text[:line] + f"            const float fsr412PreviousExposure = {previous};\n"
            f"            const bool fsr412Unchanged = fsr412PreviousExposure == {current[1]} && "
            "fsr412PreviousExposure > 0.0 && isfinite(fsr412PreviousExposure);\n" + text[line:start] +
            f"(fsr412Unchanged ? {history[1]} : {slow})" + text[end:])


def reduced_grid_pre(text):
    """Keep the original four FP32 taps when RG final has its own color cache."""
    text = pre_exposure(text, skip_roundtrip=False)
    text = pre_quad_routing(text, direct=True)
    # RG final reprojects full-resolution history itself. The neural network
    # consumes the PRE result in registers, never this virtual-resolution copy.
    text, writes = re.subn(r"^ +rw_reprojected_color\.write\([^\n]+;\n", "", text, flags=re.M)
    text, bindings = re.subn(
        r"texture2d<half, access::write> rw_reprojected_color \[\[texture\(\d+\)\]\], ", "", text)
    if writes != 1 or bindings != 1 or "rw_reprojected_color" in text:
        raise ValueError("Unexpected Lite PRE reprojection layout")
    return text


def _wide_fill(text, side):
    # At v <= 1 and |jitter| <= 1, colour needs offsets -2..17 and
    # depth -1..17 relative to floor(T*v). Cover all 400 cells before
    # the barrier. Each of the 256 lanes loads one or two texels.
    depth = "texture2d<float> r_depth" in text
    fill = f"""    threadgroup packed_float3 fsr412ColorTile[{side * side}];
    const int2 fsr412Origin = int2(floor(float2(gl_WorkGroupID.xy * 16u) * {_FRAME}.inv_scale)) - 2;
    const int2 fsr412Max = int2({_FRAME}.width_lr, {_FRAME}.height_lr) - 1;
"""
    if depth:
        fill += f"    threadgroup float fsr412DepthTile[{side * side}];\n"
    fill += f"""    for (uint index = gl_LocalInvocationID.x; index < {side * side}u; index += 256u)
    {{
        const int2 fsr412Coord = fsr412Origin + int2(index % {side}u, index / {side}u);
        fsr412ColorTile[index] = r_prepared_color.read(uint2(clamp(fsr412Coord, int2(0), fsr412Max)), 0u).xyz;
"""
    if depth:
        fill += "        fsr412DepthTile[index] = r_depth.read(uint2(fsr412Coord), 0u).x;\n"
    fill += "    }\n"
    return fill


def pre_tile(text, side=PRE_TILE_SIDE):
    """Cooperative loading, no divergent barriers, and no per-tap bounds tests.

    With T the output group origin, v the render/output ratio, start the tile
    at floor(T*v)-2. Relative to floor(T*v), the four color taps are
    floor(frac(T*v) + (o+0.5)*v - 0.5 + jitter) + {0,1}, o in [0,15].
    Depth rounds frac(T*v) + (o+0.5)*v - 0.5, o in [-1,16], to nearest.
    For |jitter|<=1 the 16x16 tile covers v<=(16-3)/18 with room for
    fp32 error. The 20x20 variant extends coverage to v=1 (see _wide_fill).
    Keep depth's *unclamped* uint2 texture read, including at negative coords.
    The optional extra clamped LossyRecord load is not a dilation tap.
    """
    taps = list(_COLOR.finditer(text))
    if len(taps) != 4 or len({tap[3] for tap in taps}) != 1:
        raise ValueError("Lite PRE color taps changed")
    header = re.search(r"^kernel void [^\n]*\bgl_LocalInvocationID \[\[thread_position_in_threadgroup\]\][^\n]*\)\n\{\n", text, re.M)
    if not header or "gl_WorkGroupID.x * 16u, gl_WorkGroupID.y * 16u" not in text:
        raise ValueError("Lite PRE group layout changed")
    if side == PRE_TILE_SIDE:
        fill = f"""    threadgroup packed_float3 fsr412ColorTile[{side * side}];
    const uint fsr412LaneIndex = gl_LocalInvocationID.x;
    const int2 fsr412Origin = int2(floor(float2(gl_WorkGroupID.xy * 16u) * {_FRAME}.inv_scale)) - 2;
    const int2 fsr412Coord = fsr412Origin + int2(fsr412LaneIndex % {side}u, fsr412LaneIndex / {side}u);
    const int2 fsr412Max = int2({_FRAME}.width_lr, {_FRAME}.height_lr) - 1;
    fsr412ColorTile[fsr412LaneIndex] = r_prepared_color.read(uint2(clamp(fsr412Coord, int2(0), fsr412Max)), 0u).xyz;
"""
        if "texture2d<float> r_depth" in text:
            fill += f"""    threadgroup float fsr412DepthTile[{side * side}];
    fsr412DepthTile[fsr412LaneIndex] = r_depth.read(uint2(fsr412Coord), 0u).x;
"""
    elif side == PRE_WIDE_SIDE:
        fill = _wide_fill(text, side)
    else:
        raise ValueError("Unknown Lite PRE tile size")

    if "texture2d<float> r_depth" in text:
        reads = _DEPTH.findall(text)
        if len(set(reads)) != 9:
            raise ValueError("Lite PRE depth dilation changed")
        center_depth = re.search(
            r"^( +)int2 (_\d+) = int2\(rint\((_\d+) \+ (_\d+)\)\);\n",
            text,
            re.M,
        )
        pix_expr = re.search(r"float2 (_\d+) = float2\(_\d+\);\n\s+float2 " + (re.escape(center_depth[3]) if center_depth else "_"), text)
        if not center_depth or not pix_expr:
            raise ValueError("Lite PRE depth dilation coordinates changed")
        ind, p_vec, off_vec, pix_vec = center_depth[1], center_depth[3], center_depth[4], pix_expr[1]
        scal_decls = (
            f"{ind}const int fsr412DxM1 = int(rint((({pix_vec}.x - 1.0f) * {_FRAME}.inv_scale.x) + {off_vec}.x));\n"
            f"{ind}const int fsr412Dx0 = int(rint({p_vec}.x + {off_vec}.x));\n"
            f"{ind}const int fsr412DxP1 = int(rint((({pix_vec}.x + 1.0f) * {_FRAME}.inv_scale.x) + {off_vec}.x));\n"
            f"{ind}const int fsr412DyM1 = int(rint((({pix_vec}.y - 1.0f) * {_FRAME}.inv_scale.y) + {off_vec}.y));\n"
            f"{ind}const int fsr412Dy0 = int(rint({p_vec}.y + {off_vec}.y));\n"
            f"{ind}const int fsr412DyP1 = int(rint((({pix_vec}.y + 1.0f) * {_FRAME}.inv_scale.y) + {off_vec}.y));\n"
            f"{ind}int2 {center_depth[2]} = int2(fsr412Dx0, fsr412Dy0);\n"
        )
        text = text[:center_depth.start()] + scal_decls + text[center_depth.end():]
        dx_map = {"-1.0": "fsr412DxM1", "0.0": "fsr412Dx0", "1.0": "fsr412DxP1"}
        dy_map = {"-1.0": "fsr412DyM1", "0.0": "fsr412Dy0", "1.0": "fsr412DyP1"}

        def replace_nbr(m):
            ox = m[2]
            oy = m[3] if m[3] is not None else m[2]
            return f"{ind}int2 {m[1]} = int2({dx_map[ox]}, {dy_map[oy]});\n"

        nbr_pat = re.compile(
            rf"^{re.escape(ind)}int2 (_\d+) = int2\(rint\(\(\({re.escape(pix_vec)} \+ float2\((-?1\.0|0\.0)(?:, (-?1\.0|0\.0))?\)\) \* {_FRAME}\.inv_scale\) \+ {re.escape(off_vec)}\)\);\n",
            re.M,
        )
        text, nbr_count = nbr_pat.subn(replace_nbr, text)
        if nbr_count != 8:
            raise ValueError(f"Lite PRE depth neighbor rint count changed: {nbr_count}")
        text = _DEPTH.sub(lambda tap: f"float4(fsr412DepthTile[fsr412PreIndex({tap[1]}, fsr412Origin)])", text)
    fill += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    text = _COLOR.sub(lambda tap: f"fsr412_pre_read(fsr412ColorTile, fsr412PreIndex(int2({tap[1]}, {tap[2]}), fsr412Origin))", text)
    helper = ("static inline uint fsr412PreIndex(int2 coord, int2 origin) {\n"
              f"    const int2 cell = coord - origin;\n    return uint(cell.y * {side} + cell.x);\n}}\n\n"
              "static inline float3 fsr412_pre_read(threadgroup const packed_float3 *tile, uint index) {\n"
              "    float3 value;\n    __builtin_memcpy(&value, &tile[index], sizeof(packed_float3));\n    return value;\n}\n\n")
    return text[:header.start()] + helper + text[header.start():header.end()] + fill + text[header.end():]


def register_pre_tile(kernels, out, stage, compile_source):
    info = kernels[stage]
    if info["wgsize"] != [256, 1, 1]:
        raise ValueError("Lite PRE requires 256 threads")
    name = stage + "_tile"
    source = pre_tile((out / stage).with_suffix(".metal").read_text())
    _, lib = compile_source(source, out / name)
    kernels[name] = dict(info, stage=name, library=lib.name, tile_side=PRE_TILE_SIDE)

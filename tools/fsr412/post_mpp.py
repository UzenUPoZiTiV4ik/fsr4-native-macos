# SPDX-License-Identifier: MIT
"""Run the direct Lite POST projection on Metal 4 cooperative tensors.

The last transposed convolution (CT2D) maps 16 INT8 channels to eight values
for each of four output pixels. The scalar shader repeats it per lane. Here a
SIMD group multiplies its 8x4 cells by the whole 16x32 matrix at once, then
two shuffles hand every lane the 32 products of the cell it shades. The probe
in fsr411_mpp.metal (kMppLitePost) checks that routing before the host selects
this shader. post_direct always stays available as the fallback.
"""

import hashlib
import re
import struct

_NAME = r"_\d+"
_BIAS = r"int4\((-?\d+(?:, -?\d+){3})\)"
# SHA-256 of the projection and Gaussian filter with numbered names and biases
# removed. Their FMA placement is reproduced by hand below, so any other shape
# must be checked against the original output before it is added here.
_SHAPE = "01f62fd4fe95c87451fb16afc48c7ed61df8e87b85aa95bd94d3570679fc940d"

_HELPERS = """template <uint I, class T> static inline void fsr412_load(thread T &left, const device uint *words, uint2 base, uint2 limit, uint pitch)
{
    const auto c = left.get_multidimensional_index(I);
    const uint2 cell = base + uint2(uint(c[1]) & 7u, uint(c[1]) >> 3u);
    char4 v = char4(0);
    if (all(cell < limit)) v = as_type<char4>(words[(cell.y * pitch + cell.x * 16u + uint(c[0])) >> 2u]);
    left[I] = v.x; left[I + 1u] = v.y; left[I + 2u] = v.z; left[I + 3u] = v.w;
    if constexpr (I + 4u < 16u) fsr412_load<I + 4u>(left, words, base, limit, pitch);
}
template <uint I, class T> static inline void fsr412_unpack(thread T &out, thread int4 *q)
{
    q[I / 4u] = int4(out[I], out[I + 1u], out[I + 2u], out[I + 3u]);
    if constexpr (I + 4u < 32u) fsr412_unpack<I + 4u>(out, q);
}

"""

_ARGUMENTS = (", const device uchar *Fsr411MppWeights [[buffer(8)]], uint fsr412Lane [[thread_index_in_simdgroup]], "
              "uint fsr412Simd [[simdgroup_index_in_threadgroup]])")

_CELL = """        const uint fsr412Row = ((fsr412Lane >> 1u) & 3u) | ((fsr412Lane >> 2u) & 4u) | ((fsr412Lane & 1u) << 3u) | ((fsr412Lane & 8u) << 1u);
        const uint2 fsr412Base = gl_WorkGroupID.xy * 16u + uint2((fsr412Simd & 1u) * 8u, (fsr412Simd >> 1u) * 4u);
        uint2 {cell} = fsr412Base + uint2(fsr412Row & 7u, fsr412Row >> 3u);
"""

_PROJECTION = """        // Native POST-CNB cache, compact NHWC INT8 at scratch byte zero.
        // Each SIMD group multiplies its 8x4 cells by the 16x32 projection in one operation.
        constexpr auto fsr412Desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<fsr412Desc, metal::execution_simdgroup> fsr412Op;
        auto fsr412Left = fsr412Op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        fsr412_load<0>(fsr412Left, ScratchBuffer._m0, fsr412Base, {limit}, {pitch}u);
        auto fsr412Weights = tensor<device int8_t, extents<int, 32, 16>, tensor_inline>((device int8_t *)Fsr411MppWeights, extents<int, 32, 16>());
        auto fsr412Out = fsr412Op.template get_destination_cooperative_tensor<decltype(fsr412Left), decltype(fsr412Weights), int>();
        fsr412Op.run(fsr412Left, fsr412Weights, fsr412Out);
        int4 fsr412Ct[8];
        fsr412_unpack<0>(fsr412Out, fsr412Ct);
        // Two butterflies route all 32 products of a cell to the lane that shades it.
        const bool fsr412Odd = (fsr412Lane & 1u) != 0u, fsr412High = (fsr412Lane & 8u) != 0u;
        for (uint fsr412I = 0u; fsr412I < 8u; fsr412I += 2u)
        {
            const int4 a = fsr412Ct[fsr412I], b = fsr412Ct[fsr412I + 1u], x = simd_shuffle_xor(fsr412Odd ? a : b, ushort(1));
            fsr412Ct[fsr412I] = fsr412Odd ? x : a;
            fsr412Ct[fsr412I + 1u] = fsr412Odd ? b : x;
        }
        for (uint fsr412I = 0u; fsr412I < 4u; ++fsr412I)
        {
            const int4 a = fsr412Ct[fsr412I], b = fsr412Ct[fsr412I + 4u], x = simd_shuffle_xor(fsr412High ? a : b, ushort(8));
            fsr412Ct[fsr412I] = fsr412High ? x : a;
            fsr412Ct[fsr412I + 4u] = fsr412High ? b : x;
        }
"""


def _filter(side, index, pixel, recurrent, color, first_bias, last_bias):
    """The pixel loop after the projection, with explicit FMA placement."""
    frame, scale = "MLSR_Optimized_Constants", "-2.2634675502777099609375"
    lines = [
        f"const uint fsr412Phase = ((uint({index}) & 1u) << 2u) | (uint({index}) & 2u);",
        f"{recurrent}[{index}] = float4(1.0) / (float4(1.0) + exp(-(float4(fsr412Ct[fsr412Phase + 1u] + int4({first_bias})) * 0.0009765625)));",
        f"const float4 fsr412Params = float4(fsr412Ct[fsr412Phase] + int4({last_bias})) * 0.0009765625;",
        f"float3 {color};",
        "{",
        "    // The compiler fuses the original expressions in exactly this order.",
        "    #pragma clang fp reassociate(off) contract(off)",
        "    const float e0 = exp(fsr412Params.x), e1 = exp(-fsr412Params.x);",
        "    const float a1 = 2.0 / (1.0 + exp(-fsr412Params.y)), a2 = 2.0 / (1.0 + exp(-fsr412Params.z));",
        "    const float q1 = a1 * a1, q2 = a2 * a2;",
        f"    const float2 bias = {frame}.jitter + float2(-0.5);",
        f"    const float2 pf = float2(float({pixel}.x), float({pixel}.y)) + float2(0.5);",
        f"    const float2 pc = fma(pf, {frame}.inv_scale, bias);",
        "    const int2 ci = int2(rint(pc));",
        "    const uint base = fsr412_tile_base(fsr412TileOrigin, ci);",
        "    const float tq = ((((e0 - e1) * 2.0) * a1) * a2) / (e0 + e1);",
    ]
    for axis in "xy":
        for i, step in enumerate((" - 1u", "", " + 1u")):
            lines.append(f"    const float w{axis}{i} = (float(uint(ci.{axis}){step}) - pc.{axis}) * {frame}.scale.{axis}, "
                         f"s{axis}{i} = w{axis}{i} * w{axis}{i};")
    lines += [f"    const float px{i} = sx{i} * q1;" for i in range(3)]
    for tap in range(9):
        x, y = tap % 3, tap // 3
        # The first row shares tq * y, the others share tq * x.
        product = f"tq * wy{y}, wx{x}" if y == 0 else f"tq * wx{x}, wy{y}"
        lines.append(f"    const float w{tap} = exp(fma({product}, fma(sy{y}, q2, px{x})) * {scale});")
    offsets = [side * (tap // 3) + tap % 3 for tap in range(9)]
    read = [f"fsr412_post_read(fsr412PostTile, base + {offset}u)" for offset in offsets]
    lines.append(f"    float3 acc = fma({read[1]}, float3(w1), {read[0]} * w0);")
    lines += [f"    acc = fma({read[tap]}, float3(w{tap}), acc);" for tap in range(2, 9)]
    lines += [
        "    const float norm = (((((((w0 + w1) + w2) + w3) + w4) + w5) + w6) + w7) + w8;",
        "    const float history = 1.0 / (1.0 + exp(-fsr412Params.w));",
        f"    const float3 old = float3(r_reprojected_color.read(uint2({pixel}), 0u).xyz);",
        f"    {color} = fma(acc * (1.0 - history), float3(1.0 / norm), old * history);",
        "}",
    ]
    return "".join(" " * 12 + line + "\n" for line in lines)


def _one(pattern, text, what):
    found = list(re.finditer(pattern, text, re.M))
    if len(found) != 1:
        raise ValueError(f"Lite POST {what} changed")
    return found[0]


def _shape(text, side):
    names = {}
    text = re.sub(_BIAS, "int4(bias)", text)
    text = re.sub(r"fsr412TapBase \+ (\d+)u", lambda m: "tap(%d, %d)" % divmod(int(m[1]), side), text)
    text = re.sub(r"_\d+(?=F?\b)", lambda m: "$" + str(names.setdefault(m[0], len(names))), text)
    return hashlib.sha256(text.encode()).hexdigest()


def pack_weights(words):
    """Transpose the signed bytes from [output][input] to the [input][output] matrix."""
    if len(words) != 128:
        raise ValueError("Lite POST projection size changed")
    source = struct.pack("<128I", *words)
    return bytes(source[output * 16 + k] for k in range(16) for output in range(32))


def lower_projection(text):
    """Return the Metal 4 shader and weight matrix for a post_direct or post_wide source."""
    table = _one(rf"^constant spvUnsafeArray<uint, 128> ({_NAME}) = spvUnsafeArray<uint, 128>\(\{{ ([^}}]*) \}}\);\n"
                 r"constant spvUnsafeArray<float4, 128> \1F = [^\n]*\n", text, "projection table")
    weights = pack_weights([int(word.rstrip("u")) for word in table[2].split(", ")])
    text = text[:table.start()] + text[table.end():]

    cell = _one(rf"^        uint2 ({_NAME}) = uint2\(\(\(({_NAME}) % 8u\) << 1u\) \| \(gl_LocalInvocationID\.x & 1u\), "
                r"\(\(\2 / 8u\) << 1u\) \| \(\(gl_LocalInvocationID\.x & 3u\) >> 1u\)\) \+ \(gl_WorkGroupID\.xy \* uint2\(16u\)\);\n",
                text, "cell layout")
    text = text[:cell.start()] + _CELL.format(cell=cell[1]) + text[cell.end():]

    # Every lane takes part in the product, so it runs before the bounds check.
    cache = _one(r"^        // Native POST-CNB cache[^\n]*\n"
                 rf"        uint fsr412CacheWord = \({cell[1]}\.y \* (\d+)u \+ {cell[1]}\.x \* 16u\) >> 2u;\n"
                 rf"(?:        uint {_NAME} = ScratchBuffer\._m0\[fsr412CacheWord \+ [0-3]u\];\n){{4}}", text, "CNB cache")
    text = text[:cache.start()] + text[cache.end():]
    barrier = _one(r"^        threadgroup_barrier\(mem_flags::mem_threadgroup\);\n"
                   rf"(?=        if \(any\({cell[1]} >= ({_NAME})\)\)\n)", text, "bounds check")
    text = text[:barrier.end()] + _PROJECTION.replace("{limit}", barrier[1]).replace("{pitch}", cache[1]) + text[barrier.end():]

    loop = _one(rf"^        for \(int ({_NAME}) = 0; \1 < 4; \1\+\+\)\n        \{{\n"
                rf"            uint2 ({_NAME}) = [^\n]*\n", text, "pixel loop")
    blend = _one(rf"^            float3 ({_NAME}) = [^\n]*r_reprojected_color\.read\([^\n]*\n", text, "history blend")
    body = text[loop.end():blend.end()]
    side = {28 * 28: 28, 38 * 38: 38}.get(int(_one(r"^    threadgroup packed_float3 fsr412PostTile\[(\d+)\];", text, "color tile")[1]))
    if not side or _shape(body, side) != _SHAPE:
        raise ValueError("Lite POST projection or filter changed")
    recurrent = _one(rf"^            ({_NAME})\[{loop[1]}\] = float4\(1\.0\) / ", body, "recurrent output")
    biases = re.findall(_BIAS, body)
    if len(biases) != 2:
        raise ValueError("Lite POST projection bias changed")
    text = text[:loop.end()] + _filter(side, loop[1], loop[2], recurrent[1], blend[1], *biases) + text[blend.end():]

    entry = _one(r"^kernel void [^\n]*\)\n(?=\{\n)", text, "entry point")
    if "[[buffer(8)]]" in entry[0] or "simdgroup" in entry[0]:
        raise ValueError("Lite POST bindings changed")
    text = text[:entry.start()] + _HELPERS + entry[0][:-2] + _ARGUMENTS + "\n" + text[entry.end():]
    return text.replace("#include <metal_stdlib>", "#include <metal_stdlib>\n#include <metal_tensor>\n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>", 1), weights

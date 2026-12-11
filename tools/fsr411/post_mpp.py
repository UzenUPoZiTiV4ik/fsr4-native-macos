# SPDX-License-Identifier: MIT
"""Generate the optional direct-input Metal 4 POST projection."""

import re
import struct


def projection_placeholder(source: str) -> str:
    """Preserve POST's scalar epilogue while supplying the dot products from Metal."""
    start = source.index("        float ct[8];")
    end = source.index("        float4 rec = ", start)
    if source[start:end].count("Fsr411PostDot4Shared(") != 4:
        raise ValueError("unexpected Full POST projection shape")

    # The lowering pass replaces these loads with the MPP result in threadgroup
    # memory. Each input cell produces four phases of eight channels.
    projection = """        uint cell = ((GTID.x >> 5u) * 8u) + ((GTID.x >> 1u) & 7u);
        float ct[8];
        [unroll] for (uint ch = 0; ch < 8; ++ch) {
            int dotProduct = asint(Fsr411ProjectionResult.Load((cell * 32u + pk * 8u + ch) * 4u));
            ct[ch] = (float)(dotProduct + CT2D_S[pk * 8u + ch]);
        }

"""
    return ("ByteAddressBuffer Fsr411ProjectionResult : register(t30);\n"
            + source[:start] + projection + source[end:])


def pack_projection_weights(source: str, packed_biases: bytes) -> bytes:
    def table(name: str, size: int):
        match = re.search(rf"static const int {name}\[{size}\] = \{{(.*?)\}};", source, re.S)
        if not match or re.sub(r"-?\d+|[\s,]", "", match[1]):
            raise ValueError(f"unexpected {name} initializer")
        values = [int(n) for n in re.findall(r"-?\d+", match[1])]
        if len(values) != size:
            raise ValueError(f"unexpected {name} size")
        return struct.pack(f"<{size}i", *values)

    weights, biases = table("CT2D_W", 128), table("CT2D_S", 32)
    if packed_biases != biases:
        raise ValueError("generated POST bias table does not match the model")
    signed = memoryview(weights).cast("b")
    for channel, (bias,) in enumerate(struct.iter_unpack("<i", biases)):
        if abs(bias) + 128 * sum(map(abs, signed[channel * 16:(channel + 1) * 16])) >= (1 << 24):
            raise ValueError("POST projection exceeds the exact float32 integer range")
    # MPP RHS is indexed [input][output], with each 32-byte row aligned.
    return biases + bytes(weights[out * 16 + k] for k in range(16) for out in range(32))


def lower_projection(source: str, layout: dict) -> str:
    base, pitch = layout["offset"], layout["row_stride"]
    if not pitch or pitch % 128 or base % 16 or layout["bytes"] % pitch:
        raise ValueError("unaligned Full POST input tensor")

    # SPIRV-Cross preserves resource and invocation names. Validate those
    # bindings rather than depending on the compiler's numbered temporaries.
    binding = r"const device (\w+)& Fsr411ProjectionResult \[\[buffer\((\d+)\)\]\]"
    match = re.search(binding, source)
    barrier = "        threadgroup_barrier(mem_flags::mem_threadgroup);"
    if not match or "[[simdgroup_index_in_threadgroup]]" in source or source.count(barrier) != 1:
        raise ValueError("unexpected Full POST projection placeholder")
    occupied = {int(n) for n in re.findall(r"\[\[buffer\((\d+)\)\]\]", source)}
    index = next((slot for slot in range(8, 16) if slot not in occupied), None)
    if index is None:
        raise ValueError("no free Full POST projection buffer slot")
    source = source[:match.start()] + (
        f"const device {match[1]}& ScratchBuffer [[buffer({match[2]})]], "
        f"const device uchar *Fsr411MppWeights [[buffer({index})]], "
        "uint fsr411PostSimdGroup [[simdgroup_index_in_threadgroup]]"
    ) + source[match.end():]
    source, count = re.subn(r"Fsr411ProjectionResult\._m0\b", "fsr411PostMppResult", source)
    if count != 8 or "Fsr411ProjectionResult" in source:
        raise ValueError(f"expected eight Full POST projection result reads, saw {count}")
    source = source.replace("#include <metal_stdlib>",
                            "#include <metal_stdlib>\n#include <metal_tensor>\n"
                            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>", 1)
    entry = source.index("{", source.index("kernel void fsr411_post_mpp(")) + 1
    source = source[:entry] + "\n    threadgroup uint fsr411PostMppResult[64 * 32];" + source[entry:]
    # Every SIMD group produces one cell row. The row pitch includes its
    # complete eight-cell X tile, and invalid bottom rows never read scratch.
    projection = f"""        const uint2 headStart = gl_WorkGroupID.xy * 8u + uint2(0u, fsr411PostSimdGroup);
        if (headStart.y * 2u < MLSR_Optimized_Constants.height) {{
            using namespace mpp::tensor_ops;
            const uint offset = ({base}u + headStart.y * {pitch}u + headStart.x * 16u) >> 2u;
            auto input = tensor<device int8_t, extents<int, 16, 8>, tensor_inline>(
                (device int8_t *)(ScratchBuffer._m0 + offset), extents<int, 16, 8>());
            auto weights = tensor<device int8_t, extents<int, 32, 16>, tensor_inline>(
                (device int8_t *)(Fsr411MppWeights + 128u), extents<int, 32, 16>());
            auto result = tensor<threadgroup int, extents<int, 32, 8>, tensor_inline>(
                (threadgroup int *)(fsr411PostMppResult + fsr411PostSimdGroup * 256u), extents<int, 32, 8>());
            constexpr auto desc = matmul2d_descriptor(8, 32, 16, false, false, false,
                                                      matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroup> projection;
            projection.run(input, weights, result);
        }}
"""
    return source.replace(barrier, projection + barrier)

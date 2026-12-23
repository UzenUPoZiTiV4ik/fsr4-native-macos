# SPDX-License-Identifier: MIT
"""Second-phase Lite PRE convolution with weights compiled into the shader."""
import re
import struct


def pre_literal_convolution(text: str, initializer: bytes) -> str:
    """Give each 64-lane block one group of four output channels.

    Quad routing makes the weights differ between neighbouring lanes, so every
    lane loads 272 bytes of them. After a barrier a whole SIMD group can share
    one channel group, whose weights are literals. The tap and reduction helpers
    keep their source shape so the compiler emits the same FMA sequence.
    """
    words = struct.unpack("<272I", initializer[:1088])
    tail = re.compile(
        r"        const uint2 fsr412Cell = [^\n]+\n        const uint fsr412WordBase = "
        r"\(\(16u \* fsr412Cell\.x\) \+ \((\d+)u \* fsr412Cell\.y\)\) >> 2u;\n"
        r"(?:        const uint4 fsr412In\d = quad_broadcast\(fsr412Local, \du\);\n){4}"
        r"        ScratchBuffer\._m0\[fsr412WordBase \+ fsr412Lane\] = fsr412_quad_group\(\n[^\n]+\);\n"
        r"        break;\n    \} while\(false\);\n\}\n")
    matches = list(tail.finditer(text))
    if len(matches) != 1:
        raise ValueError("Lite PRE routed convolution changed")
    match = matches[0]

    def literal(first):
        return "uint4(" + ", ".join(f"{word}u" for word in words[first:first + 4]) + ")"

    helpers = ""
    for group in range(4):
        channels = []
        for channel in range(group * 4, group * 4 + 4):
            taps = [f"fsr412_literal_tap({literal(channel * 8 + offset)}, q{tap})"
                    for tap, offset in enumerate((0, 4, 128, 132))]
            channels.append("fsr412_quad_reduce(" + ", ".join(taps) + ")")
        helpers += (f"static inline float4 fsr412_literal_group{group}(uint4 q0, uint4 q1, uint4 q2, uint4 q3)\n{{\n"
                    f"    return float4({', '.join(channels)}) + as_type<float4>({literal(256 + group * 4)});\n}}\n\n")
    loaded = re.search(r"static inline float fsr412_tap_dot\(constant uint \*init, uint wordOffset, uint4 inPacked\)\n\{\n"
                       r"    const uint4 w = [^\n]+\n(.*?\n\}\n)", text, re.S)
    if not loaded:
        raise ValueError("Lite PRE tap helper changed")
    helpers = ("static inline float fsr412_literal_tap(uint4 w, uint4 inPacked)\n{\n" + loaded[1] + "\n" + helpers)

    cases = "\n".join(f"    {'default' if group == 3 else f'case {group}u'}: sums = "
                      f"fsr412_literal_group{group}(quad[0], quad[1], quad[2], quad[3]); break;" for group in range(4))
    phase = f"""        fsr412Inputs[gl_LocalInvocationID.x] = fsr412Local;
        break;
    }} while(false);
    // Lanes outside the image left the loop early; all of them meet here.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cellIndex = gl_LocalInvocationID.x & 63u;
    const uint channelGroup = gl_LocalInvocationID.x >> 6u;
    const uint2 cell = gl_WorkGroupID.xy * 8u + uint2(cellIndex & 7u, cellIndex >> 3u);
    if (any(cell * 2u >= uint2(MLSR_Optimized_Constants.width, MLSR_Optimized_Constants.height))) return;
    threadgroup const uint4 *quad = fsr412Inputs + cellIndex * 4u;
    float4 sums;
    switch (channelGroup) {{
{cases}
    }}
    const int4 quantized = int4(rint(sums * 64.0));
    ScratchBuffer._m0[((16u * (cell.x + 1u) + {match[1]}u * (cell.y + 1u)) >> 2u) + channelGroup] =
        as_type<uint>(char4(clamp(quantized, int4(-128), int4(127))));
}}
"""
    text = text[:match.start()] + phase + text[match.end():]
    kernel = text.index("kernel void ")
    body = text.index("{\n", kernel) + 2
    return (text[:kernel] + helpers + text[kernel:body] +
            "    threadgroup uint4 fsr412Inputs[256];\n" + text[body:])

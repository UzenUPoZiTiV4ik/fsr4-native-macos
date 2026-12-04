"""MSL specialization for the hash-pinned V.B20 pack and Apple SIMD32 GPUs."""
import hashlib
import re
from string import Template


DESCRIPTOR = re.compile(r"struct spvDescriptorSetBuffer0\s*\{([^{}]+)\};")
FIELD = re.compile(r"^(\s*)device (\w+\*\s+(m_\d+)\s+\[\[id\(\d+\)\]\];)", re.M)
RESOURCE = re.compile(r"\bspvDescriptorSet0\.(m_\d+)\b")
ELEMENT = re.compile(r"\)\._m\d+\[")
STORE = re.compile(r"\s*(?:\)\s*)*(?:\+\+|--|(?:<<|>>|[-+*/%&|^])?=(?!=))")
REFERENCE = re.compile(r"\b(?:auto|device)\b[^;={}]*&\s*\w+\s*=")
CALL = re.compile(r"\b(\w+)(?:<\w+>)?\s*\(")
VALUE_CALLS = set("""if while for as_type abs all clamp dot exp floor isunordered length level log max min mix
    powr read round sample select sinh tanh spvFAdd spvFMul spvFSub spvFindUMSB""".split())
VALUE_TYPE = re.compile(r"(?:bool|char|short|ushort|int|uint|long|ulong|half|float)[234]?")


def may_write(statement, resource):
    # Accept only indexed loads. Raw pointers, decaying arrays (pushpull_tail),
    # references and addresses passed to atomics all retain write permission.
    start = resource.start() - 2
    element = ELEMENT.match(statement, resource.end())
    if statement[start:resource.start()] != "(*" or not element:
        return True
    prefix = statement[:start].rstrip().rstrip("(").rstrip()
    if prefix.endswith(("&", "++", "--")) or REFERENCE.search(prefix):
        return True
    position = element.end()
    depth = 1
    while depth and position < len(statement):
        char = statement[position]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        position += 1
    suffix = statement[position:]
    # Only swizzles are value members in these storage blocks. Keep unfamiliar
    # secondary indexing, method calls, or new generated access forms writable.
    swizzle = re.match(r"(?:\.[xyzwrgba]+\b)*", suffix)
    remaining = suffix[swizzle.end():].lstrip()
    return depth != 0 or remaining.startswith(("[", ".", "->")) or STORE.match(remaining) is not None


def qualify_readonly(msl):
    descriptor = DESCRIPTOR.search(msl)
    if not descriptor:
        return msl
    functions = msl[descriptor.end():]
    kernel = re.search(r"\bkernel void \w+\s*\([^{}]+\)\s*\{", functions)
    if not kernel or "spvDescriptorSet0 [[buffer(0)]]" not in kernel[0]:
        return msl
    body = functions[:kernel.start()] + functions[kernel.end():]
    # If the descriptor table itself escapes, tracking just .m_N is unsound.
    if re.search(r"\bspvDescriptorSet0\b(?!\.m_\d+\b)", body):
        return msl
    fields = descriptor[1]
    candidates = {field[3] for field in FIELD.finditer(fields)}
    for statement in re.split(r"[;{}]", body):
        if "spvDescriptorSet0." not in statement:
            continue
        # Do not infer argument directions for unknown helpers taking references.
        # Atomics always take their destination by address (tested by may_write).
        calls = CALL.findall(statement)
        unknown_call = any(name not in VALUE_CALLS and not VALUE_TYPE.fullmatch(name)
                           and not name.startswith("atomic_") for name in calls)
        for resource in RESOURCE.finditer(statement):
            if resource[1] in candidates and (unknown_call or may_write(statement, resource)):
                candidates.remove(resource[1])

    def qualify(field):
        return field[1] + "const device " + field[2] if field[3] in candidates else field[0]

    return msl[:descriptor.start(1)] + FIELD.sub(qualify, fields) + msl[descriptor.end(1):]


def _test_descriptor_analysis():
    r"""Executable regression cases: python3 -m doctest tools/anr/opt_msl.py.

    >>> desc = 'struct spvDescriptorSetBuffer0 {\n    device _T* m_1 [[id(1)]];\n};\n'
    >>> signature = 'kernel void k(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]]) {'
    >>> item = '(*spvDescriptorSet0.m_1)._m0[idx[sub[i]]]'
    >>> def readonly(code):
    ...     return 'const device' in qualify_readonly(desc + signature + code.replace('ITEM', item) + '}')
    >>> all(readonly(code) for code in ['v = ITEM;', 'x = ITEM.x == other;', 'if (ITEM.z <= 1) {}'])
    True
    >>> any(readonly(code) for code in ['ITEM = 1;', 'ITEM.xy += 1;', '++ITEM;', 'ITEM[1] = 0;'])
    False
    >>> any(readonly(code) for code in ['auto p = &ITEM; *p = 1;', 'auto& a = ITEM; a++;', 'mutate(ITEM);'])
    False
    >>> readonly('atomic_fetch_or_explicit((device atomic_uint*)&ITEM, 1u, memory_order_relaxed);')
    False
    >>> readonly('auto *p = (*spvDescriptorSet0.m_1)._m0; p[i] = 1;')
    False
    >>> readonly('auto& ds = spvDescriptorSet0; (*ds.m_1)._m0[i] = 1;')
    False
    """


# Generated SSA IDs are not an ABI. Only specialize audited, complete bodies;
# unknown versions of SPIRV-Cross keep the portable translation.
TRUST_TEX = "46ea968ea5ee00cd6770764d85c1d42a43da50a20d9a6dc7a6d3c24c1be52c30"
TRUST_LINEAR = "81bf9aa7484373059c143818684490d31bc83948942b4b1f2e42cf1b31b5da32"
PAIR_INPUTS = "cd555ad06f34c8a0d7b5e54bbd8b4667073303c2dad9e0d96f3b0e9ff1681fc7"
PUSH0 = "0649904f58f75888e191d5f2c3c25cf1bf58dc0b460e70826b58ee9b7eba5c27"
OCCL_FLAGS = "d9afe73bbe27364e848f2c9399206151f6b429b28d0c9fd05061b9963314b63b"

SIMD_HELPERS = """
// In a 16x16 Apple compute group, each SIMD32 spans two adjacent rows.
template<typename T>
inline T sum2x2(T v) {
    return ((v + simd_shuffle_xor(v, 1)) + simd_shuffle_xor(v, 16)) + simd_shuffle_xor(v, 17);
}

template<typename T>
inline T sum4x2(T v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    return v + simd_shuffle_xor(v, 16);
}

inline float4 mergeBounds(float4 a, float4 b) {
    return float4(precise::min(a.xy, b.xy), precise::max(a.zw, b.zw));
}

inline float4 bounds8x2(float4 v) {
    v = mergeBounds(v, simd_shuffle_xor(v, 1));
    v = mergeBounds(v, simd_shuffle_xor(v, 2));
    v = mergeBounds(v, simd_shuffle_xor(v, 4));
    return mergeBounds(v, simd_shuffle_xor(v, 16));
}

inline float4 bounds8x8(threadgroup const float4 *rows, uint quadrant) {
    const uint i = (quadrant / 2) * 8 + (quadrant % 2);
    return mergeBounds(mergeBounds(rows[i], rows[i+2]), mergeBounds(rows[i+4], rows[i+6]));
}
"""

# V.B20 SPIR-V emits a +/-2 ULP float search loop and 64-bit integer shift-divide
# loops for resolution ratios; Metal's precise::divide matches all 4M pairs bit-for-bit.
ULP_DIVIDE = re.compile(
    r"(?P<i> +)float (?P<out>_\d+);\n"
    r"(?P=i)do\n(?P=i)\{\n"
    r"(?P=i)    float _\d+ = (?P<x>[^;\n]+) / (?P<y>[^;\n]+);\n"
    r"(?P=i)    bool _\d+;\n"
    r"(?P=i)    if \([^)]+ == 0\.0\).*?int _\d+ = -2;.*?"
    r"\n(?P=i)\} while\(false\);",
    re.S,
)

UMSB_RATIO = re.compile(
    r"(?P<i> +)float (?P<out>_\d+);\n"
    r"(?P=i)do\n(?P=i)\{\n"
    r"(?P=i)    if \((?P<a>[^\n=]+) == (?P<b>[^)\n]+)\)\n"
    r"(?P=i)    \{\n"
    r"(?P=i)        (?P=out) = 1\.0;\n"
    r"(?P=i)        break;\n"
    r"(?P=i)    \}\n"
    r"(?P=i)    int _\d+ = \(24 \+ int\(spvFindUMSB\((?P=b)\)\)\) - int\(spvFindUMSB\((?P=a)\)\);.*?"
    r"\n(?P=i)\} while\(false\);",
    re.S,
)

BANK_ROUND = re.compile(
    r"(?P<i> +)float (?P<f>_\d+) = floor\((?P<src>[^;]+) \+ 0\.5\);\n"
    r"(?P=i)bool (?P<cnd>_\d+);\n"
    r"(?P=i)if \(\((?P=f) - (?P=src)\) == 0\.5\)\n"
    r"(?P=i)\{\n"
    r"(?P=i)    (?P=cnd) = fmod\((?P=f), 2\.0\) != 0\.0;\n"
    r"(?P=i)\}\n"
    r"(?P=i)else\n"
    r"(?P=i)\{\n"
    r"(?P=i)    (?P=cnd) = false;\n"
    r"(?P=i)\}\n"
    r"(?P=i)float (?P<out>_\d+);\n"
    r"(?P=i)if \((?P=cnd)\)\n"
    r"(?P=i)\{\n"
    r"(?P=i)    (?P=out) = (?P=f) - 1\.0;\n"
    r"(?P=i)\}\n"
    r"(?P=i)else\n"
    r"(?P=i)\{\n"
    r"(?P=i)    (?P=out) = (?P=f);\n"
    r"(?P=i)\}",
)

def simplify_portable_math(msl):
    msl = ULP_DIVIDE.sub(r"\g<i>float \g<out> = precise::divide(\g<x>, \g<y>);", msl)
    msl = UMSB_RATIO.sub(r"\g<i>float \g<out> = precise::divide(float(\g<a>), float(\g<b>));", msl)
    msl = BANK_ROUND.sub(r"\g<i>float \g<out> = rint(\g<src>);", msl)
    return msl

TRUST_TAIL = Template("""
        const uint2 xy = gl_LocalInvocationID.xy;
        const uint strip = xy.y / 2;
        const uint tid = 16 * xy.y + xy.x;
        const auto params = *spvDescriptorSet0.$params;
        const float4 bounds = bounds8x2($valid ? float4($motion, $motion) : float4(1e30f, 1e30f, -1e30f, -1e30f));
        const float2 depths = simd_sum(float2($depth_a, $depth_b));
        const float4 pair = sum2x2(float4($value, $flow, $weight));
        const float3 flowSum = sum4x2(float3($flow, $weight));
        const float3 colorSum = sum4x2($color);
        if ((tid & 23u) == 0u) boundsRows[strip * 2 + xy.x / 8] = bounds;
        if ((tid & 31u) == 0u) depthRows[strip] = depths;
        if ((tid & 19u) == 0u) {
            const uint part = strip * 4 + xy.x / 4;
            flowRows[part] = flowSum;
            colorRows[part] = colorSum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Quadrants live in lanes 0..3 of simdgroup 0; run simd_max/simd_any uniformly
        // across all 32 lanes of simdgroup 0 so each group issues at most one global atomic.
        if (tid < 32u) {
            bool inBounds = false;
            float localPeak = 0.0f;
            if (tid < 4u) {
                const uint2 pos = gl_WorkGroupID.xy * 2 + uint2(tid % 2, tid / 2);
                inBounds = pos.x < params._m40 && pos.y < params._m41;
                if (inBounds) {
                    const uint index = (params._m41 + pos.y) * params._m40 + pos.x;
                    const float4 b = bounds8x8(boundsRows, tid);
                    (*spvDescriptorSet0.$bounds_out)._m0[index] = b;
                    if (params._m42) (*spvDescriptorSet0.$copy_out)._m0[index] = b;
                    const float2 peak = precise::max(abs(b.xy), abs(b.zw));
                    localPeak = precise::max(peak.x, peak.y);
                }
            }
            if (params._m43) {
                const float peakMax = simd_max(localPeak);
                const bool anyBounds = simd_any(inBounds);
                if (tid == 0u && anyBounds) {
                    atomic_fetch_max_explicit((device atomic_uint*)&(*spvDescriptorSet0.$peak_out)._m0[0],
                                              as_type<uint>(peakMax), memory_order_relaxed);
                }
            }
        }
        if (tid == 0) {
            const uint index = 2 * (gl_WorkGroupID.y * params._m39 + gl_WorkGroupID.x);
            float2 sum = 0;
            for (uint i = 0; i < 8; ++i) sum += depthRows[i];
            (*spvDescriptorSet0.$depth_out)._m0[index] = sum.x;
            (*spvDescriptorSet0.$depth_out)._m0[index+1] = sum.y;
        }
        if ((tid & 17u) == 0u && pair.w > 0) {
            const uint2 pos = gl_WorkGroupID.xy * 8 + xy / 2;
            if (pos.x < params._m59 && pos.y < params._m58) {
                const uint index = pos.y * params._m59 + pos.x;
                (*spvDescriptorSet0.$half_value)._m0[index] = pair.x / pair.w;
                (*spvDescriptorSet0.$half_flow)._m0[index] = pair.yz / pair.w;
            }
        }
        if (tid < 16) {
            const uint2 pos = gl_WorkGroupID.xy * 4 + uint2(tid % 4, tid / 4);
            const uint part = (tid / 4) * 8 + tid % 4;
            const float3 fw = float3(flowRows[part]) + float3(flowRows[part+4]);
            if (pos.x < params._m25 && pos.y < params._m24 && fw.z > 0) {
                const uint index = pos.y * params._m25 + pos.x;
                const float mag = length(fw.xy / fw.z);
                const float plusOne = 1.0f + mag;
                (*spvDescriptorSet0.$quarter_mag)._m0[index] = plusOne == 1.0f ? mag : log(plusOne);
                const float3 rgb = float3(colorRows[part]) + float3(colorRows[part+4]);
                (*spvDescriptorSet0.$quarter_color)._m0[index] = float4(rgb / fw.z, 0);
            }
        }
    } while(false);
}
""")


def replace_region(body, start, end, replacement):
    left = body.index(start)
    right = body.index(end, left)
    return body[:left] + replacement + body[right:]


def trust_half(body, linear):
    # V.B20 emulates a float divide with an approximate quotient followed by a
    # search over +/-2 ULP. Request a precise Metal divide instead of the search.
    quotient = re.compile(r"(?P<i> +)float (?P<out>_\d+);\n(?P=i)do\n(?P=i)\{\n"
                          r"(?P=i)    float _\d+ = (?P<x>_\d+) / (?P<y>_\d+);.*?"
                          r"\n(?P=i)\} while\(false\);", re.S)
    body, count = quotient.subn(r"\g<i>float \g<out> = precise::divide(\g<x>, \g<y>);", body)
    if count != 6:
        raise ValueError("unexpected lowband divide count")
    # Remove the redundant second identical finite/NaN check on the sampled motion/depth
    # inside the 4-pixel loop, and hoist invariant flow-resolution ratios out of the loop.
    dup_mv = re.compile(
        r"(float2 (?P<v>_\d+) = select\(float2\(0\.0\), _\d+\.xy, bool2\(_\d+\)\);)\n"
        r"(?P<i> +)float _\d+ = (?P=v)\.x;\n"
        r"(?P=i)bool _\d+;\n(?P=i)if \(\(as_type<uint>.*?"
        r"float2 (?P<dst>_\d+) = spvFMul\(select\(float2\(0\.0\), (?P=v), bool2\(_\d+\)\),",
        re.S,
    )
    body = dup_mv.sub(r"\1\n\g<i>float2 \g<dst> = spvFMul(\g<v>,", body, count=1)
    dup_z = re.compile(
        r"(float (?P<z>_\d+) = _\d+\.x;\n(?P<i> +)float (?P<z1>_\d+);\n"
        r"(?P=i)if \(\(as_type<uint>\((?P=z)\).*?\n(?P=i)\}\n"
        r"(?P=i)else\n(?P=i)\{.*?\n(?P=i)\})\n"
        r"(?P=i)float (?P<z2>_\d+);\n(?P=i)if \(\(as_type<uint>\((?P=z1)\).*?\n(?P=i)\}\n"
        r"(?P=i)else\n(?P=i)\{.*?\n(?P=i)\}",
        re.S,
    )
    body = dup_z.sub(r"\1\n\g<i>float \g<z2> = \g<z1>;", body, count=1)
    body = replace_region(body, "    threadgroup", "    do\n", """    threadgroup float4 boundsRows[16];
    threadgroup float2 depthRows[8];
    threadgroup packed_float3 flowRows[32];
    threadgroup packed_float3 colorRows[32];
""")
    if not linear:
        # _503 unpacks _483 back into the exact quantized channels already in _463.
        unpack_pat = re.compile(
            r"uint3 (?P<u1>_\d+);\s+if \((?P<srgb>_\d+)\)\s+\{\s+(?P=u1) = uint3\(_\d+ & 255u.*?else\s+\{\s+(?P=u1) = uint3\(_\d+ & 1023u.*?\}",
            re.S,
        )
        body = unpack_pat.sub(r"uint3 \g<u1> = _463;", body, count=1)

        # Replace loop-invariant reads and divides before emitting hoisted locals.
        body = body.replace(
            "(float2(float(_406), float(_410)) + float2(0.5)) / float2(float((*spvDescriptorSet0.m_37)._m21), float((*spvDescriptorSet0.m_37)._m20));",
            "(float2(float(_406), float(_410)) + float2(0.5)) * float2(_optInvW, _optInvH);",
        )
        body = body.replace("float _695 = precise::divide(float((*spvDescriptorSet0.m_37)._m21), float(_354));", "float _695 = _optMvRatioX;")
        body = body.replace("float _760 = precise::divide(float((*spvDescriptorSet0.m_37)._m20), float(_356));", "float _760 = _optMvRatioY;")
        body = body.replace("float _802 = as_type<float>((*spvDescriptorSet0.m_3)._m0[2u]);", "float _802 = _optNear;")
        body = body.replace("float _805 = as_type<float>((*spvDescriptorSet0.m_3)._m0[3u]);", "float _805 = _optFar;")
        body = body.replace(
            "float2(as_type<float>((*spvDescriptorSet0.m_3)._m0[4u]), as_type<float>((*spvDescriptorSet0.m_3)._m0[5u]))",
            "_optMvScale",
        )
        body = body.replace(
            "float2(as_type<float>((*spvDescriptorSet0.m_3)._m0[6u]), as_type<float>((*spvDescriptorSet0.m_3)._m0[7u]))",
            "_optMvOff",
        )
        body = body.replace("(*spvDescriptorSet0.m_3)._m0[8u]", "_optFlags")
        body = body.replace("precise::divide(_802, _865)", "(_802 / _865)")
        body = body.replace("precise::divide(_63, _818)", "(_63 / _818)")
        body = body.replace("precise::divide(_72, _1210)", "(_72 * _optInvW)")
        body = body.replace("precise::divide(_75, _1259)", "(_75 * _optInvH)")
        body = body.replace("precise::max", "fast::max").replace("precise::min", "fast::min")
        body = body.replace(
            "            uint _377 = 0u;\n            for (;;)",
            "            const float _optInvW = 1.0f / float((*spvDescriptorSet0.m_37)._m21);\n"
            "            const float _optInvH = 1.0f / float((*spvDescriptorSet0.m_37)._m20);\n"
            "            const float _optMvRatioX = float((*spvDescriptorSet0.m_37)._m21) / float(_354);\n"
            "            const float _optMvRatioY = float((*spvDescriptorSet0.m_37)._m20) / float(_356);\n"
            "            const uint _optFlags = (*spvDescriptorSet0.m_3)._m0[8u];\n"
            "            const float _optNear = as_type<float>((*spvDescriptorSet0.m_3)._m0[2u]);\n"
            "            const float _optFar = as_type<float>((*spvDescriptorSet0.m_3)._m0[3u]);\n"
            "            const float2 _optMvScale = float2(as_type<float>((*spvDescriptorSet0.m_3)._m0[4u]), as_type<float>((*spvDescriptorSet0.m_3)._m0[5u]));\n"
            "            const float2 _optMvOff = float2(as_type<float>((*spvDescriptorSet0.m_3)._m0[6u]), as_type<float>((*spvDescriptorSet0.m_3)._m0[7u]));\n"
            "            uint _377 = 0u;\n            for (;;)",
            1,
        )

        # Vectorize the 3 scalar asinh expansions into a single float3 pass.
        asinh_pat = re.compile(
            r"float _393 = _392\.x;.*?\(\*spvDescriptorSet0\.m_5\)\._m0\[_387\] = half4\(half3\(float3\(_925, _938, _951\)\), half\(0\.0\)\);",
            re.S,
        )
        asinh_vec = (
            "float3 _optAbs = abs(_392);\n"
            "            float3 _optAsinh = copysign(log(_optAbs + sqrt(_optAbs * _optAbs + 1.0f)), _392);\n"
            "            (*spvDescriptorSet0.m_5)._m0[_387] = half4(half3(_optAsinh), half(0.0));"
        )
        body = asinh_pat.sub(asinh_vec, body, count=1)

        # Unroll the 4x4 camera projection matmul and hoist the row/col-major branch.
        matmul_old = """                spvUnsafeArray<float, 4> _295 = _1305;
                uint _1308;
                spvUnsafeArray<float, 4> _296;
                uint _1307 = 0u;
                for (;;)
                {
                    if (!(_1307 < 4u))
                    {
                        break;
                    }
                    uint _1333;
                    if (_1206)
                    {
                        _1333 = 4u * _1307;
                    }
                    else
                    {
                        _1333 = _1307;
                    }
                    float _1341;
                    _1341 = spvFMul(_74, as_type<float>((*spvDescriptorSet0.m_3)._m0[((19u + _1333) * 4u) / 4u]));
                    float _80;
                    uint _1344;
                    uint _1343 = 1u;
                    for (;;)
                    {
                        if (!(_1343 < 4u))
                        {
                            break;
                        }
                        uint _1359;
                        if (_1206)
                        {
                            _1359 = (4u * _1307) + _1343;
                        }
                        else
                        {
                            _1359 = (4u * _1343) + _1307;
                        }
                        _80 = spvFAdd(_1341, spvFMul(_295[_1343], as_type<float>((*spvDescriptorSet0.m_3)._m0[((19u + _1359) * 4u) / 4u])));
                        _1344 = _1343 + 1u;
                        _1341 = _80;
                        _1343 = _1344;
                        continue;
                    }
                    _296[_1307] = _1341;
                    _1308 = _1307 + 1u;
                    _1307 = _1308;
                    continue;
                }"""
        matmul_new = """                const float4 _optV = float4(_1305[0], _1305[1], _1305[2], _1305[3]);
                const device float *_optM = (const device float *)((*spvDescriptorSet0.m_3)._m0 + 19u);
                const float4 _optR0 = float4(_optM[0], _optM[1], _optM[2], _optM[3]);
                const float4 _optR1 = float4(_optM[4], _optM[5], _optM[6], _optM[7]);
                const float4 _optR2 = float4(_optM[8], _optM[9], _optM[10], _optM[11]);
                const float4 _optR3 = float4(_optM[12], _optM[13], _optM[14], _optM[15]);
                float4 _optRes;
                if (_1206) {
                    _optRes = float4(dot(_optV, _optR0), dot(_optV, _optR1), dot(_optV, _optR2), dot(_optV, _optR3));
                } else {
                    _optRes = _optV.x * _optR0 + _optV.y * _optR1 + _optV.z * _optR2 + _optV.w * _optR3;
                }
                spvUnsafeArray<float, 4> _296 = spvUnsafeArray<float, 4>({ _optRes.x, _optRes.y, _optRes.z, _optRes.w });"""
        if matmul_old in body:
            body = body.replace(matmul_old, matmul_new, 1)

    first = body.index("        bool2 _2067" if linear else "        bool2 _2057")
    # Bind both translations to the named inputs and outputs of the same tail.
    locals_start = 2059 if linear else 2049
    args = {name: f"_{number}" for number, name in enumerate(
        ("color", "weight", "flow", "value", "depth_b", "depth_a", "motion"), locals_start)}
    args["valid"] = "_322" if linear else "_324"
    args["peak_out"] = "m_9" if linear else "m_7"
    slot_offset = 1 if linear else 0
    for name, number in (("params", 37), ("bounds_out", 23), ("copy_out", 24), ("depth_out", 25),
                         ("half_value", 30), ("half_flow", 31), ("quarter_mag", 32), ("quarter_color", 33)):
        args[name] = f"m_{number + slot_offset}"
    return body[:first] + TRUST_TAIL.substitute(args)


def pair_inputs(body):
    # The warped position is already clamped. A tap beyond the last row/column
    # has zero fractional weight; reuse the last texel for that tap.
    for dx, dy, out, slot, first, end in (("_466", "_469", "_530", 4, "float _470 =", "float3 _540 ="),
                                          ("_545", "_546", "_616", 3, "float _547 =", "float3 _625 =")):
        sample = f"""float3 {out};
            {{
                const float2 pos = float2({dx}, {dy});
                const uint2 lo = uint2(pos);
                const uint2 hi = min(lo + 1u, uint2((*spvDescriptorSet0.m_37)._m19, (*spvDescriptorSet0.m_37)._m18) - 1u);
                const float2 f = pos - float2(lo);
                const float2 g = 1.0f - f;
                const uint row0 = lo.y * (*spvDescriptorSet0.m_37)._m19;
                const uint row1 = hi.y * (*spvDescriptorSet0.m_37)._m19;
                {out} = float3((*spvDescriptorSet0.m_{slot})._m0[row0 + lo.x].xyz) * (g.x * g.y);
                {out} += float3((*spvDescriptorSet0.m_{slot})._m0[row0 + hi.x].xyz) * (f.x * g.y);
                {out} += float3((*spvDescriptorSet0.m_{slot})._m0[row1 + lo.x].xyz) * (g.x * f.y);
                {out} += float3((*spvDescriptorSet0.m_{slot})._m0[row1 + hi.x].xyz) * (f.x * f.y);
            }}
            """
        body = replace_region(body, first, end, sample)
    body = body.replace("threadgroup spvUnsafeArray<float, 5376> _24;",
                        "threadgroup float rows[32][19];\n    threadgroup float4 boundsRows[16];")
    body = body.replace("    threadgroup spvUnsafeArray<float, 336> _25;\n", "")
    body = replace_region(body, "        uint _890;", "        if (_204 < 4u)", """        const uint x = gl_LocalInvocationID.x;
        const uint strip = gl_LocalInvocationID.y / 2;
        const float4 bounds = bounds8x2(_887);
        if ((_204 & 23u) == 0u) boundsRows[strip * 2 + x / 8] = bounds;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 19; ++c) {
            const uint src = c < 4u ? c : c < 11u ? c + 1u : c + 2u;
            const float partial = sum4x2(_193[src]);
            if ((_204 & 19u) == 0u) rows[strip * 4 + x / 4][c] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
""")
    body = replace_region(body, "            float4 _959;", "            bool _1004;",
                          "            const float4 _959 = bounds8x8(boundsRows, _204);\n")
    body = replace_region(body, "        uint _1039 =", "        uint _1046 =", """        const uint row = (_204 / 4u) * 8u + _204 % 4u;
        const float count = rows[row][18] + rows[row+4][18];
        if (!count) break;
        const float invCount = 1.0f / count;
        float means[21];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 20; ++c) {
            if (c == 4u || c == 12u) means[c] = 1.0f;
            else {
                const uint src = c < 4u ? c : c < 12u ? c - 1u : c - 2u;
                means[c] = (rows[row][src] + rows[row+4][src]) * invCount;
            }
        }
""")
    body = replace_region(body, "            uint _1223;", "            _1174 =", """            const uint base = 8u * _1173;
            device half4 *out = (device half4 *)(spvDescriptorSet0.m_30->_m0 + _1201 * 16u);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 8; c += 4u) {
                out[c / 4u] = half4(means[base+c], means[base+c+1], means[base+c+2], means[base+c+3]);
                out[2u+c/4u] = half4(_195[c], _195[c+1], _195[c+2], _195[c+3]);
            }
            for (uint c = 0; c < 3; ++c) spvDescriptorSet0.m_31->_m0[_1201*3u+c] = means[base+c];
""")
    body = replace_region(body, "        float2 _1188 =", "        break;", """        spvDescriptorSet0.m_32->_m0[_1051] = float2(means[16], means[17]);
        spvDescriptorSet0.m_33->_m0[_1051] = float2(means[18], means[19]);
""")
    flags = "((*spvDescriptorSet0.m_15)._m0[_231] & 16u) != 0u"
    body = body.replace(flags, "flag16").replace("float _698 =", f"const bool flag16 = {flags};\n            float _698 =")
    body = body.replace("float _704 = (*spvDescriptorSet0.m_13)._m0[2];", "float _704 = _698;")
    body = body.replace("precise::tanh", "fast::tanh").replace("precise::max", "fast::max")
    return body.replace(" - (*spvDescriptorSet0.m_13)._m0[2];", " - _698;")


def push0(body):
    body = body.replace("        uint _240;\n", "")
    body = replace_region(body, "    threadgroup", "    bool _", "    threadgroup float4 boundsRows[16];\n")
    body = replace_region(body, "        float2 _271;", "        _296 = _271;", """        float2 _271 = _236;
        if ((*spvDescriptorSet0.m_14)._m11) {
            const float scale = precise::max(2.0f * as_type<float>((*spvDescriptorSet0.m_3)._m0[0]), 64.0f) * (1.0f / 32767.0f);
            const short2 packed = short2(clamp(round(_236 / scale), -32767.0f, 32767.0f));
            spvDescriptorSet0.m_6->_m0[_127] = as_type<uint>(packed);
            _271 = float2(packed) * scale;
        } else spvDescriptorSet0.m_7->_m0[_127] = _271;
""")
    return body[:body.index("    uint _308 =")] + """    uint2 xy = gl_LocalInvocationID.xy;
    uint tid = xy.y * 16u + xy.x;
    const float4 bounds = bounds8x2(_102 ? float4(_296, _296) : float4(1e30f, 1e30f, -1e30f, -1e30f));
    if ((tid & 23u) == 0u) boundsRows[(tid >> 5u) * 2u + xy.x / 8u] = bounds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        const uint2 pos = gl_WorkGroupID.xy * 2u + uint2(tid & 1u, tid >> 1u);
        if (pos.x < spvDescriptorSet0.m_14->_m25 && pos.y < spvDescriptorSet0.m_14->_m26)
            spvDescriptorSet0.m_10->_m0[pos.y * spvDescriptorSet0.m_14->_m25 + pos.x] = bounds8x8(boundsRows, tid);
    }
}
"""


def occl_flags(body):
    body = body.replace("((((*spvDescriptorSet0.m_10)._m0[_169] & 4u) != 0u) ? _175 : false)",
                        "(_175 ? (((*spvDescriptorSet0.m_10)._m0[_169] & 4u) != 0u) : false)")
    body = body.replace("log(_1095)", "_175 ? log(_1095) : float2(0.0f)")
    return body[:body.index("    uint _1112 =")] + """    threadgroup float minima[8];
    if (simd_is_first()) minima[subgroup] = _1110;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (subgroup == 0u) {
        float smallest = simd_min(lane < 8u ? minima[lane] : 3e38f);
        if (lane == 0u && smallest < 1e38f) {
            device atomic_uint *peak = (device atomic_uint *)spvDescriptorSet0.m_16->_m0;
            const uint bits = ~as_type<uint>(smallest);
            if (bits > atomic_load_explicit(peak, memory_order_relaxed)) atomic_fetch_max_explicit(peak, bits, memory_order_relaxed);
        }
    }
}
"""


def optimize(msl, reflection):
    head, kernel = msl.split("kernel void ", 1)
    signature, body = kernel.split("{", 1)
    if reflection["entryPoints"][0]["threadGroupSize"] == [16, 16, 1]:
        key = hashlib.sha256(body.encode()).hexdigest()
        if key == PUSH0:
            head += SIMD_HELPERS
            body = push0(body)
        if key == OCCL_FLAGS:
            signature = signature.rstrip()[:-1] + ", uint subgroup [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
            body = occl_flags(body)
        if key in (TRUST_TEX, TRUST_LINEAR, PAIR_INPUTS):
            if key == TRUST_TEX:
                # The new const pointer alias reads the frame metadata; the
                # general-purpose alias analysis cannot infer that guarantee.
                head = re.sub(r"    device (\w+\* m_3 \[\[id\(1\)\]\];)", r"    const device \1", head)
            head += SIMD_HELPERS
            if key == PAIR_INPUTS:
                body = pair_inputs(body)
            else:
                body = trust_half(body, key == TRUST_LINEAR)
    result = simplify_portable_math(head + "kernel void " + signature + "{" + body)
    return qualify_readonly(result)

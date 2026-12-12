# SPDX-License-Identifier: MIT
"""Optional M5 PRE transformations for the normal Quality shader inventory."""

import re


WIDE = '''static inline void projectWide(uint4 features, uint tid, uint2 group,
        device half *weights, threadgroup half4 *inputs,
        device const uint *initializer, device uint *scratch) {
    using namespace mpp::tensor_ops;
    inputs[tid * 2u] = as_type<half4>(features.xy);
    inputs[tid * 2u + 1u] = as_type<half4>(features.zw);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Four SIMD groups each project two contiguous rows of eight cells.
    if (tid >= 128u) return;
    const uint pair = tid >> 5u;
    auto input = tensor<threadgroup half, extents<int,32,16>, tensor_inline>(
        reinterpret_cast<threadgroup half *>(inputs + pair * 128u), extents<int,32,16>());
    auto table = tensor<device half, extents<int,32,16>, tensor_inline>(
        weights, extents<int,32,16>());
    constexpr auto desc = matmul2d_descriptor(16,16,32,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroup> op;
    auto result = op.template get_destination_cooperative_tensor<decltype(input),decltype(table),float>();
    op.run(input, table, result);
    constexpr uint stride = ROW_BYTES;
    device char *out = reinterpret_cast<device char *>(scratch) +
        (group.y * 8u + pair * 2u + 1u) * stride + (group.x * 8u + 1u) * 16u;

    // Only use packed stores for contiguous channels in the same cell.
    // Other layouts use the coordinates reported by the cooperative tensor.
    if (result.get_capacity() == 8u) {
        #pragma unroll
        for (ushort i = 0; i < 8; i += 2) {
            const auto a = result.get_multidimensional_index(i);
            const auto b = result.get_multidimensional_index(i + 1);
            const uint c = uint(a[0]), cell = uint(a[1]);
            const uint offset = (cell >> 3u) * stride + (cell & 7u) * 16u + c;
            const float2 bias(as_type<float>(initializer[256u + c]),
                              as_type<float>(initializer[256u + uint(b[0])]));
            const int2 q = int2(rint((float2(result[i], result[i+1]) + bias) * 64.0f));
            const char2 packed = char2(clamp(q, int2(-128), int2(127)));
            if ((c & 1u) == 0 && b[0] == a[0] + 1 && b[1] == a[1]) {
                *reinterpret_cast<device char2 *>(out + offset) = packed;
            } else {
                out[offset] = packed.x;
                const uint second = uint(b[1]);
                out[(second >> 3u) * stride + (second & 7u) * 16u + uint(b[0])] = packed.y;
            }
        }
        return;
    }
    #pragma unroll
    for (ushort slot = 0; slot < result.get_capacity(); ++slot) {
        if (!result.is_valid_element(slot)) continue;
        const auto pos = result.get_multidimensional_index(slot);
        const uint channel = uint(pos[0]), cell = uint(pos[1]);
        const float bias = as_type<float>(initializer[256u + channel]);
        const int q = int(rint((result[slot] + bias) * 64.0f));
        out[(cell >> 3u) * stride + (cell & 7u) * 16u + channel] = char(clamp(q, -128, 127));
    }
}

'''


def history_offsets(source):
    """The outer Catmull-Rom sample positions are exactly three texels apart."""
    taps = re.compile(r'r_history_color\.sample\(g_history_sampler, (.*?), level\(0\.0\)\)')
    lines = [line for line in source.splitlines() if line.count('r_history_color.sample(') == 9]
    if len(lines) != 1:
        raise ValueError('Unexpected history stencil')
    line, = lines
    coords = taps.findall(line)
    if len(coords) != 9:
        raise ValueError('Expected nine history taps')
    lo, mid, hi = coords[::4]
    base = re.search(rf'float2 {lo} = \((_\d+) \+ float2\(-0.5\)\) / MLSR_Optimized_Constants.tex_size;', source)
    if not base or f'float2 {hi} = ({base[1]} + float2(2.5)) / MLSR_Optimized_Constants.tex_size;' not in source:
        raise ValueError('Unexpected history span')
    aliases = dict(re.findall(r'float (_\d+) = (_\d+\.[xy]);', source))
    positions = iter(range(9))

    def offset(match):
        y, x = divmod(next(positions), 3)
        u, v = (lo, mid, hi)[x], (lo, mid, hi)[y]
        expected = u if u == v else f'float2({u}.x, {v}.y)'
        actual = re.sub(r'_\d+\b', lambda m: aliases.get(m[0], m[0]), match[1])
        if actual != expected:
            raise ValueError('Unexpected history tap order')
        uv = f'float2({mid if x == 1 else lo}.x, {mid if y == 1 else lo}.y)'
        return f'r_history_color.sample(g_history_sampler, {uv}, level(0.0), int2({3 if x == 2 else 0}, {3 if y == 2 else 0}))'

    updated = source.replace(line, taps.sub(offset, line))
    for name, value in aliases.items():
        if value.split('.')[0] in (lo, mid, hi) and len(re.findall(rf'\b{name}\b', updated)) == 1:
            updated = re.sub(rf'(?m)^ +float {name} = [^;]+;\n', '', updated)
    return re.sub(rf'(?m)^ +float2 {hi} = [^;]+;\n', '', updated) if len(
        re.findall(rf'\b{hi}\b', updated)) == 1 else updated


def depth_index(source):
    # Only the tiled Full variant has a 16x16 depth selection. Keep the
    # untiled branch and the ordered tie-breaking comparisons intact.
    if 'Fsr411PreDepthTile' not in source:
        return source
    lines = [s for s in source.splitlines() if ' = select(select(' in s and 'Fsr411PreDepthTile[' in s]
    if len(lines) != 1:
        raise ValueError('Unexpected Full depth selector')
    line, = lines
    target, expr = line.split(' = ')
    coords = re.findall(r'(_\d+), bool2\(', expr)
    first = re.search(r'select\((_\d+), ', expr)
    if not first or len(coords) != 8 or expr.count('select(') != 8:
        raise ValueError('Expected nine depth taps')
    origins = set()
    for coord in [first[1], *coords]:
        m = re.search(rf'uint2 (_\d+) = uint2\({coord} - (_\d+)\);', source)
        if not m:
            raise ValueError('Missing depth tile coordinate')
        origins.add(m[2])
        expr = expr.replace(coord + ', ', f'({m[1]}.y * 16u + {m[1]}.x), ', 1)
    origin, = origins
    index = expr.replace('bool2(', 'bool(')
    result = f'{target} = {origin} + int2(winner & 15u, winner >> 4u);'
    return source.replace(line, '            const uint winner = ' + index + '\n' + result)


def widen(source, manifest):
    lite = manifest['version'] == '4.1.2'
    key = re.fullmatch(r'fsr41[12]_(1080|2160)_di1_lm1_jm0_cs0_ae0_o1_(?:up0_pc1_v\d+|fast_pc1_ca1)', manifest['key'])
    if not key:
        raise ValueError('Unsupported shader variant for wide PRE')
    tier = int(key[1])
    stride = {1080: '15392u', 2160: '30752u'}[tier]
    if stride not in source:
        raise ValueError('Expected normal linear reversed-depth Quality cache')
    start = source.index('static float4 fsr411_mpp_pre_projection')
    end = source.index('kernel void ', start)
    source = source[:start] + WIDE.replace('ROW_BYTES', stride) + source[end:]
    source = source.replace('threadgroup half4 mppFeatures[8][64];', 'threadgroup half4 mppFeatures[512];')
    source = source.replace('    threadgroup float4 mppSums[8][32];\n', '')
    start = source.index('            const uint group = gl_LocalInvocationID.x >> 5u;', source.index('const uint2 outputOrigin'))
    end = source.index('            break;', start)
    feature = re.search(r'fsr411_mpp_pre_projection\((\w+),', source[start:end])[1]
    source = source[:start] + f'''            projectWide({feature}, gl_LocalInvocationID.x, gl_WorkGroupID.xy,
                        Fsr411Tables, mppFeatures, InitializerBuffer._m0, ScratchBuffer._m0);
''' + source[end:]
    if lite or tier == 2160:
        source = history_offsets(source)
    if lite:
        # Preserve the original chroma expression and normalize luma and
        # recurrent channels with the same half-precision operations.
        start = source.index('        half4 _752 =')
        end = source.index('        const uint fsr412Lane', start)
        features = source[start:end]
        if not all(f'(half(2.0) * half({v})) - half(1.0)' in features
                   for v in ('_719', '_729', '_711.x', '_711.y', '_711.z', '_711.w')):
            raise ValueError('Unexpected Lite feature order')
        chroma = features[features.index('half(sqrt('):features.index(', (half(2.0) * half(_711.x)')]
        source = source[:start] + f'''        half2 lum = half2(_719, _729) * 2.0h - 1.0h;
        half4 rec = half4(_711) * 2.0h - 1.0h;
        half4 _752 = half4(lum, {chroma}, rec.x);
        half4 _765 = half4(rec.yzw, 0.0h);
''' + source[end:]
    elif tier == 2160:
        source = depth_index(source)
    return source


def rg_projection(source, prepare):
    """Stage an untiled Lite PRE for a 1080-tier reduced grid only."""
    def once(text, old, new):
        if text.count(old) != 1:
            raise ValueError(f'Unexpected Lite RG shader site: {old}')
        return text.replace(old, new)

    # PRE consumes the same manual exposure as prepare_color. RG reads
    # the output tensor directly and never invokes the reprojected-color POST.
    source = once(source, '        rw_reprojected_color.write(half3(_712).xyzx, uint2(_193));\n', '')
    source = once(source, 'texture2d<half, access::write> rw_reprojected_color [[texture(7)]], ', '')
    source = once(source, 'texture2d<float> r_prepared_color [[texture(8)]], ', '')
    formula = re.search(r'float3 value = (.+);', prepare)[1]
    if 'float _220 = _217 / MLSR_Optimized_Constants.preExposure;' not in source or '15392u' not in source:
        raise ValueError('Expected 1080-tier manual exposure')
    source, count = re.subn(r'r_prepared_color\.read\((.*?), 0u\)\.xyz',
                            lambda m: formula.replace('pixel', m[1]).replace('exposure', '_220'), source)
    if count != 4 or 'r_prepared_color' in source or 'rw_reprojected_color' in source:
        raise ValueError('Unexpected Lite RG color taps')
    source = once(source, '#include <metal_stdlib>', '#include <metal_stdlib>\n#include <metal_tensor>\n'
                  '#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>')
    source = once(source, 'kernel void ', WIDE.replace('ROW_BYTES', '15392u') + 'kernel void ')
    source = once(source, '[[thread_position_in_threadgroup]])\n{',
                  '[[thread_position_in_threadgroup]], device half *Fsr411Tables [[buffer(7)]])\n'
                  '{\n    threadgroup half4 mppFeatures[512];')
    return once(source, '        const uint4 fsr412AcrossX =', '''        const uint2 origin = gl_WorkGroupID.xy * 16u;
        if (all(origin + 16u <= uint2(MLSR_Optimized_Constants.width, MLSR_Optimized_Constants.height))) {
            projectWide(fsr412Local, gl_LocalInvocationID.x, gl_WorkGroupID.xy,
                        Fsr411Tables, mppFeatures, InitializerBuffer._m0, ScratchBuffer._m0);
            break;
        }
        const uint4 fsr412AcrossX =''')

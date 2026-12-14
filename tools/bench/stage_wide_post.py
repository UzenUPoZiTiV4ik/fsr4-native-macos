#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage optional M5 Full/Lite Quality POST pipelines in a separate cache."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Unexpected POST source near {before}')
    return source.replace(before, after)


# Use the same operation shape for both models and the layout probe.
PROJECT = """
    using namespace mpp::tensor_ops;
    auto input = tensor<device int8_t, extents<int,16,16>, tensor_inline>(
        (device int8_t *)(INPUT_PTR), extents<int,16,16>());
    auto weights = tensor<device int8_t, extents<int,32,16>, tensor_inline>(
        (device int8_t *)(WEIGHT_PTR), extents<int,32,16>());
    constexpr auto desc = matmul2d_descriptor(16,32,16,false,false,false,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroup> op;
    auto result = op.template get_destination_cooperative_tensor<decltype(input),decltype(weights),int>();
    op.run(input, weights, result);
"""

PROBE = """
kernel void wide_post_layout(device int8_t *a [[buffer(0)]], device int8_t *b [[buffer(1)]],
                             device uint *layout [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
""" + PROJECT.replace('INPUT_PTR', 'a').replace('WEIGHT_PTR', 'b') + """
    for (ushort i = 0; i < 16; ++i) {
        uint tag = 0xffffffffu;
        if (result.get_capacity() == 16 && result.is_valid_element(i)) {
            const auto xy = result.get_multidimensional_index(i);
            tag = uint(xy[1]) * 32u + uint(xy[0]);
        }
        layout[lane * 16 + i] = tag;
    }
}
"""

ROUTE = """
    #pragma unroll
    for (uint slot = 0; slot < 8; slot += 4) {
        const auto coord = result.get_multidimensional_index(slot);
        const bool odd = (uint(coord[0]) & 4u) != 0;
        const uint2 pixel = 2u * origin + uint2(2u * uint(coord[1]) + (uint(coord[0]) >> 3u), uint(odd));
        int4 top(result[slot], result[slot+1], result[slot+2], result[slot+3]);
        int4 bottom(result[slot+8], result[slot+9], result[slot+10], result[slot+11]);
        int4 own = odd ? bottom : top;
        int4 other = simd_shuffle_xor(odd ? top : bottom, 1u);
"""


def full(source, pitch):
    # The dense color variant emits a single-pass branch before the general
    # fill. The 32-wide tile needs the general loop even at Quality scale.
    if 'Fsr411PostColor[_202]' in source:
        begin = source.index('        uint _142 =')
        end = source.index('        uint2 _145 =')
        source = source[:begin] + source[end:]
        begin = source.index('            uint2 _166 =')
        end = source.index('        const uint2 headStart =')
        size = 'uint2(ceil(MLSR_Optimized_Constants.inv_scale * 16.0)) + uint2(4u)'
        if 'uint2 _166 = ' + size + ';' not in source[begin:end]:
            raise ValueError('Unexpected dense tile extent')
        loop = source[source.index('                #pragma clang loop', begin):end]
        loop = loop.removesuffix('            }\n        }\n')
        loop = ''.join(line[4:] for line in loop.splitlines(True))
        loop = loop.replace('_202', '_164').replace('_208', '_170').replace('_210', '_172')
        loop = once(loop, '< _166)', '< (' + size + '))')
        source = source[:begin] + loop + '        }\n' + source[end:]
        # The additional branch shifts generated IDs in the epilogue by 34.
        start = source.index('        float _379 =')
        source = source[:start] + re.sub(r'\b_(\d+)\b',
            lambda m: '_' + str(int(m[1])-34) if int(m[1]) >= 270 else m[0], source[start:])
    offset = re.search(r'const uint offset = \((\d+u) \+ headStart.y \* (\d+u) \+ headStart.x \* 16u\)', source)
    if not offset or offset[2] != pitch:
        raise ValueError('Unknown Full POST tensor layout')
    source = once(source, '    threadgroup uint fsr411PostMppResult[64 * 32];', '')
    source = once(source, 'float3, 400', 'float3, 512')
    source = once(source, 'gl_WorkGroupID.xy * uint2(16u)', 'gl_WorkGroupID.xy * uint2(32u,16u)')
    source = source[:source.index('        uint2 _145 =')] + source[source.index('        int2 _155 ='):]
    # Fill the larger tile with two loads per thread. Clamp the bottom
    # tensor read so every SIMD group reaches the color barrier at 1080p.
    source = source.replace('_164 < 400u', '_164 < 512u').replace('_164 % 20u', '_164 % 32u')
    source = source.replace('_164 / 20u', '_164 / 32u').replace('* 20u', '* 32u')
    source = source.replace('inv_scale * 16.0', 'inv_scale * float2(32,16)').replace('int2(20)) - int2(2)', 'int2(32,16)) - int2(2)')
    start = source.index('        const uint2 headStart =')
    tail = source[source.index('        float _345 ='):]
    if 'fsr411PostMppResult' in tail or 'Fsr411PostColor[_164]' not in source:
        raise ValueError('Unsupported Full POST epilogue or tile')
    source = source[:start] + """
    const uint2 origin = gl_WorkGroupID.xy * uint2(16,8) + uint2(0,fsr411PostSimdGroup);
    const uint rows = MLSR_Optimized_Constants.height / 2u;
    const uint offset = (BASE + min(origin.y,rows-1u)*PITCH + origin.x*16u) >> 2u;
""".replace('BASE', offset[1]).replace('PITCH', pitch)
    source += PROJECT.replace('INPUT_PTR', 'ScratchBuffer._m0 + offset').replace('WEIGHT_PTR', 'Fsr411MppWeights + 128u')
    source += """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (origin.y >= rows) break;
""" + ROUTE + """
        uint2 _240 = pixel;
        uint _236 = pixel.x, _239 = pixel.y;
        uint phase = ((pixel.x & 1u) | ((pixel.y & 1u) << 1u)) * 8u;
        int4 rec = (odd ? other : own) + int4(_114[phase],_114[phase+1],_114[phase+2],_114[phase+3]);
        int4 head = (odd ? own : other) + int4(_114[phase+4],_114[phase+5],_114[phase+6],_114[phase+7]);
        rw_recurrent_0.write(float4(half4(1.0f / (1.0f + exp(float4(rec) * -0.00048828125f)))), pixel);
        float4 _344 = float4(head) * 0.00048828125f;
""" + tail
    return once(source, '        break;\n    } while(false);', '    }\n    } while(false);')


def lite(source, pitch):
    weights = [int(x) for line in source.splitlines() if line.startswith('constant ') and '_1099F =' in line
               for row in re.findall(r'float4\(([-0-9, ]+)\)', line) for x in row.split(',')]
    if len(weights) != 512 or not all(-128 <= v <= 127 for v in weights):
        raise ValueError('Expected 32 by 16 signed Lite POST weights')
    for expected in (f'_1244.y * {pitch} + _1244.x * 16u', '_2708 = int4(-114, -154, -399, -147)',
                     '_2839 = int4(119, -300, -154, -92)', '_2711 = _2705 + 64u', '_2842 = _2705;',
                     'int2(0), int2(1, 0), int2(0, 1), int2(1)'):
        if expected not in source:
            raise ValueError(f'Unexpected Lite POST layout near {expected}')
    table = bytes(weights[o*16+i] & 255 for i in range(16) for o in range(32))
    source = once(source, '#include <metal_stdlib>', '#include <metal_stdlib>\n#include <metal_tensor>\n'
                  '#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>')
    source = once(source, '[[thread_position_in_threadgroup]])', '[[thread_position_in_threadgroup]], '
                  'uint sg [[simdgroup_index_in_threadgroup]], const device uchar *Fsr411Tables [[buffer(7)]])')
    prefix = source[:source.index('        uint _1231 =')] + source[source.index('        const int2 fsr412TileOrigin'):source.index('        if (any(_1244')]
    prefix = prefix.replace('int2(25))', 'int2(46,14))')
    prefix = re.sub(r'\b28u\b', '49u', prefix).replace('fsr412PostTile[784]', 'fsr412PostTile[833]')
    prefix = once(prefix, 'fsr412Index < 784u', 'fsr412Index < 833u')
    prefix = prefix.replace('gl_WorkGroupID.xy * uint2(32u)', 'gl_WorkGroupID.xy * uint2(64,16)')
    prefix = prefix.replace('inv_scale * 32.0', 'inv_scale * float2(64,16)').replace('int2(28));', 'int2(49,17));')
    tail = source[source.index('            float4 _2963 ='):source.index('            _1198[_2688] =')]
    tail = once(tail, '            _1197[_2688] = _3273;', '')
    for row in (1, 2):
        for col in range(3):
            tail = tail.replace(f'fsr412TapBase + {28*row+col}u', f'fsr412TapBase + {49*row+col}u')
    source = prefix + """
    const float _2683 = fsr412Exposure / MLSR_Optimized_Constants.preExposure;
    const bool _2686 = MLSR_Optimized_Constants.rcas_enabled == 0u;
    const uint y = gl_WorkGroupID.y * 8u + sg;
    if (y >= _1228.y) break;
    #pragma clang loop unroll(disable)
    for (uint block = 0; block < 2; ++block) {
        const uint2 origin = uint2(gl_WorkGroupID.x * 32u + 16u * block, y);
        const uint word = (y * PITCH + origin.x * 16u) >> 2u;
""".replace('PITCH', pitch)
    source += PROJECT.replace('INPUT_PTR', 'ScratchBuffer._m0 + word').replace('WEIGHT_PTR', 'Fsr411Tables')
    source += ROUTE + """
        const uint2 _2698 = pixel;
        int4 _2801 = (odd ? own : other) + int4(-114,-154,-399,-147);
        int4 _2932 = (odd ? other : own) + int4(119,-300,-154,-92);
        float4 recurrent = 1.0f / (1.0f + exp(-(float4(_2801) * 0.0009765625f)));
""" + tail + """
        rw_recurrent_0.write(half4(recurrent), pixel);
        rw_history_color.write(_3273.xyzx, pixel);
        rw_mlsr_output_color.write(fast::clamp(_3284,float3(0.0),float3(64000.0)).xyzx, pixel);
    }
    }
    } while(false);
}
"""
    return source, table


def gaussian(source, is_lite):
    # Cancel the center weight in the normalized sum. Keep the original
    # expressions at the negative border, where taps use unsigned positions.
    if is_lite:
        center, position = '_2999', '_2997'
        curve, cross = 'float2(_2983, _2984)', '(_3021 * _2985)'
        start, end = source.index('            uint _3001 ='), source.index('            float3 _3260 =')
        lines = source[start:end].splitlines(True)
        before, = [x for x in lines if 'float _3021 =' in x]
        after, = [x for x in lines if 'float3 _3160 =' in x]
        original = ''.join(x for x in lines if x not in (before, after))
        output = ''
    else:
        center, position = '_387', 'float2(_375, _384)'
        curve, cross = 'float2(_361, _363)', '_366'
        start, end = source.index('        float _424 ='), source.index('        float _849 =')
        lines = source[start:end].splitlines(True)
        before = ''.join(x for x in lines if x.startswith('        int2 _'))
        after = ''
        original = ''.join(x for x in lines if x.startswith('        float _'))
        output = ''.join(x for x in lines if not x.startswith(('        int2 _', '        float _')))
    ids = re.findall(r'float (_\d+) = exp\(\(-2\.26346755', original)
    if len(ids) != 9:
        raise ValueError('Expected nine Gaussian weights')
    for name in ids:
        original = once(original, 'float ' + name + ' = exp(', name + ' = exp(')
    block = f"""        float {', '.join(ids)};
        const float2 stepXY = MLSR_Optimized_Constants.scale;
        if (all({center} >= int2(1)) && all(stepXY <= float2(1.51f))) {{
            const float2 frac = float2({center}) - {position};
            constexpr float k = -2.2634675502777099609375f * 1.4426950408889634f;
            const float2 q = (k * {curve}) * (stepXY * stepXY);
            const float xy = (k * {cross}) * (stepXY.x * stepXY.y);
            const float2 slope = (2.0f * q) * frac + xy * frac.yx;
            const float4 edge = exp2(q.xxyy + float4(-slope.x, slope.x, -slope.y, slope.y));
            const float2 skew = exp2(float2(xy, -xy));
            const float4 corner = edge.xyxy * skew.xyyx * edge.zzww;
"""
    values = 'corner.x edge.z corner.y edge.x 1.0f edge.y corner.z edge.w corner.w'.split()
    block += ''.join(f'            {key} = {value};\n' for key, value in zip(ids, values))
    block += '        } else {\n' + original + '        }\n'
    return source[:start] + before + block + after + output + source[end:]


def stage(base, output):
    manifest = json.loads((base / 'bindings.json').read_text())
    is_lite = manifest['version'] == '4.1.2'
    variant = 'up0_pc1_v5' if is_lite else 'fast_pc1_ca1'
    model = '412' if is_lite else '411'
    match = re.fullmatch(f'fsr{model}_(1080|2160)_di1_lm1_jm0_cs0_ae0_o1_{variant}', manifest['key'])
    if not match or output.exists() or 'post_wide' in manifest['kernels']:
        raise ValueError('Expected an unstaged linear Quality cache and new output directory')
    tier = int(match[1])
    pitch = '15360u' if tier == 1080 else '30720u'
    name = 'post_tile' if is_lite else 'post_mpp'
    entry = manifest['kernels'][name].copy()
    if entry['wgsize'] != [256, 1, 1]:
        raise ValueError('Unexpected POST group size')
    source = (base / (name + '.metal')).read_text()
    if is_lite:
        source, table = lite(source, pitch)
        entry['buffers'] = entry['buffers'] + [[7, 'Fsr411Tables']]
        entry['stage'] = 'post_wide'
    else:
        source = full(source, pitch)
        table = (base / entry['literal_tables']).read_bytes()
        entry['name'] = 'post_wide'
    if is_lite or tier == 2160:
        source = gaussian(source, is_lite)
    if is_lite and 'post_tile_inline' in manifest['kernels']:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from fsr412.optimization import inline_tile_color
        source = inline_tile_color(source, (base / 'prepare_color.metal').read_text(), 'post')
        entry['textures'] = [binding for binding in entry['textures'] if binding[0] != 8]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        cache = Path(tmp) / base.name
        shutil.copytree(base, cache)
        src = cache / 'post_wide.metal'
        lib = cache / 'post_wide.metallib'
        src.write_text(source + PROBE)
        subprocess.run(['xcrun', 'metal', '-std=metal4.0', '-O3', *entry.get('metal_math_flags', []),
                        '-Wno-unused-variable', '-Wno-unused-const-variable', f'-fmodules-cache-path={tmp}/modules',
                        '-c', src, '-o', src.with_suffix('.air')], check=True)
        subprocess.run(['xcrun', 'metallib', src.with_suffix('.air'), '-o', lib], check=True)
        (cache / 'post_wide.bin').write_bytes(table)
        entry.update(library=lib.name, literal_tables='post_wide.bin',
                     literal_tables_sha256=hashlib.sha256(table).hexdigest(),
                     source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                     library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest())
        manifest['kernels']['post_wide'] = entry
        (cache / 'bindings.json').write_text(json.dumps(manifest, indent=2) + '\n')
        cache.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    stage(args.baseline, args.output)

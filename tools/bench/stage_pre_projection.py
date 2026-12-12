#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage the optional Metal 4 PRE projection in a separate shader cache."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

PRE_MPP_WEIGHTS = 'pre.projection-k32.bin'
PRE_MPP_K32_HELPER = '''static float4 fsr411_mpp_pre_projection(uint4 features, uint localIndex,
                                         device half *weights,
                                         threadgroup half4 *inputs,
                                         threadgroup float4 *outputs) {
    using namespace mpp::tensor_ops;
    const uint lane = localIndex & 31u;
    const uint phase = lane & 3u;
    const uint quad = lane >> 2u;
    const uint inputOffset = quad * 8u + phase * 2u;
    inputs[inputOffset] = as_type<half4>(features.xy);
    inputs[inputOffset + 1u] = as_type<half4>(features.zw);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto input = tensor<threadgroup half, extents<int, 32, 8>, tensor_inline>(
        reinterpret_cast<threadgroup half *>(inputs), extents<int, 32, 8>());
    // The table holds all four eight-feature taps together for each output.
    auto weight = tensor<device half, extents<int, 32, 16>, tensor_inline>(weights, extents<int, 32, 16>());
    auto results = tensor<threadgroup float, extents<int, 16, 8>, tensor_inline>(
        reinterpret_cast<threadgroup float *>(outputs), extents<int, 16, 8>());
    constexpr auto descriptor = matmul2d_descriptor(8, 16, 32, false, true, false,
                                                     matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;
    op.run(input, weight, results);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return outputs[lane];
}
'''

def replace_site(source, pattern, replacement):
    revised, count = re.subn(pattern, replacement, source)
    if count != 1:
        raise ValueError(f'Expected exactly one shader site matching {pattern}, found {count}')
    return revised

def pre_mpp_weights_k32(initializer, *, lite=False):
    if len(initializer) != (27392 if lite else 131072):
        raise ValueError('Unexpected PRE initializer size')
    # Both banks are channel-major with 16 half weights per output. Interleave their rows.
    return b''.join(initializer[bank + channel * 32:bank + (channel + 1) * 32]
                    for channel in range(16) for bank in (0, 512))

def lite_projection(source):
    # Lite packs four 8-feature pixels per cell in the same two banks as
    # Full. Verify Lite's tap order and epilogue before sharing the matmul.
    scalar = source[source.index('static inline uint fsr412_quad_group'):source.index('static inline uint fsr412PreIndex')]
    taps = re.findall(r'fsr412_tap_dot\(init, ([^,]+), in([0-3])\)', scalar)
    expected = [(f'{channel} * 8u{offset}', str(phase))
                for channel in ('c0', '(c0 + 1u)', '(c0 + 2u)', '(c0 + 3u)')
                for phase, offset in enumerate(('', ' + 4u', ' + 128u', ' + 132u'))]
    if (taps != expected
            or 'init + 256u + group * 4u' not in scalar
            or 'rint((float4(s0, s1, s2, s3) + bias) * 64.0)' not in scalar
            or 'clamp(quantized, int4(-128), int4(127))' not in scalar):
        raise ValueError('Unexpected stock Lite PRE projection')
    source = replace_site(source, r'(?m)^#include <metal_stdlib>$',
                          '#include <metal_stdlib>\n#include <metal_tensor>\n'
                          '#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>')
    source = replace_site(
        source,
        r'(?m)^(kernel void [^\n]+)(\)\n\{\n)',
        PRE_MPP_K32_HELPER + r'\n\1, device half *Fsr411Tables [[buffer(7)]]\2'
        '    threadgroup half4 mppFeatures[8][64];\n'
        '    threadgroup float4 mppSums[8][32];\n')
    address = re.search(r'(?m)^        const uint2 fsr412Cell = [^\n]+;\n'
                        r'        const uint fsr412WordBase = [^\n]+;\n', source)
    if not address:
        raise ValueError('Missing Lite PRE scratch address')
    source = source[:address.start()] + source[address.end():]
    return replace_site(source, r'(?m)^        const uint4 fsr412AcrossX =', address[0] + '''        const uint2 outputOrigin = gl_WorkGroupID.xy * uint2(16u);
        if (all(outputOrigin + 16u <= uint2(MLSR_Optimized_Constants.width,
                                           MLSR_Optimized_Constants.height))) {
            const uint group = gl_LocalInvocationID.x >> 5u;
            const float4 sums = fsr411_mpp_pre_projection(fsr412Local, gl_LocalInvocationID.x,
                Fsr411Tables, mppFeatures[group], mppSums[group]);
            const float4 bias = as_type<float4>(*(device const uint4 *)(
                InitializerBuffer._m0 + 256u + fsr412Lane * 4u));
            const int4 quantized = int4(rint((sums + bias) * 64.0));
            ScratchBuffer._m0[fsr412WordBase + fsr412Lane] =
                as_type<uint>(char4(clamp(quantized, int4(-128), int4(127))));
            break;
        }
        const uint4 fsr412AcrossX =''')


def full_projection(source):
    quantizer = re.search(r'(?m)^        float4 (?P<sums>_\d+) = [^\n;]+;\n'
                          r'(?P<epilogue>        uint _\d+ = \(1024u \+ \((?P<phase>_\d+) \* 16u\)\) >> 2u;\n'
                          r'        ScratchBuffer\._m0\[[^\n]+;\n)', source)
    if not quantizer:
        raise ValueError('Missing Full PRE projection quantizer')
    phase = quantizer['phase']
    channel_byte = re.search(rf'(?m)^        uint (_\d+) = {phase} \* 4u;$', source)
    if channel_byte is None:
        raise ValueError('Missing Full PRE projection channel offset')
    epilogue = re.sub(rf'\b{quantizer["sums"]}\b', 'projected', quantizer['epilogue'])
    epilogue = replace_site(epilogue, rf'\b{channel_byte[1]}\b', f'({phase} * 4u)')
    source = replace_site(source, r'(?m)^#include <metal_stdlib>$',
                          '#include <metal_stdlib>\n#include <metal_tensor>\n'
                          '#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>')
    source = replace_site(source, r'(?m)^(kernel void fsr411_pre\([^\n]+)(\)\n\{\n)',
                          PRE_MPP_K32_HELPER + r'\n\1, device half *Fsr411Tables [[buffer(7)]]\2'
                          '    threadgroup half4 mppFeatures[8][64];\n'
                          '    threadgroup float4 mppSums[8][32];\n')
    branch = r'''        const uint2 outputOrigin = gl_WorkGroupID.xy * 16u;
        if (all(outputOrigin + 16u <= uint2(MLSR_Optimized_Constants.width,
                                           MLSR_Optimized_Constants.height))) {
            const uint group = gl_LocalInvocationID.x >> 5u;
            const float4 projected = fsr411_mpp_pre_projection(\g<features>, gl_LocalInvocationID.x,
                Fsr411Tables, mppFeatures[group], mppSums[group]);
''' + ''.join('    ' + line for line in epilogue.splitlines(keepends=True)) + '''            break;
        }
'''
    return replace_site(source, r'(?m)^(        uint4 _\d+ = '
                        r'(?:spvQuadSwap|quad_broadcast)\((?P<features>_\d+), 0u\);\n)',
                        branch + r'\1')


def metal_options(kernel, lite):
    return ['-O3'] if lite else [kernel['metal_optimization'], *kernel['metal_math_flags']]


def stage_cache(baseline, output, initializer, *, wide=False, rg=False):
    manifest = json.loads((baseline / 'bindings.json').read_text())
    lite = manifest['version'] == '4.1.2'
    if lite:
        if manifest['lossy'] or not manifest['prepared_color'] or manifest.get('ultra_performance'):
            raise ValueError('Expected a prepared normal Lite shader cache')
        if hashlib.sha256(initializer).hexdigest() != manifest['initializer_sha256']:
            raise ValueError('Lite initializer does not match the shader cache')
    elif (manifest['version'] != '4.1.1' or manifest['profile'] != 'exact-fast'
          or manifest.get('ultra_performance') or manifest.get('temporal_quality')):
        raise ValueError('Expected a normal Full Exact Fast shader cache')
    elif initializer != (Path(__file__).resolve().parents[2] / 'third_party/fsr411/initializers.bin').read_bytes():
        raise ValueError('Expected the normal Full initializer from this checkout')
    stage = 'pre_tile' if lite else 'pre'
    kernel = manifest['kernels'][stage]
    if (kernel['wgsize'] != [256, 1, 1] or (lite and kernel.get('tile_side') != 16)
            or 'literal_tables' in kernel or any(index == 7 for index, _ in kernel['buffers'])):
        raise ValueError('Unexpected PRE geometry or binding layout')
    transform = lite_projection if lite else full_projection
    source = transform((baseline / f'{stage}.metal').read_text())
    if rg and not (wide and lite and manifest['key'].startswith('fsr412_1080_')):
        raise ValueError('--lite-rg requires --wide and a normal Lite 1080-tier cache')
    if wide:
        from wide_pre import widen
        source = widen(source, manifest)
        kernel['experimental_wide_pre'] = True
    weights = pre_mpp_weights_k32(initializer, lite=lite)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        cache = Path(tmp) / output.name
        shutil.copytree(baseline, cache)
        metal = cache / f'{stage}.metal'
        air = metal.with_suffix('.air')
        library = cache / kernel['library']
        metal.write_text(source)
        (cache / PRE_MPP_WEIGHTS).write_bytes(weights)
        subprocess.run(['xcrun', 'metal', '-std=metal4.0', *metal_options(kernel, lite),
                        f'-fmodules-cache-path={tmp}/modules', '-c', metal, '-o', air], check=True)
        subprocess.run(['xcrun', 'metallib', air, '-o', library], check=True)
        kernel['buffers'].append([7, 'Fsr411Tables'])
        kernel.update(literal_tables=PRE_MPP_WEIGHTS,
                      literal_tables_sha256=hashlib.sha256(weights).hexdigest(),
                      library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                      source_sha256=hashlib.sha256(metal.read_bytes()).hexdigest(),
                      experimental_pre_tensor_projection=True)
        # Rebuild the optional inline pair when its PRE source changes.
        if wide and lite and 'pre_tile_inline' in manifest['kernels']:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from fsr412.compile_fsr412 import register_inline_tiles
            register_inline_tiles(manifest['kernels'], cache)
        if rg:
            from wide_pre import rg_projection
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from fsr412.compile_fsr412 import reflect_bindings
            pre = manifest['kernels']['pre']
            if pre['wgsize'] != [256, 1, 1] or 'literal_tables' in pre:
                raise ValueError('Unexpected untiled Lite PRE')
            text = rg_projection((cache / 'pre.metal').read_text(), (cache / 'prepare_color.metal').read_text())
            buffers, textures, samplers = reflect_bindings(text, pre['entry'])
            if buffers != pre['buffers'] + [[7, 'Fsr411Tables']] or textures != pre['textures'][:7]:
                raise ValueError('Unexpected RG bindings')
            src = cache / 'pre_rg.metal'
            lib = cache / 'pre_rg.metallib'
            src.write_text(text)
            subprocess.run(['xcrun', 'metal', '-std=metal4.0', '-O3', f'-fmodules-cache-path={tmp}/modules',
                            '-c', src, '-o', src.with_suffix('.air')], check=True)
            subprocess.run(['xcrun', 'metallib', src.with_suffix('.air'), '-o', lib], check=True)
            manifest['kernels']['pre_rg'] = dict(
                pre, stage='pre_rg', library=lib.name, buffers=buffers, textures=textures, samplers=samplers,
                experimental_pre_tensor_projection=True, literal_tables=PRE_MPP_WEIGHTS,
                literal_tables_sha256=kernel['literal_tables_sha256'],
                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest())
        (cache / 'bindings.json').write_text(json.dumps(manifest, indent=2) + '\n')
        cache.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('initializer', type=Path)
    parser.add_argument('--wide', action='store_true', help='Project 16 cells per SIMD group on M5')
    parser.add_argument('--lite-rg', action='store_true', help='Also stage untiled reduced-grid Lite PRE')
    args = parser.parse_args()
    stage_cache(args.baseline.resolve(), args.output.resolve(), args.initializer.read_bytes(), wide=args.wide, rg=args.lite_rg)

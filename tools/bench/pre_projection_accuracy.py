#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare Full PRE projection arithmetic on shared FP16 inputs and an exact CPU oracle."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import struct
import subprocess

from stage_pre_projection import PRE_MPP_K32_HELPER, PRE_MPP_WEIGHTS, metal_options, pre_mpp_weights_k32


ROOT = Path(__file__).resolve().parents[2]
ENTRY = 'kernel void pre_projection_accuracy'


def full_scalar_projection(scalar):
    if 'uint _147 = gl_LocalInvocationID.x & 3u;' not in scalar:
        raise ValueError('Unexpected scalar phase mapping')
    start = scalar.index('        uint _1018 = _147 * 128u;')
    end = scalar.index('        uint _2269 = (1024u + (_147 * 16u)) >> 2u;', start)
    arithmetic = scalar[start:end].replace('InitializerBuffer._m0', 'weights')
    if 'float4 _2266 =' not in arithmetic or arithmetic.count('weights[') != 128:
        raise ValueError('Unexpected scalar projection')
    return f"""#include <metal_stdlib>
using namespace metal;
{ENTRY}(device const uint4 *features [[buffer(0)]],
        device const uint *weights [[buffer(1)]],
        device float4 *output [[buffer(2)]],
        uint tid [[thread_position_in_grid]]) {{
    const uint _147 = tid & 3u;
    const uint quad = tid & ~3u;
    const uint4 _982 = features[quad];
    const uint4 _994 = features[quad + 1u];
    const uint4 _1006 = features[quad + 2u];
    const uint4 _1017 = features[quad + 3u];
{arithmetic}
    output[tid] = _2266;
}}
"""


def lite_scalar_projection(scalar):
    start = scalar.index('static inline float fsr412_tap_dot')
    epilogue = scalar.index('    const float4 bias =', start)
    helper = scalar[start:epilogue].replace('static inline uint fsr412_quad_group',
                                           'static inline float4 fsr412_quad_group')
    return f"""#include <metal_stdlib>
using namespace metal;
{helper}    return float4(s0, s1, s2, s3);
}}

{ENTRY}(device const uint4 *features [[buffer(0)]],
        device const uint *weights [[buffer(1)]],
        device float4 *output [[buffer(2)]],
        uint tid [[thread_position_in_grid]]) {{
    const uint quad = tid & ~3u;
    output[tid] = fsr412_quad_group(weights, tid & 3u,
        features[quad], features[quad + 1u], features[quad + 2u], features[quad + 3u]);
}}
"""


def projection_sources(scalar, tensor, lite):
    if PRE_MPP_K32_HELPER not in tensor:
        raise ValueError('Expected the staged K32 tensor helper')
    scalar_source = lite_scalar_projection(scalar) if lite else full_scalar_projection(scalar)
    tensor_source = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
{PRE_MPP_K32_HELPER}
{ENTRY}(device const uint4 *features [[buffer(0)]],
        device half *weights [[buffer(1)]],
        device float4 *output [[buffer(2)]],
        uint tid [[thread_position_in_grid]],
        uint localIndex [[thread_index_in_threadgroup]]) {{
    threadgroup half4 inputs[64];
    threadgroup float4 outputs[32];
    output[tid] = fsr411_mpp_pre_projection(features[tid], localIndex, weights, inputs, outputs);
}}
"""
    return scalar_source, tensor_source


def half_units(bits):
    """Return a finite half as an integer multiple of 2**-24."""
    exponent = (bits >> 10) & 31
    fraction = bits & 1023
    if exponent == 31:
        raise ValueError('Non-finite FP16 operand')
    magnitude = ((1024 + fraction) << (exponent - 1)) if exponent else fraction
    return -magnitude if bits & 0x8000 else magnitude


def exact_dots(row, weights):
    units = [half_units(bits) for bits in row]
    return [Fraction(sum(x * w for x, w in zip(units, channel, strict=True)), 1 << 48)
            for channel in weights]


def fixtures(raw_weights):
    rng = random.Random(411)
    basis = [tuple(0x3c00 if i == tap else 0 for i in range(32)) for tap in range(32)]
    mixed = []
    small = []
    for _ in range(2048):
        patch = [value for _ in range(4) for value in (
            rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 1),
            *(rng.uniform(-1, 1) for _ in range(4)), 0.0)]
        mixed.append(struct.unpack('<32H', struct.pack('<32e', *patch)))
        small.append(struct.unpack('<32H', struct.pack('<32e', *(x * 2**-10 for x in patch))))
    # Two products cancel exactly in filter zero. Cycle through tap pairs.
    cancellation = []
    pairs = [(left, right) for left in range(32) for right in range(left + 1, 32)
             if raw_weights[0][left] & 0x7fff and raw_weights[0][right] & 0x7fff]
    if not pairs:
        raise ValueError('Filter zero needs at least two nonzero weights')
    for left, right in (pairs * 8)[:256]:
        row = [0] * 32
        row[left] = raw_weights[0][right]
        row[right] = raw_weights[0][left] ^ 0x8000
        cancellation.append(tuple(row))
    if len(cancellation) % 8:
        raise ValueError('Incomplete cancellation group')
    return [('basis', basis), ('synthetic PRE-like', mixed), ('small operands', small),
            ('exact cancellation (filter 0)', cancellation)]


def error_metrics(errors):
    return {'exact': errors.count(0),
            'mean_abs': math.fsum(errors) / len(errors),
            'rmse': math.sqrt(math.fsum(float(error) ** 2 for error in errors) / len(errors)),
            'max_abs': float(max(errors))}


def score(groups, weights, scalar, tensor):
    report = []
    offset = 0
    for name, rows in groups:
        errors = [[], []]
        for row in rows:
            expected = exact_dots(row, weights)
            for channel in (range(1) if name.startswith('exact cancellation') else range(16)):
                reference = expected[channel]
                for path, values in enumerate((scalar, tensor)):
                    value = values[offset + channel]
                    if not math.isfinite(value):
                        raise ValueError(f'Non-finite {("scalar", "tensor")[path]} result in {name}, filter {channel}')
                    errors[path].append(abs(Fraction(value) - reference))
            offset += 16
        scalar_errors, tensor_errors = errors
        if name == 'basis' and (any(scalar_errors) or any(tensor_errors)):
            raise ValueError('Basis weights did not reproduce exactly. Check the raw outputs for routing or FP16 flushing.')
        report.append({'fixture': name, 'sums': len(scalar_errors),
                       'scalar': error_metrics(scalar_errors), 'tensor': error_metrics(tensor_errors),
                       'scalar_closer': sum(a < b for a, b in zip(scalar_errors, tensor_errors, strict=True)),
                       'tensor_closer': sum(b < a for a, b in zip(scalar_errors, tensor_errors, strict=True)),
                       'tied': sum(a == b for a, b in zip(scalar_errors, tensor_errors, strict=True))})
    return report


def build(out, sources, kernels, lite):
    libraries = []
    for name, source, kernel, language in zip(
            ('scalar', 'tensor'), sources, kernels, ('macos-metal2.3', 'metal4.0'), strict=True):
        shader = out / f'{name}.metal'
        air = shader.with_suffix('.air')
        library = shader.with_suffix('.metallib')
        shader.write_text(source)
        subprocess.run(['xcrun', 'metal', f'-std={language}', *metal_options(kernel, lite),
                        f'-fmodules-cache-path={out / "module-cache"}',
                        '-c', shader, '-o', air], check=True)
        subprocess.run(['xcrun', 'metallib', air, '-o', library], check=True)
        libraries.append(library)
    executable = out / 'run_projection_accuracy'
    subprocess.run(['xcrun', 'clang++', '-O2', '-fobjc-arc', '-framework', 'Metal', '-framework', 'Foundation',
                    Path(__file__).with_suffix('.mm'), '-o', executable], check=True)
    return executable, libraries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path, help='stock shader cache directory')
    parser.add_argument('candidate', type=Path, help='shader cache staged by stage_pre_projection.py')
    parser.add_argument('initializer', type=Path, help='normal Full or Lite model initializer')
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    directories = (args.baseline, args.candidate)
    manifests = [json.loads((directory / 'bindings.json').read_text()) for directory in directories]
    if manifests[0]['version'] != manifests[1]['version']:
        raise ValueError('Both shader caches must use the same model')
    lite = manifests[0]['version'] == '4.1.2'
    stage = 'pre_tile' if lite else 'pre'
    sources = projection_sources(*[(directory / f'{stage}.metal').read_text() for directory in directories], lite)
    initializer = args.initializer.read_bytes()
    tensor_weights = (args.candidate / PRE_MPP_WEIGHTS).read_bytes()
    if tensor_weights != pre_mpp_weights_k32(initializer, lite=lite):
        raise ValueError('The scalar and tensor weight bits differ')
    raw_weights = list(struct.iter_unpack('<32H', tensor_weights))
    weights = [tuple(map(half_units, row)) for row in raw_weights]
    groups = fixtures(raw_weights)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = ROOT / 'build' / f'pre-projection-accuracy-{stamp}'
    out.mkdir()
    print(f'Results directory: {out}', flush=True)
    executable, libraries = build(out, sources, [manifest['kernels'][stage] for manifest in manifests], lite)
    features = out / 'features.bin'
    features.write_bytes(b''.join(struct.pack('<32H', *row) for _, rows in groups for row in rows))
    tables = [out / f'{name}-weights.bin' for name in ('scalar', 'tensor')]
    tables[0].write_bytes(initializer[:1024])
    tables[1].write_bytes(tensor_weights)
    if args.build_only:
        return

    outputs = [out / f'{name}-output.bin' for name in ('scalar', 'tensor')]
    process = subprocess.run([executable, *libraries, features, *tables, *outputs],
                             stdout=subprocess.PIPE, text=True)
    if process.returncode:
        raise SystemExit(process.returncode)
    arrays = [struct.unpack(f'<{features.stat().st_size // 4}f', path.read_bytes()) for path in outputs]
    report = score(groups, weights, *arrays)
    gpu = process.stdout.strip()
    model = 'Lite 4.1.2' if lite else 'Full 4.1.1'
    (out / 'report.json').write_text(json.dumps({'gpu': gpu, 'model': model, 'fixtures': report}, indent=2) + '\n')
    print(f'Model: {model}')
    print(f'GPU: {gpu}')
    print('| Fixture | Sums | Scalar closer | Tensor closer | Tied | Scalar MAE | Tensor MAE | Scalar max | Tensor max |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for row in report:
        scalar, tensor = row['scalar'], row['tensor']
        print(f"| {row['fixture']} | {row['sums']} | {row['scalar_closer']} | {row['tensor_closer']} | "
              f"{row['tied']} | {scalar['mean_abs']:.6g} | {tensor['mean_abs']:.6g} | "
              f"{scalar['max_abs']:.6g} | {tensor['max_abs']:.6g} |")


if __name__ == '__main__':
    main()

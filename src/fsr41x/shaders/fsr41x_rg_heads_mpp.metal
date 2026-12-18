// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct RgHeadsConstants {
    uint gridWidth;
    uint gridHeight;
    uint scratchBaseByte;
    uint scratchRowBytes;
};

struct MppHeadsTable {
    int8_t weights[16][32];
    int4 biases[8];
    float scaleLog2E;
    uint pad[3];
};

static_assert(sizeof(MppHeadsTable) == 656, "Packed CT2D table ABI");

kernel void fsr41x_rg_heads_mpp(
    constant RgHeadsConstants &c [[buffer(0)]],
    device const MppHeadsTable &table [[buffer(1)]],
    device const int8_t *scratch [[buffer(2)]],
    texture2d<float, access::write> rw_recurrent [[texture(0)]],
    texture2d<float, access::write> rw_heads [[texture(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simdGroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int4 accumulators[8][64];
    const uint2 row = group * 8u + uint2(0u, simdGroup);
    if (row.y >= c.gridHeight) return;
    const uint x = row.x + ((lane & 15u) >> 1u);
    const uint phase = (lane & 1u) | ((lane >> 4u) << 1u);
    const uint2 pixel = uint2(x, row.y) * 2u + uint2(phase & 1u, phase >> 1u);
    device const int8_t *inputRow = scratch + c.scratchBaseByte + row.y * c.scratchRowBytes + row.x * 16u;

    int4 rec;
    int4 heads;
    const uint quartet = phase * 2u;
    if (row.x + 8u <= c.gridWidth) {
        // Each SIMD group owns one row of eight cells and its result slice.
        auto input = tensor<device int8_t, extents<int, 16, 8>, tensor_inline>(
            const_cast<device int8_t *>(inputRow), extents<int, 16, 8>());
        auto weights = tensor<device int8_t, extents<int, 32, 16>, tensor_inline>(
            const_cast<device int8_t *>(&table.weights[0][0]), extents<int, 32, 16>());
        auto result = tensor<threadgroup int, extents<int, 32, 8>, tensor_inline>(
            reinterpret_cast<threadgroup int *>(accumulators[simdGroup]), extents<int, 32, 8>());
        constexpr auto descriptor = matmul2d_descriptor(
            8, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<descriptor, execution_simdgroup> projection;
        projection.run(input, weights, result);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint index = (x - row.x) * 8u + quartet;
        rec = accumulators[simdGroup][index];
        heads = accumulators[simdGroup][index + 1u];
    } else {
        // Preserve a complete read window for the matrix operation. The
        // remaining cells in the right-edge tile use the same integer dots.
        if (x >= c.gridWidth) return;
        device const int8_t *input = inputRow + (x - row.x) * 16u;
        rec = int4(0);
        heads = int4(0);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 16; ++k) {
            const auto w = reinterpret_cast<device const char4 *>(&table.weights[k][0]);
            rec += int(input[k]) * int4(w[quartet]);
            heads += int(input[k]) * int4(w[quartet + 1u]);
        }
    }
    const float4 biasedRec = float4(rec + table.biases[quartet]);
    const float4 biasedHeads = float4(heads + table.biases[quartet + 1u]);
    rw_recurrent.write(1.0f / (1.0f + exp2(biasedRec * -table.scaleLog2E)), pixel);
    rw_heads.write(biasedHeads * table.scaleLog2E, pixel);
}

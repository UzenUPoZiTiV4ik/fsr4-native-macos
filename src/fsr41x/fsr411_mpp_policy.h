// SPDX-License-Identifier: MIT
// Exact-safe M5 kernel upgrades for established cache dispatch contracts.
#pragma once
#include "fsr411_model.h"
#include <cstring>

namespace fsr411 {
// Each lane emits two pixels. Adjacent lanes supply the other half of
// each eight-channel result. Verify all 512 coordinates, including coverage.
inline bool wide_post_layout(const u32 *layout) {
    bool seen[64] = {};
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned slot = 0; slot < 8; slot += 4) {
            u32 tag = layout[lane * 16 + slot];
            u32 cell = tag / 32, feature = tag % 32;
            if (cell >= 16 || feature >= 16 || (feature & 3)) return false;
            u32 odd = (feature >> 2) & 1;
            u32 phase = (feature >> 3) + 2 * odd;
            if (seen[cell * 4 + phase]) return false;
            seen[cell * 4 + phase] = true;
            for (unsigned j = 0; j < 4; ++j) {
                u32 i = slot + j + 8 * odd;
                u32 first = cell * 32 + phase * 8 + j;
                if (layout[(lane ^ odd) * 16 + i] != first ||
                    layout[(lane ^ odd ^ 1) * 16 + i] != first + 4) return false;
            }
        }
    }
    return true;
}

inline bool wide_post_fits(u32 rw, u32 rh, u32 width, u32 height, bool lite) {
    // The staged kernels read complete 16-cell rows. Bottom groups mask
    // excess rows after every lane has reached the color tile barrier.
    auto quality = [](u32 input, u32 output) {
        return input && 3ull * input <= 2ull * output && 2ull * output - 3ull * input <= 3;
    };
    return width % (lite ? 64u : 32u) == 0 && !(height & 1u) &&
           quality(rw, width) && quality(rh, height);
}

struct MppDispatch {
    const char *function;
    u32 tileX, tileY, threads;
    u32 feature; // zero means keep the original kernel and schedule
};

inline MppDispatch mpp_fast_dispatch(const char *function, u32 x, u32 y, u32 threads, u32 features) {
    const MppDispatch original{function,x,y,threads,0};
    if (!function || !features) return original;
    struct Variant { const char *original; u32 x,y,threads; MppDispatch fast; };
    constexpr Variant variants[] = {
        {"fsr411_cnb_coop_chain_32x1",32,1,32,
            {"fsr411_cnb_coop_fast_32x2",32,2,32,kMppChainCnb32x2}},
        {"fsr411_cnb_coop_chain_32x1",32,1,32,
            {"fsr411_cnb_coop_fast_32x1",32,1,32,kMppChainCnb}},
        {"fsr411_fnb32_coop_chain_16x1",16,1,32,
            {"fsr411_fnb32_coop_fast_32x1",32,1,32,kMppChainFnb32Wide}},
        {"fsr411_fnb32_coop_chain_16x1",16,1,32,
            {"fsr411_fnb32_coop_fast_16x1",16,1,32,kMppChainFnb32}},
        {"fsr411_ct32_coop_chain_16x1",16,1,32,
            {"fsr411_ct32_coop_fast_16x1",16,1,32,kMppChainCt32}},
        {"fsr411_fnb64_16x1",16,1,128,
            {"fsr411_fnb64_coop_fast_16x1",16,1,32,kMppChainFnb64}},
        {"fsr411_ct64_16x1",16,1,128,
            {"fsr411_ct64_coop_fast_16x1",16,1,32,kMppChainCt64}},
        {"fsr411_ds32",32,1,128,
            {"fsr411_ds32_coop_fast_16x1",16,1,32,kMppChainDs32}},
    };
    for (const auto &v : variants)
        if ((features & v.fast.feature) && x==v.x && y==v.y && threads==v.threads
            && !std::strcmp(function,v.original)) return v.fast;
    // Never reinterpret a legacy, custom or malformed cache's tile/threads.
    // DS16 deliberately stays on its measured faster shared-memory kernel.
    return original;
}
} // namespace fsr411

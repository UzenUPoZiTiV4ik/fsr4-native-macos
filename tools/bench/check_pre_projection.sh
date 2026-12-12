#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cd "$(dirname "$0")/../.."

candidate="$PWD/build/pre-tensor-candidate"
out=$(mktemp -d "$PWD/build/pre-tensor-review-XXXXXX")
echo "Results directory: $out"

full=fsr411_2160_di1_lm1_jm0_cs0_ae0_o1_fast_pc1_ca1
lite=fsr412_2160_di1_lm1_jm0_cs0_ae0_o1_up0_pc1_v5
python3 tools/bench/pre_projection_accuracy.py "build/$full" "$candidate/$full" \
    third_party/fsr411/initializers.bin | tee "$out/accuracy-full.log"
python3 tools/bench/pre_projection_accuracy.py "build/$lite" "$candidate/$lite" \
    build/fsr412_model/initializers-lite.bin | tee "$out/accuracy-lite.log"

make build/tests/fsr411_mpp_ab
bench=(build/tests/fsr411_mpp_ab "$PWD" --pre-tensor-cache "$candidate" --models exact-fast,lite,full-rg)
for block in 1 2 3; do
    if [[ $block == 2 ]]; then sizes=(1440 1080); else sizes=(1080 1440); fi
    for size in "${sizes[@]}"; do
        if [[ $size == 1080 ]]; then dimensions=(1280 720 1920 1080); else dimensions=(1706 960 2560 1440); fi
        "${bench[@]}" --size "${dimensions[@]}" --rounds 4 --report "$out/timing-$size-$block.json"
        sleep 5
    done
done
for size in 1080 1440; do
    if [[ $size == 1080 ]]; then dimensions=(1280 720 1920 1080); else dimensions=(1706 960 2560 1440); fi
    "${bench[@]}" --size "${dimensions[@]}" --rounds 2 --verify-every-frame --report "$out/classic-$size.json"
    "${bench[@]}" --size "${dimensions[@]}" --rounds 2 --verify-every-frame --mtl4 --report "$out/metal4-$size.json"
done
echo "Results directory: $out"

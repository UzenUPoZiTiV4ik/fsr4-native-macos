#!/bin/bash
set -eu
app="$(cd "${1:?Pass the built installer app path}" && pwd -P)"
cd "$(dirname "$0")/../../.."
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
home="$(cd "$scratch" && pwd -P)"
xcrun clang++ -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=26.0 \
    -I"$app/Contents/Resources/MFXSwitch/include" -Itools/bench -Isrc/fsr41x -Isrc/common -framework Foundation -framework Metal -framework MetalFX \
    tests/installer/mfxswitch/live_modes.mm -o "$home/check"
for size in "1280 720 1920 1080" "2304 1488 3456 2232"; do
    # Each run expects its own activity file. $size is four arguments.
    rm -rf "$home/Library"
    echo "Size: $size"
    env -i HOME="$home" CFFIXED_USER_HOME="$home" "$home/check" \
        "$app/Contents/Resources/MFXSwitch/lib/libMFXSwitch.dylib" "$home" $size
done

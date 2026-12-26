#!/bin/bash
set -eu
app="$(cd "${1:?Pass the built installer app path}" && pwd -P)"
cd "$(dirname "$0")/../../.."
python3 tests/installer/mfxswitch/ios.py "$app"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
home="$(cd "$scratch" && pwd -P)"
xcrun swiftc -swift-version 6 tools/installer/Sources/{NativeLaunch,MFXSwitch,HookActivity,NativeGames,NotProton,GameSigning}.swift \
    tests/installer/mfxswitch/main.swift -o "$home/check"
for route in plugin native; do
    env -i HOME="$home" CFFIXED_USER_HOME="$home" TEST_STEAM_ROUTE="$route" "$home/check" "$home" \
        "$app/Contents/Resources/NativeRuntime" full
done
for mode in full lite fullRG liteRG system V3 V4 BBR; do
    env -i HOME="$home" CFFIXED_USER_HOME="$home" "$home/check" "$home" \
        "$app/Contents/Resources/NativeRuntime" "$mode"
done
env -i HOME="$home" CFFIXED_USER_HOME="$home" "$home/check" "$home" \
    "$app/Contents/Resources/NativeRuntime" system --fg

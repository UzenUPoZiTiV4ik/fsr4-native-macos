"""Check the device SDK as seen through either registered Mac provider."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def query_models(scratch):
    # Exercise the same catalog on the build host without initializing Metal.
    src = Path(__file__).resolve().parents[3] / "src/live"
    exe = scratch / "catalog"
    subprocess.run(["xcrun", "clang++", "-std=c++17", "-I", src / "ios", "-I", src,
                    src / "fsr4_ios.mm", src / "ios/mfxswitch.mm",
                    "-x", "c++", "-", "-o", exe], check=True, text=True, input=r"""
#include "mfxswitch.h"
#include "fsr4_ios.h"
#include "fsr4_live.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
static const MFXSwitchAPI *api;
static int selected = -1;
extern "C" void fsr4_live_set_profile(int profile) { selected = profile; }
static int calls, invalidations, releases;
extern "C" void fsr4_invalidate_live_owner(void *, void *) { ++invalidations; }
extern "C" void fsr4_release_live_owner(void *, void *) { ++releases; }
extern "C" int fsr4_encode_live_frame_v2(const Fsr4LiveFrameV2 *v) {
    assert(fsr4_live_frame_v2_valid(v));
    assert(v->frame.rw == 640 && v->frame.uh == 720 && v->frame.reset);
    assert(v->frame.motion == &calls && v->geometry.motion.width == 672);
    assert(v->frame.mvOffX == 3 && v->geometry.motion.offsetY == 5);
    return ++calls <= 2;
}
static void check_adapter() {
    MFXSwitchFrameV1 f = {};
    f.structSize = sizeof(f);
    f.abiVersion = MFXSWITCH_ABI_V1;
    f.inputWidth = 640; f.outputHeight = 720; f.reset = 1;
    f.motion = {&calls, 672, 512, 3, 5};
    assert(api->encode(&f));
    // An opaque sentinel catches any attempt to read the mask as a Metal object.
    f.reactiveMask = {&selected, 768, 512, 7, 11};
    assert(api->encode(&f));
    assert(!api->encode(&f) && calls == 3);
    assert(f.reactiveMask.texture == &selected && f.reactiveMask.offsetX == 7 &&
           f.reactiveMask.offsetY == 11);
    f.abiVersion++;
    assert(!api->encode(&f));
    f.abiVersion--; f.structSize--;
    assert(!api->encode(&f) && !api->encode(nullptr) && calls == 3);
    api->invalidateOwner(nullptr, &f);
    api->releaseOwner(nullptr, &f);
    assert(invalidations == 1 && releases == 1);
}
int main(int argc, char **argv) {
    assert(!mfxswitch_get_api(0) && !mfxswitch_get_api(2));
    api = mfxswitch_get_api(MFXSWITCH_ABI_V1);
    assert(api && api->abiVersion == 1 && MFXSWITCH_HAS(api, encode));
    assert(MFXSWITCH_HAS(api, ignoresReactiveMask) && !api->ignoresReactiveMask());
    MFXSwitchAPI shortTable = *api;
    shortTable.structSize = offsetof(MFXSwitchAPI, ignoresReactiveMask);
    assert(!MFXSWITCH_HAS(&shortTable, ignoresReactiveMask));
    shortTable.structSize = offsetof(MFXSwitchAPI, encode);
    assert(!MFXSWITCH_HAS(&shortTable, encode));
    check_adapter();
    if (argc == 5) {
        assert(api->selectUpscalerModel(argv[1], argv[2]) && selected == atoi(argv[3]));
        assert(api->ignoresReactiveMask() == 1);
        assert(std::string(getenv("FSR4_PROFILE")) == argv[4]);
        assert(std::string(getenv("FSR4_BUILD_DIR")) == std::string(argv[1]) + "/Graphs");
        return 0;
    }
    const auto count = api->upscalerModelCount();
    assert(count == fsr4_ios_model_count() && !api->upscalerModelAt(count));
    assert(!fsr4_ios_model_at(count) && !fsr4_ios_model_at(UINT32_MAX));
    for (uint32_t i = 0; i < count; ++i) {
        auto model = fsr4_ios_model_at(i);
        auto generic = api->upscalerModelAt(i);
        assert(model && generic && generic == api->upscalerModelAt(i));
        assert(model->identifier == generic->identifier && model->name == generic->name);
        printf("%s\t%s\t%s\n", model->identifier, model->name, model->derivedFrom ? model->derivedFrom : "");
    }
}
""")
    rows = subprocess.check_output([exe], text=True).splitlines()
    return [{"id": key, "name": name, **({"derivedFrom": base} if base else {})}
            for key, name, base in (row.split("\t") for row in rows)]


def check(app, scratch):
    models = query_models(scratch)
    for suffix in ("", "ANR"):
        provider = app / "Contents/Resources" / ("MFXSwitch" + suffix)
        manifest = json.loads((provider / "manifest.json").read_text())
        sdk = manifest["ios"]
        assert sdk["api"] == "mfxswitch-v1"
        assert not {"architecture", "headers", "resources", "staticLibrary"}.intersection(sdk)
        assert manifest["api"] == sdk["api"]
        assert sdk["overrides"] == ["temporal-upscaling"]
        assert ("frame-generation" in manifest["overrides"]) == bool(suffix)
        resources = provider / "iOS/Resources"
        resources.resolve(strict=True).relative_to(app.resolve())
        assert not any(p.is_symlink() for p in resources.rglob("*"))
        root = shutil.copytree(resources, scratch / ("FSR4" + suffix))
        assert {p.name for p in root.iterdir()} == {"Graphs", "Models", "Shaders"}
        assert (root / "Graphs/runtime-msl-v1").is_file()
        assert (root / "Shaders/fsr411_model.h").is_file()
        assert (root / "Models/initializers.bin").is_file()
        assert not any(p.suffix in (".a", ".dylib") or "anr" in p.name for p in root.rglob("*"))
        profiles = {"mfx.amd.fsr.4.1.2": ("5", "int8-lite"), "mfx.amd.fsr.4.1.1": ("2", "exact-fast"),
                    "int8-lite-lossy": ("7", "int8-lite-lossy"), "lossy2": ("4", "lossy2")}
        assert [m["id"] for m in manifest["upscalerModels"]] == list(profiles)
        for identifier, profile in profiles.items():
            subprocess.run([scratch / "catalog", root, identifier, *profile], check=True)
        assert sdk["upscalerModels"] == models
        for catalog in (sdk["upscalerModels"], manifest["upscalerModels"]):
            assert [m.get("derivedFrom") for m in catalog] == [None, None, "mfx.amd.fsr.4.1.2", "mfx.amd.fsr.4.1.1"]
        archive, headers = provider / "iOS/lib/libMFXSwitch.a", provider / "iOS/include"
        assert "models" not in sdk and "models" not in manifest
        mac = (provider / "include/mfxswitch.h").read_text()
        assert "MFXSwitchFrameV1" in (headers / "mfxswitch.h").read_text()
        assert all(key not in mac for key in ("MFXSwitchFrameV1", "MFXSwitchSurface", "encode", "invalidateOwner", "releaseOwner"))
        for path in (archive, headers):
            path.resolve(strict=True).relative_to(app.resolve())
        # Link a host without any FSR-specific headers, then the original V2 client.
        subprocess.run(["xcrun", "--sdk", "iphoneos", "clang", "-target",
                        "arm64-apple-ios" + sdk["minimumOSVersion"], "-I", headers,
                        "-x", "c", "-", "-x", "none", archive, "-lc++",
                        "-framework", "Foundation", "-framework", "Metal", "-lz",
                        "-o", scratch / "generic"], text=True, check=True, input="""
#include "mfxswitch.h"
int main(int argc, char **argv) {
    const MFXSwitchAPI *api = mfxswitch_get_api(MFXSWITCH_ABI_V1);
    if (!MFXSWITCH_HAS(api, encode)) return 1;
    if (argc < 2 || !api->upscalerModelCount()) return 1;
    const MFXSwitchUpscalerModel *model = api->upscalerModelAt(0);
    if (!model || !api->selectUpscalerModel(argv[1], model->identifier)) return 1;
    if (!MFXSWITCH_HAS(api, ignoresReactiveMask) || !api->ignoresReactiveMask()) return 1;
    MFXSwitchFrameV1 f = {0};
    f.structSize = sizeof(f);
    f.abiVersion = MFXSWITCH_ABI_V1;
    f.reactiveMask = (MFXSwitchSurface){argv, 800, 600, 8, 4};
    int encoded = api->encode(&f);
    if (!encoded) api->invalidateOwner(f.device, f.owner);
    api->releaseOwner(f.device, f.owner);
    return encoded;
}
""")
        exe = scratch / "client"
        subprocess.run(["xcrun", "--sdk", "iphoneos", "clang++", "-target",
                        "arm64-apple-ios" + sdk["minimumOSVersion"], "-I", headers,
                        "-I", headers / "live", "-x", "objective-c++", "-", "-x", "none", archive,
                        "-framework", "Foundation", "-framework", "Metal", "-lz",
                        "-o", exe], text=True, check=True, input="""
#include "fsr4_ios.h"
#include "fsr4_live.h"
int main(int argc, char **argv) {
    if (argc < 2 || !fsr4_ios_model_count()) return 1;
    const auto *model = fsr4_ios_model_at(0);
    if (!model || !fsr4_ios_select_model(argv[1], model->identifier)) return 1;
    Fsr4LiveFrameV2 frame = {};
    return fsr4_encode_live_frame_v2(&frame);
}
""")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]), Path(tmp))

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
    subprocess.run(["xcrun", "clang++", "-std=c++17", "-I", src, src / "fsr4_ios.mm",
                    "-x", "c++", "-", "-o", exe], check=True, text=True, input=r"""
#include "fsr4_ios.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
static int selected = -1;
extern "C" void fsr4_live_set_profile(int profile) { selected = profile; }
int main(int argc, char **argv) {
    if (argc == 2) {
        assert(fsr4_ios_select_model(argv[1], "int8-lite") && selected == 5);
        assert(std::string(getenv("FSR4_BUILD_DIR")) == std::string(argv[1]) + "/Graphs");
        return 0;
    }
    const auto count = fsr4_ios_model_count();
    assert(!fsr4_ios_model_at(count) && !fsr4_ios_model_at(UINT32_MAX));
    for (uint32_t i = 0; i < count; ++i) {
        auto model = fsr4_ios_model_at(i);
        assert(model && model == fsr4_ios_model_at(i));
        printf("%s\t%s\n", model->identifier, model->name);
    }
}
""")
    rows = subprocess.check_output([exe], text=True).splitlines()
    return [dict(id=key, name=name) for key, name in (row.split("\t") for row in rows)]


def check(app, scratch):
    models = query_models(scratch)
    for suffix in ("", "ANR"):
        provider = app / "Contents/Resources" / ("NativeRuntime" + suffix)
        manifest = json.loads((provider / "manifest.json").read_text())
        sdk = manifest["ios"]
        assert sdk["api"] == "fsr4-live-v2" and sdk["architecture"] == "arm64"
        assert sdk["overrides"] == ["temporal-upscaling"]
        assert ("frame-generation" in manifest["overrides"]) == bool(suffix)
        assert sdk["resources"] == "iOS/Resources"
        resources = provider / sdk["resources"]
        resources.resolve(strict=True).relative_to(app.resolve())
        assert not any(p.is_symlink() for p in resources.rglob("*"))
        root = shutil.copytree(resources, scratch / ("FSR4" + suffix))
        assert {p.name for p in root.iterdir()} == {"Graphs", "Models", "Shaders"}
        assert (root / "Graphs/runtime-msl-v1").is_file()
        assert (root / "Shaders/fsr411_model.h").is_file()
        assert (root / "Models/initializers.bin").is_file()
        assert not any(p.suffix in (".a", ".dylib") or "anr" in p.name for p in root.rglob("*"))
        subprocess.run([scratch / "catalog", root], check=True)
        assert [m["id"] for m in sdk["models"]] == ["int8-lite", "exact-fast", "int8-lite-lossy", "lossy2"]
        assert sdk["models"] == models
        archive, headers = provider / sdk["staticLibrary"], provider / sdk["headers"]
        for path in (archive, headers):
            path.resolve(strict=True).relative_to(app.resolve())
        exe = scratch / "client"
        subprocess.run(["xcrun", "--sdk", "iphoneos", "clang++", "-target",
                        "arm64-apple-ios" + sdk["minimumOSVersion"], "-I", headers,
                        "-x", "objective-c++", "-", "-x", "none", archive,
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

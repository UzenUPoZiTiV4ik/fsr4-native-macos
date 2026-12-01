// SPDX-License-Identifier: MIT
// CPU-only white-box test for the runtime_path resolution cache in anr_live.mm.
// The implementation is included textually to reach the anonymous-namespace
// internals; no GPU, Metal device or model assets are involved because
// runtime_path is pure env/filesystem logic. Covers:
//   1. a positive resolved under a transient verdict (runtime being copied)
//      must be re-probed after the TTL, never frozen forever;
//   2. a stable V2 root serves every resolution with zero IO (even deleting
//      the manifest afterwards must not change the answer) and never touches
//      the per-resolution map;
//   3. changing FSR4_ANR_RUNTIME wipes the cache and negatives re-probe;
//   4. v1 root fallback/profile positives re-probe after the TTL, so a
//      profile appearing later gets picked up;
//   5. the per-resolution map stays bounded under resolution churn.
#import <Foundation/Foundation.h>
#include "../../src/anr/anr_live.mm"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

// Never exercised: the encode/present paths are outside this test, but the
// linker still needs the two externs anr_live.mm references.
extern "C" int fsr4_anr_selected_mode(void) { return 1; }
extern "C" int fsr4_anr_multiplier(void) { return 2; }

static void need(bool value, const char *why) {
    if (!value) throw std::runtime_error(why);
}

static void write_file(const std::filesystem::path &path, const char *contents) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << contents;
    need(out.good(), "test fixture write failed");
}

static std::string resolve(uint32_t width, uint32_t height) {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    return runtime_path(width, height);
}

static size_t resolutions_size() {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.runtimePath.resolutions.size();
}

static void expire_cache() {
    auto &state = live_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.runtimePath.expires = {};
}

int main() {
    @autoreleasepool {
        try {
            char tempTemplate[] = "/tmp/anr-runtime-path-XXXXXX";
            need(mkdtemp(tempTemplate) != nullptr, "temp directory failed");
            const std::filesystem::path tempRoot(tempTemplate);
            const std::filesystem::path dirA = tempRoot / "a";
            const std::filesystem::path dirB = tempRoot / "b";
            const std::filesystem::path dirC = tempRoot / "c";
            std::filesystem::create_directories(dirA);
            std::filesystem::create_directories(dirB);
            std::filesystem::create_directories(dirC);
            const char *v2Manifest = "{\"schema\":\"fsr4_anr_runtime_v2\"}";
            const char *v1Manifest = "{\"schema\":\"fsr4_anr_runtime_v1\"}";

            // 1) Runtime mid-copy: the v1-style profile landed but the root
            // manifest is not there yet. The positive profile answer is
            // transient verdict state and must not freeze forever.
            write_file(dirA / "1920x1080" / "manifest.json", v1Manifest);
            setenv("FSR4_ANR_RUNTIME", dirA.c_str(), 1);
            const std::string profileA = (dirA / "1920x1080").string();
            need(resolve(1920, 1080) == profileA, "profile should resolve while root is missing");
            write_file(dirA / "manifest.json", v2Manifest);
            need(resolve(1920, 1080) == profileA, "fresh TTL entry must serve without a re-probe");
            expire_cache();
            need(resolve(1920, 1080) == dirA.string(),
                 "transient positive must re-probe into the v2 fast path after the TTL");

            // 2) Stable V2 root: zero IO. Deleting the manifest afterwards must
            // not change anything, every resolution resolves to the base, and
            // the per-resolution map stays empty.
            std::filesystem::remove(dirA / "manifest.json");
            need(resolve(1920, 1080) == dirA.string(), "stable v2 verdict must not re-read the manifest");
            need(resolve(2560, 1440) == dirA.string(), "v2 fast path must serve every resolution from base");
            need(resolve(640, 360) == dirA.string(), "v2 fast path must serve small resolutions too");
            need(resolutions_size() == 0, "v2 fast path must bypass the per-resolution map");

            // 3) Switching the env base wipes the cache: the empty dir resolves
            // negative immediately, and the negative re-probes after the TTL.
            setenv("FSR4_ANR_RUNTIME", dirB.c_str(), 1);
            need(resolve(1920, 1080).empty(), "empty runtime dir must resolve negative");
            write_file(dirB / "manifest.json", v2Manifest);
            need(resolve(1920, 1080).empty(), "fresh negative TTL entry must serve without a re-probe");
            expire_cache();
            need(resolve(1920, 1080) == dirB.string(), "negative must re-probe after the TTL");

            // 4) v1 root: fallback to base while no profile exists, then a
            // profile appearing later gets picked up because v1 positives are
            // TTL-bound rather than permanent.
            write_file(dirC / "manifest.json", v1Manifest);
            setenv("FSR4_ANR_RUNTIME", dirC.c_str(), 1);
            need(resolve(1920, 1080) == dirC.string(), "v1 root fallback must resolve to base");
            write_file(dirC / "1920x1080" / "manifest.json", v1Manifest);
            need(resolve(1920, 1080) == dirC.string(), "fresh v1 positive must serve within the TTL");
            expire_cache();
            need(resolve(1920, 1080) == (dirC / "1920x1080").string(),
                 "v1 positive must re-probe and pick up the new profile after the TTL");
            need(resolve(3840, 2160) == dirC.string(), "v1 resolution without profile must fall back to base");

            // 5) Resolution churn keeps the map bounded.
            for (uint32_t i = 0; i < 64; ++i) {
                resolve(1000 + i, 1000);
            }
            need(resolutions_size() <= kRuntimePathMaxResolutions, "resolution map growth is unbounded");

            write_file(dirC / "manifest.json", v2Manifest);
            expire_cache();
            need(resolve(1920, 1080) == dirC.string(), "v2 upgrade in place must supersede the old v1 profile");
            unsetenv("FSR4_ANR_RUNTIME");
            need(resolve(1920, 1080).empty(), "unsetting the env must release the cached v2 verdict");
            write_file(dirC / "manifest.json", v1Manifest);
            setenv("FSR4_ANR_RUNTIME", dirC.c_str(), 1);
            need(resolve(1920, 1080) == (dirC / "1920x1080").string(), "restoring env must re-probe");

            std::filesystem::remove_all(tempRoot);
            printf("ANR runtime_path cache test passed (transient positive, stable-v2 zero IO, "
                   "env switch, negative TTL, v1 profile TTL, bounded growth)\n");
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr, "ANR runtime_path test: %s\n", error.what());
            return 1;
        }
    }
}

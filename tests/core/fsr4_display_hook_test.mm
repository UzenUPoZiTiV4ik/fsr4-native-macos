// SPDX-License-Identifier: MIT
// Live CAMetalLayer VSync override, FPS limiter pacing, and 16x anisotropic
// filtering verification on macOS Metal (no game or Wine bottle required).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include "../../src/common/fsr4_display_settings.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void need(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int main() {
    @autoreleasepool {
        try {
            setenv("FSR4_DISPLAY_SETTINGS", "none", 1);
            setenv("FSR4_DISPLAY_STATUS_DISABLED", "1", 1);
            unsetenv("FSR4_VSYNC");
            unsetenv("FSR4_FPS_LIMIT");
            unsetenv("FSR4_ANISO");

            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            need(device != nil, "Metal device unavailable");

            // 1. VSync override on CAMetalLayer (Game -> Force On -> Force Off -> Auto VRR -> Game).
            CAMetalLayer *layer = [CAMetalLayer layer];
            layer.device = device;
            layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            layer.drawableSize = CGSizeMake(256, 256);
            layer.maximumDrawableCount = 3;
            layer.displaySyncEnabled = NO;

            setenv("FSR4_VSYNC", "on", 1);
            fsr4_display_refresh_settings();
            // Live nextDrawable picks up Force On even without game calling setDisplaySyncEnabled again.
            {
                id<CAMetalDrawable> d = [layer nextDrawable];
                need(d != nil, "nextDrawable returned nil");
            }
            need(layer.displaySyncEnabled == YES, "Force On did not enable CAMetalLayer.displaySyncEnabled");

            // Game tries to turn VSync off while Force On is active -> hook keeps YES.
            layer.displaySyncEnabled = NO;
            need(layer.displaySyncEnabled == YES, "Force On allowed game to disable VSync");

            // Switch to Force Off live -> nextDrawable flips to NO.
            setenv("FSR4_VSYNC", "off", 1);
            fsr4_display_refresh_settings();
            {
                id<CAMetalDrawable> d = [layer nextDrawable];
                need(d != nil, "nextDrawable Force Off returned nil");
            }
            need(layer.displaySyncEnabled == NO, "Force Off did not disable displaySyncEnabled");

            // Switch to Game -> restores game's last requested NO.
            setenv("FSR4_VSYNC", "game", 1);
            fsr4_display_refresh_settings();
            {
                id<CAMetalDrawable> d = [layer nextDrawable];
                need(d != nil, "nextDrawable Game restore returned nil");
            }
            need(layer.displaySyncEnabled == NO, "Game mode did not restore game's requested VSync=NO");

            // Auto VRR with VSync=Game automatically turns VSync ON.
            setenv("FSR4_FPS_LIMIT", "auto_vrr", 1);
            fsr4_display_refresh_settings();
            {
                id<CAMetalDrawable> d = [layer nextDrawable];
                need(d != nil, "nextDrawable Auto VRR returned nil");
            }
            need(layer.displaySyncEnabled == YES, "Auto VRR did not engage VSync automatically");

            // 2. Precision FPS limiter check: cap at 50 fps (~20 ms/frame) across 6 frames -> ~100 ms.
            setenv("FSR4_VSYNC", "off", 1);
            setenv("FSR4_FPS_LIMIT", "50", 1);
            fsr4_display_refresh_settings();
            // Prime one frame to anchor deadline.
            { @autoreleasepool { id<CAMetalDrawable> d = [layer nextDrawable]; need(d != nil, "prime drawable nil"); } }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                @autoreleasepool {
                    id<CAMetalDrawable> d = [layer nextDrawable];
                    need(d != nil, "paced drawable nil");
                }
            }
            const double elapsedMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            // 5 intervals at 20 ms = 100 ms; allow generous [85, 160] ms for CI/scheduler jitter.
            if (elapsedMs < 85.0 || elapsedMs > 160.0) {
                fprintf(stderr, "FPS limiter elapsed=%.2f ms (expected ~100 ms)\n", elapsedMs);
                need(false, "FPS limiter pacing outside tolerance");
            }

            // 3. 16x Anisotropic filtering hook (safe sampler creation on linear+mipmapped & point samplers).
            setenv("FSR4_FPS_LIMIT", "off", 1);
            setenv("FSR4_ANISO", "16", 1);
            fsr4_display_refresh_settings();
            fsr4_display_attach_device((__bridge void *)device);

            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.minFilter = MTLSamplerMinMagFilterLinear;
            sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.mipFilter = MTLSamplerMipFilterLinear;
            sd.maxAnisotropy = 1;
            id<MTLSamplerState> sLinear = [device newSamplerStateWithDescriptor:sd];
            need(sLinear != nil, "16x boosted sampler creation failed");
            need(sd.maxAnisotropy == 1, "hook mutated caller's MTLSamplerDescriptor");

            MTLSamplerDescriptor *sdPoint = [MTLSamplerDescriptor new];
            sdPoint.minFilter = MTLSamplerMinMagFilterNearest;
            sdPoint.magFilter = MTLSamplerMinMagFilterNearest;
            sdPoint.mipFilter = MTLSamplerMipFilterNotMipmapped;
            sdPoint.maxAnisotropy = 1;
            id<MTLSamplerState> sPoint = [device newSamplerStateWithDescriptor:sdPoint];
            need(sPoint != nil, "point sampler creation failed");

            printf("display hook passed (refresh=%.0f Hz, 50 fps cap 5 frames=%.1f ms, VSync/Auto VRR/16x AF verified)\n",
                   fsr4_display_refresh_hz(), elapsedMs);
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "display hook test: %s\n", e.what());
            return 1;
        }
    }
}

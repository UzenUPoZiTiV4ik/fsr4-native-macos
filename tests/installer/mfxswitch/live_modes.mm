// Run live_modes.sh on a Mac. It covers the packaged 1080p profiles and an
// output taller than 2160, which needs the 4320 tier.
// Keep one game-facing scaler for the whole run. No reset on switch frames.
#import <MetalFX/MetalFX.h>
#include <dlfcn.h>
#include <unistd.h>
#include "bench_gpu.h"
#include "mfxswitch.h"

using namespace bench;
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            require((argc == 3 || argc == 7) && [NSHomeDirectory().stringByResolvingSymlinksInPath isEqualToString:[NSString stringWithUTF8String:argv[2]].stringByResolvingSymlinksInPath], "expected isolated home");
            NSString *dir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support/fsr4-native-macos"];
            require([NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES
                attributes:nil error:NULL], "create settings directory");
            NSString *path = [dir stringByAppendingPathComponent:@"override-mode"];
            auto selectMode = [&](NSString *mode) {
                require([mode writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:NULL], "write mode");
            };
            selectMode(@"system");
            auto handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
            require(handle, "missing hook");
            auto getAPI = (MFXSwitchGetAPI)dlsym(handle, "mfxswitch_get_api");
            require(getAPI && !getAPI(2), "version negotiation");
            auto api = getAPI(MFXSWITCH_ABI_V1);
            require(MFXSWITCH_HAS(api, selectUpscalerModel) && api->structSize == sizeof(MFXSwitchAPI), "macOS selection API");
            require(MFXSWITCH_HAS(api, ignoresReactiveMask) && !api->ignoresReactiveMask(), "system mask");
            require(api->upscalerModelCount() == 4 && !api->upscalerModelAt(4), "model catalog");
            require(!strcmp(api->upscalerModelAt(0)->identifier, "mfx.amd.fsr.4.1.2"), "first model");
            require(!strcmp(api->upscalerModelAt(1)->identifier, "mfx.amd.fsr.4.1.1") &&
                    !strcmp(api->upscalerModelAt(1)->name, "FSR 4 Full"), "Full ID and display name");
            for (unsigned i = 0; i < 2; ++i) {
                auto base = api->upscalerModelAt(i);
                auto variant = api->upscalerModelAt(i + 2);
                require(!base->derivedFrom && variant->derivedFrom &&
                        !strcmp(variant->derivedFrom, base->identifier) &&
                        strcmp(variant->identifier, base->identifier), "distinct derived model");
            }
            id<MTLDevice> dev;
            auto queue = device_queue(dev, (MTLGPUFamily)0, "Metal unavailable");
            const bool customSize = argc == 7;
            const unsigned w = customSize ? atoi(argv[3]) : 1280, h = customSize ? atoi(argv[4]) : 720;
            const unsigned outputWidth = customSize ? atoi(argv[5]) : 1920;
            const unsigned outputHeight = customSize ? atoi(argv[6]) : 1080;
            auto d = [MTLFXTemporalScalerDescriptor new];
            d.inputWidth = w; d.inputHeight = h;
            d.outputWidth = outputWidth; d.outputHeight = outputHeight;
            d.colorTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA16Float;
            d.motionTextureFormat = MTLPixelFormatRG16Float;
            d.depthTextureFormat = MTLPixelFormatR32Float;
            d.autoExposureEnabled = NO;
            auto s = [d newTemporalScalerWithDevice:dev];
            require(s != nil, "no scaler");
            auto in = inputs(dev,w,h,0x4128u,false);
            auto blank = texture(dev,d.colorTextureFormat,w,h);
            std::vector<uint64_t> black(w*h,0);
            [blank replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:black.data() bytesPerRow:w*8];
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:d.outputTextureFormat
                width:outputWidth height:outputHeight mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage = s.outputTextureUsage | MTLTextureUsageShaderRead;
            auto output = [dev newTextureWithDescriptor:td];
            auto encode = [&](id<MTLTexture> color, bool reset) {
                s.inputContentWidth = w; s.inputContentHeight = h;
                s.colorTexture = color; s.depthTexture = in.depth; s.motionTexture = in.motion;
                s.outputTexture = output; s.preExposure = 1; s.depthReversed = YES;
                s.motionVectorScaleX = 1; s.motionVectorScaleY = 1;
                s.jitterOffsetX = .125f; s.jitterOffsetY = -.125f; s.reset = reset;
                auto cb = [queue commandBuffer];
                [s encodeToCommandBuffer:cb];
                commit_timed(cb);
            };
            NSString *cache = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/fsr4-native-macos/activity-v1"];
            NSString *file = [NSFileManager.defaultManager contentsOfDirectoryAtPath:cache error:NULL].firstObject;
            require(file != nil, "no activity file");
            NSMutableDictionary *outputs = [NSMutableDictionary dictionary];
            for (NSString *mode in @[@"system", @"full", @"V4", @"lite", @"BBR", @"fullRG",
                                    @"V3", @"liteRG", @"system", @"full", @"lite", @"fullRG", @"liteRG"]) {
                selectMode(mode);
                usleep(300000);
                encode(in.color,outputs.count == 0);
                bool fsr = [mode hasPrefix:@"full"] || [mode hasPrefix:@"lite"];
                require(api->ignoresReactiveMask() == fsr, "mask usage must follow the manager");
                auto first = readback(queue,output,8,true);
                encode(in.color,true);
                auto clean = readback(queue,output,8,true);
                require(first == clean, "switch failed to reset: " + std::string(mode.UTF8String));
                NSData *record = [NSData dataWithContentsOfFile:[cache stringByAppendingPathComponent:file]];
                uint64_t fields[9] = {}; // Upscaling, Steam identity and frame generation.
                require(record.length == sizeof(fields), "unexpected activity record");
                [record getBytes:fields length:sizeof(fields)];
                require(fields[0] && fields[1], "missing activity");
                require(!fields[6] && !fields[7] && !fields[8], "unexpected frame generation activity");
                NSData *bytes = [NSData dataWithBytes:clean.data() length:clean.size()];
                if (outputs[mode]) require([outputs[mode] isEqual:bytes], "return to mode changed output");
                outputs[mode] = bytes;
                printf("%s%s: reset matched\n", mode.UTF8String, fields[3] ? " (system fallback)" : "");
                if (![mode isEqualToString:@"V3"] && ![mode isEqualToString:@"V4"] && ![mode isEqualToString:@"BBR"])
                    require(!fields[3], "unexpected system fallback");
                if (!fields[3] && ([mode isEqualToString:@"full"] || [mode isEqualToString:@"V4"])) {
                    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
                    for (unsigned i = 1; i <= 65; ++i) {
                        uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
                        uint64_t next = start + i * 20000000ULL;
                        if (next > now) usleep((useconds_t)((next-now)/1000));
                        encode(in.color,false);
                    }
                    record = [NSData dataWithContentsOfFile:[cache stringByAppendingPathComponent:file]];
                    [record getBytes:fields length:sizeof(fields)];
                    printf("Paced 50 FPS: %llu FPS, sampled GPU %.3f ms\n", fields[2], fields[4]/1e6);
                    require(fields[2] > 0, "missing rate");
                    if ([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
                        require(fields[4] > 0 && fields[4] < 1000000000, "invalid GPU timing");
                }
                encode(blank,false);
            }
            auto verify = [&](NSString *expected) {
                encode(in.color, true);
                auto pixels = readback(queue, output, 8, true);
                require([outputs[expected] isEqual:[NSData dataWithBytes:pixels.data() length:pixels.size()]],
                        "process selection disagrees with manager reference");
            };
            require(api->selectUpscalerModel(nullptr, "mfx.amd.fsr.4.1.2"), "pin Lite");
            selectMode(@"full");
            usleep(300000);
            verify(@"lite");
            require(!api->selectUpscalerModel(nullptr, "missing"), "reject invalid model");
            verify(@"lite");
            require(api->selectUpscalerModel(nullptr, "system"), "pin system");
            require(!api->ignoresReactiveMask(), "system pin preserves mask");
            verify(@"system");
            require(api->selectUpscalerModel(nullptr, nullptr), "resume manager selection");
            require(api->ignoresReactiveMask(), "follow manager mask");
            verify(@"full");
            printf("Process-only model, system and follow-manager selection passed\n");
            require(![outputs[@"full"] isEqual:outputs[@"V4"]], "Full and V4 produced identical output");
            require(![outputs[@"full"] isEqual:outputs[@"lite"]], "Full and Lite produced identical output");
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr,"%s\n",e.what());
            return 1;
        }
    }
}

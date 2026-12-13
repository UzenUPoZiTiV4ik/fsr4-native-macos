// Exercise the packaged hook with a single MetalFX scaler across a menu pause.
#import <MetalFX/MetalFX.h>
#include <dlfcn.h>
#include <unistd.h>
#include "bench_gpu.h"

using namespace bench;
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            require(argc == 2 && dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), "missing hook");
            id<MTLDevice> dev;
            auto queue = device_queue(dev, (MTLGPUFamily)0, "Metal unavailable");
            constexpr unsigned w = 1280, h = 720;
            auto d = [MTLFXTemporalScalerDescriptor new];
            d.inputWidth = w; d.inputHeight = h;
            d.outputWidth = 1920; d.outputHeight = 1080;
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
                width:1920 height:1080 mipmapped:NO];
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
            encode(in.color, false);
            const auto fresh = readback(queue,output,8,true);
            encode(blank,true);
            encode(in.color,true);
            require(readback(queue,output,8,true) == fresh, "first frame and explicit reset differ");
            encode(blank,true);
            encode(in.color,false);
            require(readback(queue,output,8,true) != fresh, "continuous frames lost history");
            encode(blank,true);
            usleep(1100000);
            encode(in.color,false);
            auto resumed = readback(queue,output,8,true);
            size_t changed = 0;
            for (size_t i = 0; i < fresh.size(); i += 8)
                changed += memcmp(&fresh[i], &resumed[i], 6) != 0;
            printf("Resumed vs clean reset: %zu of 2073600 RGB pixels differ\n", changed);
            require(!changed, "stale history after pause");
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr,"%s\n",e.what());
            return 1;
        }
    }
}

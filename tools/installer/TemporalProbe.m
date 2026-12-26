// Keep private MetalFX initialization failures isolated from the launcher.
#import "../../hook/fsr4_temporal.h"

int main(int argc, const char **argv) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (argc != 2 || !device || ![MTLFXTemporalScalerDescriptor supportsDevice:device]) return 1;
        MTLFXTemporalScalerDescriptor *d = [MTLFXTemporalScalerDescriptor new];
        d.inputWidth = 1280;
        d.inputHeight = 720;
        d.outputWidth = 1920;
        d.outputHeight = 1080;
        d.colorTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA16Float;
        d.depthTextureFormat = MTLPixelFormatR32Float;
        d.motionTextureFormat = MTLPixelFormatRG16Float;
        d.requiresSynchronousInitialization = YES;
        id scaler = !strcmp(argv[1], "system") ? [d newTemporalScalerWithDevice:device]
                                               : fsr4_temporal(@(argv[1]), device, d, nil);
        if (!scaler) return 1;
        puts(object_getClassName(scaler));
        return 0;
    }
}

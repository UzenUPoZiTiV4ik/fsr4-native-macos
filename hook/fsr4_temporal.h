#pragma once
#import <MetalFX/MetalFX.h>
#import <objc/runtime.h>
#include <string.h>

// Optional implementations observed in macOS MetalFX. Their ABI is private.
// Only the classic factory has been verified. Never substitute a Metal 4 scaler.
@interface NSObject (FSR4TemporalInit)
- (instancetype)initWithDevice:(id)device descriptor:(id)descriptor history:(id)history;
@end

static BOOL fsr4_has_tensors(id<MTLDevice> device) {
    NSInteger shape[] = {16, 16};
    MTLTensorDescriptor *tensor = [MTLTensorDescriptor new];
    tensor.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:shape];
    tensor.dataType = MTLTensorDataTypeFloat16;
    tensor.usage = MTLTensorUsageCompute;
    return [device newTensorWithDescriptor:tensor error:NULL] != nil;
}

static id<MTLFXTemporalScaler> fsr4_temporal(NSString *variant, id<MTLDevice> device,
                                             MTLFXTemporalScalerDescriptor *descriptor) {
    @try {
        if (![MTLFXTemporalScalerDescriptor supportsDevice:device]) return nil;
        if ([variant isEqualToString:@"BBR"] && !fsr4_has_tensors(device)) return nil;
        Class cls = NSClassFromString([@"_MFXTemporalScalingEffect" stringByAppendingString:variant]);
        Method init = class_getInstanceMethod(cls, @selector(initWithDevice:descriptor:history:));
        Method encode = class_getInstanceMethod(cls, @selector(encodeToCommandBuffer:));
        if (!init || !encode || strcmp(method_getTypeEncoding(init), "@40@0:8@16@24@32") ||
            strcmp(method_getTypeEncoding(encode), "v24@0:8@16")) return nil;
        MTLFXTemporalScalerDescriptor *copy = [descriptor copy];
        copy.requiresSynchronousInitialization = YES;
        id result = [[cls alloc] initWithDevice:device descriptor:copy history:nil];
        return result && object_getClass(result) == cls ? result : nil;
    } @catch (NSException *exception) {
        return nil;
    }
}

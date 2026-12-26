#pragma once
#import <MetalFX/MetalFX.h>
#import <objc/runtime.h>
#include <string.h>

// Optional implementations observed in macOS MetalFX. Their ABI is private.
// Classic and Metal 4 scalers are separate classes. Never swap one for the other.
@interface NSObject (FSR4TemporalInit)
- (instancetype)initWithDevice:(id)device descriptor:(id)descriptor history:(id)history;
- (instancetype)initWithDevice:(id)device descriptor:(id)descriptor compiler:(id)compiler history:(id)history;
@end

static Class fsr4_temporal_class(NSString *variant, BOOL metal4) {
    return NSClassFromString([metal4 ? @"_M4FXTemporalScalingEffect" : @"_MFXTemporalScalingEffect"
                              stringByAppendingString:variant]);
}

static BOOL fsr4_has_tensors(id<MTLDevice> device) {
    NSInteger shape[] = {16, 16};
    MTLTensorDescriptor *tensor = [MTLTensorDescriptor new];
    tensor.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:shape];
    tensor.dataType = MTLTensorDataTypeFloat16;
    tensor.usage = MTLTensorUsageCompute;
    return [device newTensorWithDescriptor:tensor error:NULL] != nil;
}

// Pass the game's compiler for a Metal 4 scaler and nil for a classic one.
static id fsr4_temporal(NSString *variant, id<MTLDevice> device, MTLFXTemporalScalerDescriptor *descriptor, id compiler) {
    @try {
        if (![MTLFXTemporalScalerDescriptor supportsDevice:device]) return nil;
        if ([variant isEqualToString:@"BBR"] && !fsr4_has_tensors(device)) return nil;
        const BOOL metal4 = compiler != nil;
        Class cls = fsr4_temporal_class(variant, metal4);
        Method init = class_getInstanceMethod(cls, metal4 ? @selector(initWithDevice:descriptor:compiler:history:)
                                                          : @selector(initWithDevice:descriptor:history:));
        Method encode = class_getInstanceMethod(cls, @selector(encodeToCommandBuffer:));
        if (!init || !encode || strcmp(method_getTypeEncoding(init), metal4 ? "@48@0:8@16@24@32@40" : "@40@0:8@16@24@32") ||
            strcmp(method_getTypeEncoding(encode), "v24@0:8@16")) return nil;
        MTLFXTemporalScalerDescriptor *copy = [descriptor copy];
        copy.requiresSynchronousInitialization = YES;
        id result = metal4 ? [[cls alloc] initWithDevice:device descriptor:copy compiler:compiler history:nil]
                           : [[cls alloc] initWithDevice:device descriptor:copy history:nil];
        return result && object_getClass(result) == cls ? result : nil;
    } @catch (NSException *exception) {
        return nil;
    }
}

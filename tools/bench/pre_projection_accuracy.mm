// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static void require(bool condition, NSString *message) {
    if (!condition) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static NSData *readFile(const char *path) {
    NSData *data = [NSData dataWithContentsOfFile:@(path)];
    require(data != nil, [NSString stringWithFormat:@"Could not read %s", path]);
    return data;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        require(argc == 8, @"Expected scalar/tensor libraries, features, scalar/tensor weights and scalar/tensor outputs");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, @"Metal GPU is unavailable");
        NSData *features = readFile(argv[3]);
        // One SIMD group consumes eight records of 32 halves and emits eight records of 16 floats.
        const NSUInteger bytesPerGroup = 512;
        require(features.length != 0 && features.length % bytesPerGroup == 0, @"Incomplete feature group");
        id<MTLBuffer> input = [device newBufferWithBytes:features.bytes length:features.length
                                                options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(input != nil && queue != nil, @"Could not allocate GPU inputs or queue");
        id<MTLCommandBuffer> command = [queue commandBuffer];
        require(command != nil, @"Could not allocate command buffer");
        NSMutableArray<id<MTLBuffer>> *outputs = [NSMutableArray arrayWithCapacity:2];
        for (int path = 0; path < 2; ++path) {
            NSError *error = nil;
            NSURL *url = [NSURL fileURLWithPath:@(argv[1 + path])];
            id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
            require(library != nil, [NSString stringWithFormat:@"Could not load %@: %@", url, error]);
            id<MTLFunction> function = [library newFunctionWithName:@"pre_projection_accuracy"];
            require(function != nil, @"Projection kernel entry point missing");
            id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            require(pipeline != nil, [NSString stringWithFormat:@"Could not create pipeline: %@", error]);
            require(pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 32,
                    @"Projection probe requires a 32-thread SIMD group");

            NSData *table = readFile(argv[4 + path]);
            require(table.length == 1024, @"Unexpected projection weight table size");
            id<MTLBuffer> weights = [device newBufferWithBytes:table.bytes length:table.length
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> output = [device newBufferWithLength:features.length options:MTLResourceStorageModeShared];
            require(weights != nil && output != nil, @"Could not allocate projection buffers");
            [outputs addObject:output];

            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            require(encoder != nil, @"Could not create compute encoder");
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:input offset:0 atIndex:0];
            [encoder setBuffer:weights offset:0 atIndex:1];
            [encoder setBuffer:output offset:0 atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(features.length / bytesPerGroup, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encoder endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        require(command.status == MTLCommandBufferStatusCompleted,
                [NSString stringWithFormat:@"Projection dispatch failed: %@", command.error]);
        for (int path = 0; path < 2; ++path) {
            NSData *data = [NSData dataWithBytes:outputs[path].contents length:features.length];
            require([data writeToFile:@(argv[6 + path]) atomically:YES], @"Could not write raw projection results");
        }
        printf("%s\n", device.name.UTF8String);
    }
}

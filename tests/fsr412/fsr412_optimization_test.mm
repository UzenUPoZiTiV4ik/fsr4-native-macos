// SPDX-License-Identifier: MIT
// The shared float32 color cache must preserve the model across changing
// exposure, input/output sizes, subrects, resets and RCAS on both encoder APIs.
// Native optimize=0 must also match AMD's Lite shaders translated to Metal
// (Backend::Reference) bit for bit, including the Ultra Performance model.
#include "../../src/fsr41x/fsr412_runtime.h"
#include <cstdio>
#include <stdexcept>

namespace {
void require(bool value,const std::string &message) {if(!value) throw std::runtime_error(message);}
id<MTLTexture> texture(id<MTLDevice> device,MTLPixelFormat format,unsigned w,unsigned h) {
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode=MTLStorageModeShared; d.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    auto result=[device newTextureWithDescriptor:d]; require(result!=nil,"texture allocation failed"); return result;
}
fsr412::Frame frame(id<MTLDevice> device,unsigned index,bool ae,
                    unsigned renderWidth = 0, unsigned renderHeight = 0) {
    fsr412::Frame f; auto &in=f.input;
    in.rw=(ae?137u:61u)+(index%3)*2u; in.rh=ae?83u:39u;
    in.uw=(ae?257u:127u)+(index>=4?2u:0u); in.uh=ae?161u:79u;
    if (renderWidth) {
        in.rw = renderWidth;
        in.rh = renderHeight;
        in.uw = 128;
        in.uh = 80;
    }
    in.geometry.color={in.rw+5,in.rh+3,3,2};in.geometry.depth=in.geometry.color;
    const unsigned mw=ae?in.uw:in.rw,mh=ae?in.uh:in.rh;
    in.geometry.motion={mw+5,mh+3,3,2};in.geometry.output={in.uw+5,in.uh+3,3,2};
    in.jitterX=float(int(index%4)-2)/8.f;in.jitterY=float(int(index%3)-1)/6.f;
    in.mvScaleX=-1;in.mvScaleY=1;in.depthReversed=ae;in.jitteredMV=ae;in.outputResMV=ae;
    in.autoExposure=ae;in.hasExposureTexture=1;in.reset=index==0 || index==3;
    in.preExposure=index>=3?.625f:1.25f;
    if (renderWidth && in.rw == in.uw && in.rh == in.uh) {
        // Native AA also exercises a true in-place destination without subrect copies.
        in.geometry.color = in.geometry.output = {in.rw, in.rh, 0, 0};
    }
    auto g=in.geometry;
    f.color=texture(device,MTLPixelFormatRGBA16Float,g.color.width,g.color.height);
    f.depth=texture(device,MTLPixelFormatR32Float,g.depth.width,g.depth.height);
    f.motion=texture(device,MTLPixelFormatRG16Float,g.motion.width,g.motion.height);
    f.output=texture(device,MTLPixelFormatRGBA16Float,g.output.width,g.output.height);
    f.exposure=texture(device,MTLPixelFormatR32Float,1,1);
    std::vector<_Float16> c(size_t(g.color.width)*g.color.height*4,(_Float16)7.f);
    std::vector<float> d(size_t(g.depth.width)*g.depth.height,1.f);
    for(unsigned y=0;y<in.rh;++y) for(unsigned x=0;x<in.rw;++x) {
        const auto i=(size_t(y+g.color.offsetY)*g.color.width+x+g.color.offsetX)*4;
        c[i]=(_Float16)(in.preExposure*(.015f+float((x+index)%23)/17.f));
        c[i+1]=(_Float16)(in.preExposure*(.025f+float((y+index)%19)/7.f));
        c[i+2]=(_Float16)(in.preExposure*(.012f+float((x+y+index)%17)/13.f));c[i+3]=1;
        d[size_t(y+2)*g.depth.width+x+3]=.1f+float((x+y)%17)/21.f;
    }
    std::vector<_Float16> m(size_t(g.motion.width)*g.motion.height*2,(_Float16)0);
    for(unsigned y=0;y<mh;++y) for(unsigned x=0;x<mw;++x) {
        const auto i=(size_t(y+2)*g.motion.width+x+3)*2;
        m[i]=(_Float16)(-.25f+float((x+index)%7)/32.f);m[i+1]=(_Float16).125f;
    }
    [f.color replaceRegion:MTLRegionMake2D(0,0,g.color.width,g.color.height) mipmapLevel:0 withBytes:c.data() bytesPerRow:g.color.width*8];
    [f.depth replaceRegion:MTLRegionMake2D(0,0,g.depth.width,g.depth.height) mipmapLevel:0 withBytes:d.data() bytesPerRow:g.depth.width*4];
    [f.motion replaceRegion:MTLRegionMake2D(0,0,g.motion.width,g.motion.height) mipmapLevel:0 withBytes:m.data() bytesPerRow:g.motion.width*4];
    float exposure=index>=2?.375f:.75f;
    [f.exposure replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&exposure bytesPerRow:4];
    return f;
}
void compare(id<MTLTexture> a,id<MTLTexture> b,unsigned bytes,const char *name,bool exact=false) {
    require(a.width==b.width && a.height==b.height,"texture dimensions differ");
    const auto pitch=(a.width*bytes+255u)&~255u;
    auto first=[a.device newBufferWithLength:pitch*a.height options:MTLResourceStorageModeShared];
    auto second=[a.device newBufferWithLength:pitch*a.height options:MTLResourceStorageModeShared];
    auto cb=[[a.device newCommandQueue] commandBuffer];auto blit=[cb blitCommandEncoder];
    for(auto pair:{std::make_pair(a,first),std::make_pair(b,second)})
        [blit copyFromTexture:pair.first sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
            sourceSize:MTLSizeMake(a.width,a.height,1) toBuffer:pair.second destinationOffset:0
            destinationBytesPerRow:pitch destinationBytesPerImage:pitch*a.height];
    [blit endEncoding];[cb commit];[cb waitUntilCompleted];require(cb.status==MTLCommandBufferStatusCompleted,"readback failed");
    std::vector<uint8_t> x(a.width*a.height*bytes),y(x.size());
    for(size_t row=0;row<a.height;++row) {
        std::memcpy(x.data()+row*a.width*bytes,(const uint8_t *)first.contents+row*pitch,a.width*bytes);
        std::memcpy(y.data()+row*a.width*bytes,(const uint8_t *)second.contents+row*pitch,a.width*bytes);
    }
    if(bytes==8) {
        double sum=0;float maximum=0;size_t count=x.size()/2;
        for(size_t i=0;i<count;++i) {
            _Float16 a,b;std::memcpy(&a,x.data()+2*i,2);std::memcpy(&b,y.data()+2*i,2);
            require(std::isfinite(float(a)) && std::isfinite(float(b)),"nonfinite output");
            const float error=std::abs(float(a)-float(b));sum+=error;maximum=std::max(maximum,error);
        }
        if(x!=y)std::printf("  %s: max=%g mean=%g\n",name,maximum,sum/count);
        require(exact ? x==y : maximum<=.005f && sum/count<=1.e-5,std::string(name)+" differs from its FSR 4.1.2 reference");
    } else require(x==y,std::string(name)+" differs from its FSR 4.1.2 reference");
}
void encode(fsr412::Runtime &runtime,id<MTLDevice> dev,id<MTLCommandQueue> queue,
            fsr412::View &view,const fsr412::Frame &f,const fsr412::Options &o,bool metal4) {
    std::string error;
    if(metal4) {
        if(@available(macOS 26.0,*)) {
            auto q=[dev newMTL4CommandQueue];auto alloc=[dev newCommandAllocator];auto cb=[dev newCommandBuffer];
            [cb beginCommandBufferWithAllocator:alloc];
            require(runtime.encode(cb,view,f,o,error),error);
            [cb endCommandBuffer];id<MTL4CommandBuffer> list[]={cb};[q commit:list count:1];
            auto ev=[dev newSharedEvent];[q signalEvent:ev value:1];
            require([ev waitUntilSignaledValue:1 timeoutMS:20000],"Metal 4 GPU timeout");
        }
    } else {
        auto cb=[queue commandBuffer];require(runtime.encode(cb,view,f,o,error),error);
        [cb commit];[cb waitUntilCompleted];require(cb.status==MTLCommandBufferStatusCompleted,fsr412::metal_error(cb.error));
    }
}

void check_post_tiles(fsr412::Runtime &runtime, id<MTLDevice> device, id<MTLCommandQueue> queue,
                      fsr412::Backend backend, bool metal4) {
    const char *value = std::getenv("FSR4_LITE_POST_TILE");
    const std::string original = value ? value : "";
    const bool hadOverride = value != nullptr;
    for (unsigned mode = 0; mode < 3; ++mode) {
        fsr412::View plain, tiled;
        fsr412::Options options;
        options.backend = backend;
        options.profile = mode ? fsr412::Profile::Int8LiteLossy : fsr412::Profile::Int8Lite;
        options.newLook = mode == 2;
        auto a = frame(device,0,false), b = a;
        b.output = texture(device,MTLPixelFormatRGBA16Float,a.output.width,a.output.height);
        std::vector<_Float16> sentinel(a.output.width*a.output.height*4,(_Float16)-9);
        for (auto t : {a.output,b.output})
            [t replaceRegion:MTLRegionMake2D(0,0,t.width,t.height) mipmapLevel:0 withBytes:sentinel.data() bytesPerRow:t.width*8];
        for (unsigned index = 0; index < 3; ++index) {
            a.input.reset = b.input.reset = index == 0;
            a.input.jitterX = b.input.jitterX = index == 1 ? -.25f : .25f;
            a.input.jitterY = b.input.jitterY = 0.f;
            options.rcas = index == 1;
            options.sharpness = .498f;
            setenv("FSR4_LITE_POST_TILE","0",1);
            encode(runtime,device,queue,plain,a,options,metal4);
            setenv("FSR4_LITE_POST_TILE","1",1);
            encode(runtime,device,queue,tiled,b,options,metal4);
            const MTLPixelFormat expectedCache = mode ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float;
            require(plain.preparedColor.pixelFormat == expectedCache && tiled.preparedColor.pixelFormat == expectedCache,
                    "unexpected prepared color precision for Lite profile");
            if (mode && index == 1) require(tiled.skippedInference,"reuse POST was not exercised");
            std::printf("checking tiled POST mode=%u frame=%u\n",mode,index);
            compare(a.output,b.output,8,"tiled POST output",true);
            compare(plain.history,tiled.history,8,"tiled POST history",true);
            compare(plain.recurrent,tiled.recurrent,4,"tiled POST recurrent",true);
        }
    }
    if (hadOverride) setenv("FSR4_LITE_POST_TILE",original.c_str(),1);
    else unsetenv("FSR4_LITE_POST_TILE");
}

void check_direct_color(const std::string &root, id<MTLDevice> device, id<MTLCommandQueue> queue,
                        fsr412::Backend backend, bool metal4) {
    if (![device supportsFamily:MTLGPUFamilyApple10]) return;

    setenv("FSR4_LITE_PRE_TILE", "1", 1);
    setenv("FSR4_LITE_POST_TILE", "1", 1);
    fsr412::Runtime cachedRuntime(device, root, root + "/build");
    fsr412::Runtime directRuntime(device, root, root + "/build");

    for (unsigned mode = 0; mode < 4; ++mode) {
        fsr412::View cached, direct;
        fsr412::Options options;
        options.backend = backend;
        options.ultraPerformance = mode == 2;
        options.pixelFix = mode == 3;
        options.sharpness = .498f;

        for (unsigned index = 0; index < 6; ++index) {
            auto input = frame(device, index, mode == 1);
            // Leave and re-enter the tile footprint without resetting history.
            if (index == 1) input.input.jitterX = 1.25f;
            if (index == 2) {
                const float zero = 0;
                [input.exposure replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0
                                     withBytes:&zero bytesPerRow:sizeof(zero)];
            }
            auto candidate = input;
            candidate.output = texture(device, input.output.pixelFormat, input.output.width, input.output.height);
            std::vector<_Float16> sentinel(input.output.width * input.output.height * 4, (_Float16)-9);
            for (auto target : {input.output, candidate.output}) {
                [target replaceRegion:MTLRegionMake2D(0,0,target.width,target.height) mipmapLevel:0
                            withBytes:sentinel.data() bytesPerRow:target.width * 8];
            }

            options.rcas = index % 2;
            setenv("FSR4_LITE_DIRECT_COLOR", "0", 1);
            encode(cachedRuntime, device, queue, cached, input, options, metal4);
            setenv("FSR4_LITE_DIRECT_COLOR", "1", 1);
            encode(directRuntime, device, queue, direct, candidate, options, metal4);

            require(cached.preparedColor.pixelFormat == MTLPixelFormatRGBA32Float, "missing reference cache");
            require((direct.preparedColor != nil) == (index == 1), "wrong direct color fallback");
            compare(input.output, candidate.output, 8, "direct output", true);
            compare(cached.reprojected, direct.reprojected, 8, "direct PRE", true);
            compare(cached.history, direct.history, 8, "direct history", true);
            compare(cached.recurrent, direct.recurrent, 4, "direct recurrent", true);
            compare(cached.autoExposure, direct.autoExposure, 4, "direct exposure", true);
        }
    }
    std::printf("Lite direct color matches cached tiles on 24 frames, including fallback\n");
}

void check_wide_color(const std::string &root, id<MTLDevice> device, id<MTLCommandQueue> queue,
                      fsr412::Backend backend, bool metal4) {
    if (![device supportsFamily:MTLGPUFamilyApple10]) return;

    setenv("FSR4_LITE_DIRECT_COLOR", "1", 1);
    setenv("FSR4_LITE_PRE_TILE", "1", 1);
    setenv("FSR4_LITE_POST_TILE", "1", 1);
    fsr412::Runtime previous(device, root, root + "/build");
    fsr412::Runtime current(device, root, root + "/build");

    // 88x55 is exactly 11/16 on each axis. Cross each boundary separately
    // and keep both histories alive through changes of scale and jitter.
    struct Case {
        unsigned width, height;
        float jitter;
        bool small, wide, inPlace;
    };
    const Case cases[] = {
        {88, 55, 0, true, false, false},
        {89, 55, 1, false, true, false},
        {88, 56, -1, false, true, false},
        {96, 60, .5f, false, true, false},
        {106, 66, -.5f, false, true, false},
        {127, 79, 1, false, true, false},
        {128, 80, 0, false, true, false},
        {128, 80, 1.25f, false, false, false},
        {128, 80, -1, false, false, true},
        {128, 80, 1, false, true, false},
        {129, 80, 0, false, false, false},
        {128, 81, 0, false, false, false},
        {88, 55, 0, true, false, false},
    };
    for (bool autoExposure : {false, true}) {
        fsr412::View original, candidate;
        fsr412::Options options;
        options.backend = backend;
        options.sharpness = .395f;
        unsigned index = 0;
        for (const auto &test : cases) {
            auto a = frame(device, index, autoExposure, test.width, test.height);
            a.input.jitterX = test.jitter;
            a.input.jitterY = -test.jitter;
            auto b = a;
            options.rcas = !test.inPlace && index % 2;
            b.output = test.inPlace ? b.color : texture(device, a.output.pixelFormat, a.output.width, a.output.height);
            std::vector<_Float16> sentinel(a.output.width * a.output.height * 4, (_Float16)-9);
            for (auto target : {a.output, b.output}) {
                if (target == b.color) continue;
                [target replaceRegion:MTLRegionMake2D(0,0,target.width,target.height) mipmapLevel:0
                            withBytes:sentinel.data() bytesPerRow:target.width * 8];
            }

            // The wide toggle is read once per session, including for the old path.
            setenv("FSR4_LITE_WIDE_COLOR", "0", 1);
            encode(previous, device, queue, original, a, options, metal4);
            unsetenv("FSR4_LITE_WIDE_COLOR");
            encode(current, device, queue, candidate, b, options, metal4);
            require((original.preparedColor == nil) == test.small, "wrong old path at tile boundary");
            require((candidate.preparedColor == nil) == (test.small || test.wide), "wrong wide tile fallback");
            compare(a.output, b.output, 8, "wide output", true);
            compare(original.reprojected, candidate.reprojected, 8, "wide PRE", true);
            compare(original.history, candidate.history, 8, "wide history", true);
            compare(original.recurrent, candidate.recurrent, 4, "wide recurrent", true);
            compare(original.autoExposure, candidate.autoExposure, 4, "wide exposure", true);
            ++index;
        }
    }
    std::printf("Lite wide color matches on 26 frames including tile boundaries and in-place Native AA\n");
}
}
int main(int argc,char **argv) {
    @autoreleasepool {try {
        require(argc>=2,"usage: fsr412_optimization_test <root> [mtl4] [--simd|--scalar]");
        bool metal4=false; auto backend=fsr412::Backend::Native;
        for(int i=2;i<argc;++i) {
            if(!std::strcmp(argv[i],"mtl4")) metal4=true;
            else if(!std::strcmp(argv[i],"--simd")) backend=fsr412::Backend::Simd;
            else if(!std::strcmp(argv[i],"--scalar")) backend=fsr412::Backend::Scalar;
            else throw std::runtime_error(std::string("unknown option: ")+argv[i]);
        }
        auto dev=MTLCreateSystemDefaultDevice();auto queue=[dev newCommandQueue];require(dev && queue,"Metal unavailable");
        if(metal4) {if(@available(macOS 26.0,*)) {} else throw std::runtime_error("Metal 4 requires macOS 26+");}
        setenv("FSR4_LITE_DIRECT_COLOR", "0", 1);
        fsr412::Runtime runtime(dev,argv[1],std::string(argv[1])+"/build");
        for(unsigned mode=0;mode<3;++mode) {
            fsr412::View dll,reference,optimized;
            // Preallocate dirty scratch to verify that every path initializes
            // reused buffers correctly before the first frame.
            dll.scratch=[dev newBufferWithLength:25027392 options:MTLResourceStorageModePrivate];
            reference.scratch=[dev newBufferWithLength:25027392 options:MTLResourceStorageModePrivate];
            optimized.scratch=[dev newBufferWithLength:25027392 options:MTLResourceStorageModePrivate];
            auto cb=[queue commandBuffer];auto blit=[cb blitCommandEncoder];
            [blit fillBuffer:dll.scratch range:NSMakeRange(0,25027392) value:0x3c];
            [blit fillBuffer:reference.scratch range:NSMakeRange(0,25027392) value:0x59];
            [blit fillBuffer:optimized.scratch range:NSMakeRange(0,25027392) value:0xa7];
            [blit endEncoding];[cb commit];[cb waitUntilCompleted];
            fsr412::Options options;options.backend=backend;options.ultraPerformance=mode==2;
            for(unsigned index=0;index<6;++index) {
                auto a=frame(dev,index,mode==1),b=a,s=a;
                b.output=texture(dev,MTLPixelFormatRGBA16Float,a.output.width,a.output.height);
                s.output=texture(dev,MTLPixelFormatRGBA16Float,a.output.width,a.output.height);
                std::vector<_Float16> sentinel(a.output.width*a.output.height*4,(_Float16)-9);
                for(auto t:{a.output,b.output,s.output})[t replaceRegion:MTLRegionMake2D(0,0,t.width,t.height) mipmapLevel:0 withBytes:sentinel.data() bytesPerRow:t.width*8];
                options.rcas=index%2;options.sharpness=.498f;options.optimize=0;
                options.backend=fsr412::Backend::Reference;encode(runtime,dev,queue,dll,s,options,metal4);
                options.backend=backend;
                encode(runtime,dev,queue,reference,a,options,metal4);
                options.optimize=1;encode(runtime,dev,queue,optimized,b,options,metal4);
                std::printf("checking mode=%u frame=%u\n",mode,index);std::fflush(stdout);
                compare(s.output,a.output,8,"DLL shader output",true);compare(dll.history,reference.history,8,"DLL shader history",true);
                compare(dll.recurrent,reference.recurrent,4,"DLL shader recurrent",true);compare(dll.autoExposure,reference.autoExposure,4,"DLL shader exposure",true);
                compare(a.output,b.output,8,"output");compare(reference.history,optimized.history,8,"history");
                compare(reference.recurrent,optimized.recurrent,4,"recurrent");compare(reference.autoExposure,optimized.autoExposure,4,"exposure");
                if(backend==fsr412::Backend::Simd)
                    require(reference.backendLabel=="int8-simd" && optimized.backendLabel=="int8-simd","requested SIMD backend was not used");
                require(optimized.preparedColor && !reference.preparedColor,"color cache mode not selected");
                require(!optimized.skippedInference && optimized.neuralRuns==index+1,"Lite inference was reused");
            }
            std::printf("FSR 4.1.2 %s: mode %u, 6 frames match DLL shaders and the color cache\n",metal4?"Metal 4":"classic",mode);
        }
        check_post_tiles(runtime,dev,queue,backend,metal4);
        check_direct_color(argv[1],dev,queue,backend,metal4);
        check_wide_color(argv[1],dev,queue,backend,metal4);
        std::printf("FSR 4.1.2 %s: tiled POST matches untiled Lite, Lossy and new-look byte for byte\n",metal4?"Metal 4":"classic");
        return 0;
    } catch(const std::exception &e) {std::fprintf(stderr,"FSR 4.1.2 optimization: %s\n",e.what());return 1;}}
}

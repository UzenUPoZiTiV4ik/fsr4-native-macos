// SPDX-License-Identifier: MIT
// Create the actual MetalFX FG seam and assert replacement, priming and opt-out.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include "../../src/anr/anr_live.h"
#include "../../src/common/fsr4_fg_settings.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <vector>
#include <thread>
#include <chrono>
static void need(bool value,const char *why){if(!value)throw std::runtime_error(why);}
static id<MTLTexture> texture(id<MTLDevice> device,unsigned w,unsigned h,MTLPixelFormat format,bool privateMode=false){
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode=privateMode?MTLStorageModePrivate:MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget;
    // Outputs of some games allow rendering only; ANR has to draw into them.
    if(privateMode&&getenv("ANR_TEST_RENDER_ONLY"))d.usage=MTLTextureUsageRenderTarget;
    return [device newTextureWithDescriptor:d];
}
int main(int argc,char **argv){@autoreleasepool{try{
    need(argc>=3,"usage: anr_live_test <root> <runtime> [metal4|classic] [--bench-cpu|--bench-3x]");
    const bool bench3x = argc == 5 && !strcmp(argv[4], "--bench-3x");
    setenv("FSR4_ROOT",argv[1],1);setenv("FSR4_ANR_RUNTIME",argv[2],1);setenv("FSR4_FG","anr",1);
    // Per-game status, in a folder that the first write has to create.
    char statusRoot[]="/tmp/anr-live-status-XXXXXX";need(mkdtemp(statusRoot)!=nullptr,"status directory failed");
    const std::string statusFolder=std::string(statusRoot)+"/anr-status",statusPath=statusFolder+"/game.conf";
    setenv("FSR4_ANR_STATUS",statusPath.c_str(),1);setenv("FSR4_FG_SETTINGS","none",1);
    const bool metal4=argc>3&&!strcmp(argv[3],"metal4");
    setenv("FSR4_ANR_COLOR","pq10",1);
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();need(device!=nil,"no device");
    NSData *metadata=[NSData dataWithContentsOfFile:[[NSString stringWithUTF8String:argv[2]] stringByAppendingPathComponent:@"manifest.json"]];
    NSDictionary *manifest=metadata?[NSJSONSerialization JSONObjectWithData:metadata options:0 error:nil]:nil;
    const bool isV2=[manifest[@"schema"] isEqual:@"fsr4_anr_runtime_v2"];
    unsigned w=isV2?(getenv("ANR_TEST_WIDTH")?(unsigned)atoi(getenv("ANR_TEST_WIDTH")):1920u):[manifest[@"width"] unsignedIntValue];
    unsigned h=isV2?(getenv("ANR_TEST_HEIGHT")?(unsigned)atoi(getenv("ANR_TEST_HEIGHT")):1080u):[manifest[@"height"] unsignedIntValue];
    need(w&&h,"runtime geometry unavailable");
    const bool lowDm = isV2 && getenv("ANR_TEST_LOW_DM");
    const unsigned rw = lowDm ? w / 2 : w;
    const unsigned rh = lowDm ? h / 2 : h;
    MTLFXFrameInterpolatorDescriptor *d=[MTLFXFrameInterpolatorDescriptor new];d.inputWidth=rw;d.inputHeight=rh;d.outputWidth=w;d.outputHeight=h;
    const bool testHdr=getenv("ANR_TEST_HDR")!=nullptr;
    const bool testSdr=!testHdr&&getenv("ANR_TEST_SDR")!=nullptr;
    const bool testSrgbView = testSdr && !getenv("ANR_TEST_RAW_SDR");
    MTLPixelFormat colorFormat=testHdr?MTLPixelFormatRGBA16Float:testSrgbView?MTLPixelFormatBGRA8Unorm_sRGB:testSdr?MTLPixelFormatRGBA8Unorm:MTLPixelFormatRGB10A2Unorm;
    setenv("FSR4_ANR_COLOR",testHdr?"linear":testSdr?"srgb":"pq10",1);
    if (testSrgbView) unsetenv("FSR4_ANR_COLOR"); // Exercise format inference, not the override.
    d.colorTextureFormat=d.outputTextureFormat=d.uiTextureFormat=colorFormat;d.depthTextureFormat=MTLPixelFormatR32Float;d.motionTextureFormat=MTLPixelFormatRG16Float;
    setenv("FSR4_FG","metalfx",1);fsr4_anr_refresh_settings();
    NSError *error=nil;
    auto makeInterpolator = [&]() -> id {
        if (!metal4) return [d newFrameInterpolatorWithDevice:device];
        auto compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        return [d newFrameInterpolatorWithDevice:device compiler:compiler];
    };
    id fg = makeInterpolator();
    need(fg!=nil,"no MetalFX frame interpolator");
    const IMP nativeIMP=method_getImplementation(class_getInstanceMethod(object_getClass(fg),@selector(encodeToCommandBuffer:)));
    setenv("FSR4_FG","anr",1);fsr4_anr_refresh_settings();
    id<MTLFXFrameInterpolatorBase> base=fg;
    auto c=texture(device,w,h,colorFormat),prev=texture(device,w,h,colorFormat);
    auto z=texture(device,rw,rh,MTLPixelFormatR32Float),mv=texture(device,rw,rh,MTLPixelFormatRG16Float),out=texture(device,w,h,colorFormat,true);
    need(c&&prev&&z&&mv&&out,"textures unavailable");
    std::vector<uint32_t> color(size_t(w)*h);std::vector<float> depth(size_t(rw)*rh,.5f);std::vector<uint16_t> motion(size_t(rw)*rh*2,0);
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
        if(testSdr)color[size_t(y)*w+x]=0xff000000u|((x%256)<<8)|(y%256)|(((x/2)%256)<<16);
        else color[size_t(y)*w+x]=0xc0000000u|((x%1024)<<10)|(y%1024)|((x/2%1024)<<20);
    }
    std::vector<uint16_t> hdr;
    const void *inputBytes=color.data();size_t bpp=4;
    if(colorFormat==MTLPixelFormatRGBA16Float){hdr.resize(color.size()*4);bpp=8;
        for(size_t i=0;i<color.size();++i){_Float16 values[4]={(_Float16)((color[i]&1023)/1023.f),
            (_Float16)(((color[i]>>10)&1023)/1023.f),(_Float16)(((color[i]>>20)&1023)/1023.f),(_Float16)1};
            memcpy(hdr.data()+i*4,values,8);}inputBytes=hdr.data();}
    [c replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:inputBytes bytesPerRow:w*bpp];
    [prev replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:inputBytes bytesPerRow:w*bpp];
    [z replaceRegion:MTLRegionMake2D(0,0,rw,rh) mipmapLevel:0 withBytes:depth.data() bytesPerRow:rw*4];
    [mv replaceRegion:MTLRegionMake2D(0,0,rw,rh) mipmapLevel:0 withBytes:motion.data() bytesPerRow:rw*4];
    auto configure = [&](id<MTLFXFrameInterpolatorBase> target, id<MTLTexture> output) {
        target.colorTexture = c;
        target.prevColorTexture = prev;
        target.depthTexture = z;
        target.motionTexture = mv;
        target.outputTexture = output;
        target.motionVectorScaleX = target.motionVectorScaleY = 1;
        target.nearPlane = .1f;
        target.farPlane = 1000;
        target.fieldOfView = 60;
        target.aspectRatio = float(w) / h;
        target.deltaTime = 1.f / 60;
        target.depthReversed = NO;
        target.shouldResetHistory = YES;
    };
    configure(base, out);
    id<MTL4CommandQueue> q4=[device newMTL4CommandQueue];id<MTL4CommandAllocator> allocator=[device newCommandAllocator];
    id<MTLCommandQueue> q=[device newCommandQueue];id<MTLSharedEvent> event=[device newSharedEvent];uint64_t token=0;
    using Clock = std::chrono::steady_clock;
    auto encodeInterpolator = [&](id interpolator, double *gpuMs = nullptr) {
        Clock::time_point start, end;
        if (metal4) {
            auto command = [device newCommandBuffer];
            [allocator reset];
            [command beginCommandBufferWithAllocator:allocator];
            start = Clock::now();
            [(id<MTL4FXFrameInterpolator>)interpolator encodeToCommandBuffer:command];
            end = Clock::now();
            [command endCommandBuffer];
            id<MTL4CommandBuffer> buffers[] = {command};
            [q4 commit:buffers count:1];
            [q4 signalEvent:event value:++token];
            need([event waitUntilSignaledValue:token timeoutMS:20000], "GPU timeout");
        } else {
            auto command = [q commandBuffer];
            start = Clock::now();
            [(id<MTLFXFrameInterpolator>)interpolator encodeToCommandBuffer:command];
            end = Clock::now();
            [command commit];
            [command waitUntilCompleted];
            need(command.status == MTLCommandBufferStatusCompleted, "Metal3 GPU failure");
            if (gpuMs) *gpuMs = (command.GPUEndTime - command.GPUStartTime) * 1000.0;
        }
        return std::chrono::duration<double, std::milli>(end - start).count();
    };
    auto encode = [&](double *gpuMs = nullptr) { return encodeInterpolator(fg, gpuMs); };
    const auto allocatedBefore = device.currentAllocatedSize;
    encode();Fsr4AnrStatus s={};fsr4_anr_get_status(&s);need(s.primed==1,"ANR did not prime actual FG hook");
    base.shouldResetHistory=NO;encode();fsr4_anr_get_status(&s);need(s.generated==1&&s.active,"ANR did not replace actual FG hook");
    if (isV2 && testSrgbView) need(!strcmp(s.encodingName, "srgb8"), "sRGB view selected an HDR network");
    // Exercise the same handoff as a presenter while controlling when the
    // extra texture becomes available again. No drawable or display wait.
    auto takeExtra = [&](uint64_t &ticket) {
        Fsr4AnrPresent plan = {};
        const int eventKind = fsr4_anr_on_present_event((__bridge void *)device, &plan);
        need(eventKind == 1 && plan.extraTexture && plan.ticket, "missing extra frame or ticket");
        need(plan.displayTime > 0 && plan.extraDisplayTime > plan.displayTime, "generated frames are out of order");
        ticket = plan.ticket;
        return (__bridge_transfer id<MTLTexture>)plan.extraTexture;
    };
    auto finishReal = [&] {
        const int eventKind = fsr4_anr_on_present_event((__bridge void *)device, nullptr);
        need(eventKind == 2, "missing real-frame pacing event");
    };
    if (bench3x || (argc == 5 && !strcmp(argv[4], "--bench-cpu"))) {
        if (bench3x) {
            need(isV2, "3x benchmark requires V.B20");
            setenv("FSR4_FG", "anr3x", 1);
            fsr4_anr_refresh_settings();
            need(fsr4_anr_selected_mode() == 2, "cannot select ANR 3x");
        }
        std::set<uint64_t> extraTextures;
        const unsigned warmups = metal4 ? 16 : 8;
        constexpr unsigned samples = 96;
        std::vector<double> cpuMs, gpuMs;
        for (unsigned i = 0; i < warmups + samples; ++i) { @autoreleasepool {
            double gpuTime = 0;
            const double cpuTime = encode(&gpuTime);
            if (bench3x) {
                uint64_t ticket = 0;
                auto extra = takeExtra(ticket);
                extraTextures.insert(extra.gpuResourceID._impl);
                finishReal();
                fsr4_anr_release_extra_ticket(ticket, 0);
            }
            if (i >= warmups) {
                cpuMs.push_back(cpuTime);
                if (!metal4) gpuMs.push_back(gpuTime);
            }
        }}
        fsr4_anr_get_status(&s);
        need(s.active && s.generated == 1 + warmups + samples, "benchmark hit a fallback or re-primed");
        std::sort(cpuMs.begin(), cpuMs.end());
        const double median = (cpuMs[samples / 2 - 1] + cpuMs[samples / 2]) * 0.5;
        const double allocatedMiB = (double(device.currentAllocatedSize) - allocatedBefore) / (1024 * 1024);
        std::printf("ANR live CPU encode: %.6f ms median, %.6f ms p95 (%u frames, %ux%u, %s, Metal %d)\n",
                    median, cpuMs[(95 * samples - 1) / 100], samples, w, h, device.name.UTF8String, metal4 ? 4 : 3);
        std::printf("ANR %ux sequential: ", s.multiplier);
        if (!metal4) {
            std::sort(gpuMs.begin(), gpuMs.end());
            const double gpuMedian = (gpuMs[samples / 2 - 1] + gpuMs[samples / 2]) * 0.5;
            std::printf("GPU %.6f ms, ", gpuMedian);
        }
        std::printf("device allocation delta %.2f MiB, %zu extra textures\n", allocatedMiB, extraTextures.size());
        return 0;
    }
    const uint64_t beforeNative=s.encodes;
    char preferenceDirectory[]="/tmp/anr-live-switch-XXXXXX";need(mkdtemp(preferenceDirectory)!=nullptr,"FG preference directory failed");
    const std::string preference=std::string(preferenceDirectory)+"/fg-settings.conf";
    need(fsr4_fg::write_settings(preference,fsr4_fg::Mode::MetalFX),"native preference write failed");
    setenv("FSR4_FG_SETTINGS",preference.c_str(),1);
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    need(!fsr4_anr_is_selected(),"background controller did not apply MetalFX preference");encode();
    need(method_getImplementation(class_getInstanceMethod(object_getClass(fg),@selector(encodeToCommandBuffer:)))==nativeIMP,"MetalFX did not restore original IMP");
    encode();fsr4_anr_get_status(&s);need(s.generated==1&&s.encodes==beforeNative,"native mode entered ANR per-frame path");
    setenv("FSR4_FG","metalfx",1);
    need(fsr4_fg::write_settings(preference,fsr4_fg::Mode::ANR),"ANR preference write failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    need(fsr4_anr_is_selected(),"saved ANR preference did not override native environment");
    encode();fsr4_anr_get_status(&s);need(s.primed==2,"fallback did not reset ANR history");
    encode();fsr4_anr_get_status(&s);need(s.generated==2,"ANR did not resume after fallback");
    // Queue six frames without waiting (exercises the 8-slot ring beyond the old 4-slot limit).
    const bool pipelined=getenv("ANR_TEST_SEQUENTIAL")==nullptr;
    if(!pipelined){for(unsigned i=0;i<6;++i)encode();}
    else if(metal4){
        id<MTL4CommandBuffer> pending[6]={};id<MTL4CommandAllocator> allocators[6]={};
        for(unsigned i=0;i<6;++i){pending[i]=[device newCommandBuffer];allocators[i]=[device newCommandAllocator];
            [pending[i] beginCommandBufferWithAllocator:allocators[i]];
            [(id<MTL4FXFrameInterpolator>)fg encodeToCommandBuffer:pending[i]];[pending[i] endCommandBuffer];}
        [q4 commit:pending count:6];[q4 signalEvent:event value:++token];
        need([event waitUntilSignaledValue:token timeoutMS:20000],"pipelined GPU timeout");
    }else{
        id<MTLCommandBuffer> pending[6]={};
        for(unsigned i=0;i<6;++i){pending[i]=[q commandBuffer];[(id<MTLFXFrameInterpolator>)fg encodeToCommandBuffer:pending[i]];[pending[i] commit];}
        [pending[5] waitUntilCompleted];for(auto cb:pending)need(cb.status==MTLCommandBufferStatusCompleted,"pipelined GPU failure");
    }
    fsr4_anr_get_status(&s);need(s.generated==8,"pipelined frames fell back or overwrote a slot");
    auto readback=[device newBufferWithLength:size_t(w)*h*bpp options:MTLResourceStorageModeShared];
    auto readTexture=[&](id<MTLTexture> source,unsigned left,unsigned top){
    if(metal4){auto cb=[device newCommandBuffer];[allocator reset];[cb beginCommandBufferWithAllocator:allocator];
        MTLResidencySetDescriptor *rd=[MTLResidencySetDescriptor new];rd.initialCapacity=2;
        auto residency=[device newResidencySetWithDescriptor:rd error:&error];need(residency!=nil,"readback residency missing");
        [residency addAllocation:source];[residency addAllocation:readback];[residency commit];[cb useResidencySet:residency];
        auto enc=[cb computeCommandEncoder];[enc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [enc copyFromTexture:source sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(left,top,0) sourceSize:MTLSizeMake(w,h,1)
            toBuffer:readback destinationOffset:0 destinationBytesPerRow:w*bpp destinationBytesPerImage:size_t(w)*h*bpp];
        [enc endEncoding];[cb endCommandBuffer];id<MTL4CommandBuffer> buffers[]={cb};[q4 commit:buffers count:1];
        [q4 signalEvent:event value:++token];need([event waitUntilSignaledValue:token timeoutMS:20000],"readback timeout");
    }else{auto cb=[q commandBuffer];auto enc=[cb blitCommandEncoder];
        [enc copyFromTexture:source sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(left,top,0) sourceSize:MTLSizeMake(w,h,1)
            toBuffer:readback destinationOffset:0 destinationBytesPerRow:w*bpp destinationBytesPerImage:size_t(w)*h*bpp];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];need(cb.status==MTLCommandBufferStatusCompleted,"readback failed");}
    };
    auto readOutput=[&]{readTexture(out,0,0);};
    readOutput();
    const auto *actual=(const uint32_t*)readback.contents;double errorSum=0;unsigned maxDiff=0;
    if(colorFormat==MTLPixelFormatRGBA16Float){const auto *a=(const _Float16*)readback.contents,*b=(const _Float16*)hdr.data();
        for(size_t i=0;i<color.size();++i)for(unsigned channel=0;channel<3;++channel){float diff=fabsf(float(a[i*4+channel])-float(b[i*4+channel]));
            need(std::isfinite(diff),"nonfinite HDR output");errorSum+=diff*1023;maxDiff=std::max(maxDiff,(unsigned)(diff*1023));}}
    else if(testSdr){for(size_t i=0;i<color.size();++i)for(unsigned shift:{0u,8u,16u}){
        unsigned diff=(unsigned)abs(int((actual[i]>>shift)&255)-int((color[i]>>shift)&255));errorSum+=diff*4;maxDiff=std::max(maxDiff,diff*4);}}
    else for(size_t i=0;i<color.size();++i)for(unsigned shift:{0u,10u,20u}){
        unsigned diff=(unsigned)abs(int((actual[i]>>shift)&1023)-int((color[i]>>shift)&1023));errorSum+=diff;maxDiff=std::max(maxDiff,diff);}
    const double meanDiff=errorSum/(color.size()*3);
    // Opt-out must keep original behavior without reading a model or changing SR.
    printf("static-frame mean code error %.6f max %u (first=%08x source=%08x)\n",meanDiff,maxDiff,actual[0],color[0]);
    need(meanDiff<2.5,"stationary source-frame quality regressed");
    // A flag without an optional UI texture is not a precomposited input.
    base.uiTextureComposited=YES;encode();fsr4_anr_get_status(&s);
    need(s.generated==9&&s.active&&s.uiMode==FSR4_ANR_UI_NONE,"UI flag without texture rejected ANR");
    auto ui=texture(device,w,h,colorFormat);need(ui!=nil,"UI texture allocation failed");
    std::vector<uint8_t> composite(color.size()*bpp);memcpy(composite.data(),inputBytes,composite.size());
    auto inHud=[](unsigned x,unsigned y){return x>=31&&x<159&&y>=29&&y<93;};
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)if(inHud(x,y)){
        auto *pixel=composite.data()+(size_t(y)*w+x)*bpp;
        if(colorFormat==MTLPixelFormatRGBA16Float){_Float16 value[4]={(_Float16).9f,(_Float16).03f,(_Float16).63f,(_Float16)0};memcpy(pixel,value,8);}
        else if(testSdr){uint32_t value=230u|(8u<<8)|(161u<<16);memcpy(pixel,&value,4);}
        else{uint32_t value=921u|(31u<<10)|(644u<<20);memcpy(pixel,&value,4);}
    }
    [ui replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:composite.data() bytesPerRow:w*bpp];
    base.uiTexture=ui;encode();fsr4_anr_get_status(&s);
    need(s.generated==10&&s.active&&s.uiComposited==1&&s.uiMode==FSR4_ANR_UI_PRECOMPOSITED,"precomposited UI did not replace MetalFX");
    readOutput();unsigned hudPixels=0;
    const uint32_t rgbMask=testSdr?0x00ffffffu:0x3fffffffu;
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)if(inHud(x,y)){
        const size_t offset=(size_t(y)*w+x)*bpp;
        if(bpp==8)need(!memcmp((const uint8_t*)readback.contents+offset,composite.data()+offset,6),"HDR HUD pixels changed");
        if(bpp==4){uint32_t a,b;memcpy(&a,(const uint8_t*)readback.contents+offset,4);memcpy(&b,composite.data()+offset,4);
            need((a&rgbMask)==(b&rgbMask),"HUD pixels changed");}
        ++hudPixels;
    }
    // A separate premultiplied overlay uses alpha; here it is intentionally
    // opaque at the same screen-space HUD pixels and transparent elsewhere.
    std::vector<uint8_t> overlay(composite.size(),0);
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)if(inHud(x,y)){
        auto *pixel=overlay.data()+(size_t(y)*w+x)*bpp;
        if(bpp==8){_Float16 value[4]={(_Float16).9f,(_Float16).03f,(_Float16).63f,(_Float16)1};memcpy(pixel,value,8);}
        else if(testSdr){uint32_t value=0xff000000u|230u|(8u<<8)|(161u<<16);memcpy(pixel,&value,4);}
        else{uint32_t value=0xc0000000u|921u|(31u<<10)|(644u<<20);memcpy(pixel,&value,4);}
    }
    auto separate=texture(device,w,h,colorFormat);
    [separate replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:overlay.data() bytesPerRow:w*bpp];
    base.uiTexture=separate;base.uiTextureComposited=NO;encode();fsr4_anr_get_status(&s);
    need(s.generated==11&&s.active&&s.uiOverlay==1&&s.uiMode==FSR4_ANR_UI_OVERLAY,"premultiplied UI did not replace MetalFX");
    readOutput();
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)if(inHud(x,y)){
        const size_t offset=(size_t(y)*w+x)*bpp;
        if(bpp==8)need(!memcmp((const uint8_t*)readback.contents+offset,overlay.data()+offset,6),"overlay HDR HUD pixels changed");
        else{uint32_t a,b;memcpy(&a,(const uint8_t*)readback.contents+offset,4);memcpy(&b,overlay.data()+offset,4);
            need((a&rgbMask)==(b&rgbMask),"overlay HUD pixels changed");}
    }
    // Queue changing UI modes. Constants, arguments and retained UI resources
    // belong to their frame slot, not mutable state of the next CPU encode.
    auto configureUI=[&](unsigned i){base.uiTexture=i==1?separate:ui;base.uiTextureComposited=i!=1;};
    if(metal4){
        id<MTL4CommandBuffer> pending[3]={};id<MTL4CommandAllocator> allocators[3]={};
        for(unsigned i=0;i<3;++i){configureUI(i);pending[i]=[device newCommandBuffer];allocators[i]=[device newCommandAllocator];
            [pending[i] beginCommandBufferWithAllocator:allocators[i]];[(id<MTL4FXFrameInterpolator>)fg encodeToCommandBuffer:pending[i]];[pending[i] endCommandBuffer];}
        [q4 commit:pending count:3];[q4 signalEvent:event value:++token];need([event waitUntilSignaledValue:token timeoutMS:20000],"queued UI timeout");
    }else{
        id<MTLCommandBuffer> pending[3]={};for(unsigned i=0;i<3;++i){configureUI(i);pending[i]=[q commandBuffer];[(id<MTLFXFrameInterpolator>)fg encodeToCommandBuffer:pending[i]];[pending[i] commit];}
        [pending[2] waitUntilCompleted];for(auto cb:pending)need(cb.status==MTLCommandBufferStatusCompleted,"queued UI GPU failure");
    }
    fsr4_anr_get_status(&s);need(s.generated==14&&s.uiComposited==3&&s.uiOverlay==2,"queued UI lost a frame/mode");
    need(s.uiSamples>0&&s.uiOpaque<=s.uiChanged&&s.uiOpacitySum<=4096u*s.uiSamples,"completed UI statistics invalid");
    readOutput();
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)if(inHud(x,y)){
        const size_t offset=(size_t(y)*w+x)*bpp;
        if(bpp==8)need(!memcmp((const uint8_t*)readback.contents+offset,composite.data()+offset,6),"queued HDR HUD pixels changed");
        else{uint32_t a,b;memcpy(&a,(const uint8_t*)readback.contents+offset,4);memcpy(&b,composite.data()+offset,4);
            need((a&rgbMask)==(b&rgbMask),"queued HUD pixels changed");}
    }
    // End-to-end 3x live switch & CAMetalLayer presentation insertion on V.B20!
    uint64_t extra3xCount=0;
    if(isV2){
        need(fsr4_fg::write_settings(preference,fsr4_fg::Mode::ANR3x),"ANR 3x preference write failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(650));
        need(fsr4_anr_selected_mode()==2&&fsr4_anr_multiplier()==3,"background controller did not apply ANR 3x mode");
        base.uiTexture=nil;base.uiTextureComposited=NO;
        // The 650 ms timer sleep exceeds the 500 ms temporal-gap threshold, so the
        // first frame after pausing safely primes history before 3x generation begins.
        encode();
        // Hold a presentation ticket across a pacing-queue reset. Neither
        // completion of the producer nor dropping the pacing event frees it.
        encode();
        uint64_t heldTicket = 0;
        auto held = takeExtra(heldTicket);
        fsr4_anr_mode_changed(2);
        id<MTLTexture> reusable = nil;
        for (unsigned i = 0; i < 10; ++i) {
            encode();
            uint64_t ticket = 0;
            auto extra = takeExtra(ticket);
            need(extra != held, "reused a frame still held by the presenter");
            need(!reusable || reusable == extra, "allocated instead of reusing a completed extra frame");
            reusable = extra;
            finishReal();
            fsr4_anr_release_extra_ticket(ticket, 0);
        }
        fsr4_anr_release_extra_ticket(heldTicket, 0);
        auto makeLayer = [&](unsigned width, unsigned height) {
            CAMetalLayer *layer = [CAMetalLayer layer];
            layer.device = device;
            layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            layer.drawableSize = CGSizeMake(width, height);
            layer.maximumDrawableCount = 3;
            layer.framebufferOnly = YES;
            return layer;
        };
        auto game = makeLayer(w, h);
        auto sibling = makeLayer(w, h);
        auto small = makeLayer(480, 270);
        auto present = [&](CAMetalLayer *layer, bool timed = false) {
            @autoreleasepool {
                id<CAMetalDrawable> drawable = [layer nextDrawable];
                need(drawable != nil, "3x test layer nextDrawable returned nil");
                if (metal4) {
                    [q4 signalDrawable:drawable];
                    if (timed) [drawable presentAfterMinimumDuration:0.001];
                    else [drawable present];
                    [q4 signalEvent:event value:++token];
                    need([event waitUntilSignaledValue:token timeoutMS:20000], "3x Metal4 present timeout");
                } else {
                    auto command = [q commandBuffer];
                    if (timed) [command presentDrawable:drawable afterMinimumDuration:0.001];
                    else [command presentDrawable:drawable];
                    [command commit];
                    [command waitUntilCompleted];
                    need(command.status == MTLCommandBufferStatusCompleted, "3x Metal3 present failed");
                }
            }
        };
        auto uses3x = [](CAMetalLayer *layer) {
            return fsr4_anr_is_3x_layer((__bridge void *)layer);
        };

        // MetalFX writes a private output, so observe a complete game pair first.
        encode();
        present(small);
        present(small);
        present(game);
        present(sibling);
        need(!uses3x(sibling) && !uses3x(game), "a single present claimed an unverified layer");
        present(game, true);
        need(uses3x(game) && !uses3x(sibling) && !uses3x(small), "wrong 3x pacing layer");

        // A second layer on the same GPU must not consume either phase.
        encode();
        present(small);
        present(sibling, true);
        if (metal4) {
            // A plain present has no signalDrawable and must not borrow a previous queue.
            id<CAMetalDrawable> unsignaled = [game nextDrawable];
            need(unsignaled != nil, "missing unsignaled drawable");
            [unsignaled present];
        }
        uint64_t ticket = 0;
        auto extra = takeExtra(ticket);
        need(extra != nil, "another layer consumed the interpolated frame");
        present(sibling);
        finishReal();
        fsr4_anr_release_extra_ticket(ticket, 0);

        // Drive two genuine insertion cycles, including duration variants.
        for (unsigned step = 0; step < 2; ++step) {
            encode();
            fsr4_anr_get_status(&s);
            need(s.active && s.multiplier == 3, "ANR 3x did not activate on V.B20");
            present(game, step == 1);
            present(sibling);
            present(game, step == 0);
        }
        auto waitForExtras = [&](uint64_t count) {
            // The presenter thread returns extra frames after their display slot.
            for (unsigned i = 0; i < 200; ++i) {
                fsr4_anr_get_status(&s);
                if (s.generatedExtra3x >= count) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        };
        encode();
        waitForExtras(2);
        extra3xCount = s.generatedExtra3x;
        need(extra3xCount == 2, "wrong number of inserted t=2/3 frames");

        if (!testHdr && !testSdr && w <= 1920 && h <= 1080) {
            id<MTLFXFrameInterpolatorBase> other = makeInterpolator();
            auto otherOutput = texture(device, w, h, colorFormat, true);
            need(other && otherOutput, "second interpolator unavailable");
            configure(other, otherOutput);
            encodeInterpolator(other);
            other.shouldResetHistory = NO;
            fsr4_anr_mode_changed(2);
            encode();
            encodeInterpolator(other);
            present(game);
            present(game);
            need(!uses3x(game), "ambiguous owners claimed a copied output");

            // Simulate direct presentation in reverse order of encoding.
            auto bindOutput = [&](CAMetalLayer *layer, id<MTLTexture> output) {
                Fsr4AnrPresent plan = {};
                int phase = fsr4_anr_on_drawable_present((__bridge void *)layer, (__bridge void *)output, metal4, &plan);
                id<MTLTexture> direct = (__bridge_transfer id<MTLTexture>)plan.extraTexture;
                need(phase == 1 && direct && plan.ticket, "direct output handoff failed");
                fsr4_anr_release_extra_ticket(plan.ticket, 0);
                present(layer);
            };
            bindOutput(sibling, otherOutput);
            bindOutput(game, out);
            need(uses3x(game) && uses3x(sibling), "failed to bind both interpolators");

            encode();
            encodeInterpolator(other);
            if (metal4) {
                present(sibling);
                present(game);
            } else {
                auto command = [q commandBuffer];
                [command presentDrawable:[sibling nextDrawable]];
                [command presentDrawable:[game nextDrawable]];
                [command commit];
                auto fence = [q commandBuffer];
                [fence commit];
                [fence waitUntilCompleted];
                need(fence.status == MTLCommandBufferStatusCompleted, "multi-layer commit failed");
            }
            present(game);
            present(sibling);
            encode();
            waitForExtras(extra3xCount + 2);
            need(s.generatedExtra3x == extra3xCount + 2, "lost an insertion on a shared queue");
            extra3xCount = s.generatedExtra3x;
            encodeInterpolator(other);
            fsr4_anr_invalidate_owner((__bridge void *)device, (__bridge void *)other);
            fsr4_anr_release_owner((__bridge void *)device, (__bridge void *)other);
            need(uses3x(game) && !uses3x(sibling), "owner reset affected a different layer");
            takeExtra(ticket);
            finishReal();
            fsr4_anr_release_extra_ticket(ticket, 0);
        }

        // A mode change discards pending events and allows a replacement window.
        fsr4_anr_mode_changed(2);
        need(!uses3x(game), "mode reset retained the old game layer");
        encode();
        present(sibling);
        present(sibling);
        need(uses3x(sibling) && !uses3x(game), "could not bind a replacement layer");
        need(fsr4_fg::write_settings(preference,fsr4_fg::Mode::ANR),"restore ANR 2x failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(650));
        need(fsr4_anr_selected_mode()==1&&fsr4_anr_multiplier()==2,"switch back from 3x to 2x failed");
        need(!uses3x(sibling), "2x retained 3x layer pacing");
    }
    // Invalid UI inputs must fail before any GPU encode. Call the bridge
    // directly so the original interpolator never sees these invalid inputs.
    Fsr4AnrFrame check={};check.structSize=sizeof(check);check.abiVersion=FSR4_ANR_FG_ABI;
    auto validationCommand=[q commandBuffer];check.commandBuffer=(__bridge void*)validationCommand;
    check.device=(__bridge void*)device;check.owner=(__bridge void*)fg;check.color=(__bridge void*)c;
    check.depth=(__bridge void*)z;check.motion=(__bridge void*)mv;check.output=(__bridge void*)out;
    check.rw=rw;check.uw=w;check.rh=rh;check.uh=h;check.nearPlane=.1f;check.farPlane=1000;
    check.motionScaleX=check.motionScaleY=1;check.colorEncoding=testHdr?0:testSdr?1:2;check.uiComposited=1;
    check.colorIsSrgbView = check.outputIsSrgbView = check.uiIsSrgbView = testSrgbView;
    auto shortUI=texture(device,w/2,h,colorFormat);check.ui=(__bridge void*)shortUI;
    need(fsr4_anr_encode_frame(&check)==0,"UI extent mismatch was accepted");
    fsr4_anr_get_status(&s);need(strstr(s.reason,"UI texture extent/device mismatch"),"UI extent diagnostic missing");
    check.ui=(__bridge void*)out;need(fsr4_anr_encode_frame(&check)==0,"read/write UI alias was accepted");
    fsr4_anr_get_status(&s);need(strstr(s.reason,getenv("ANR_TEST_RENDER_ONLY")?"UI texture must be shader-readable":"UI aliases FG output"),"UI alias diagnostic missing");
    auto wrongUI=texture(device,w,h,testSdr?MTLPixelFormatRGB10A2Unorm:MTLPixelFormatBGRA8Unorm);check.ui=(__bridge void*)wrongUI;
    need(fsr4_anr_encode_frame(&check)==0,"UI color format mismatch was accepted");
    fsr4_anr_get_status(&s);need(strstr(s.reason,"UI and scene color formats differ"),"UI format diagnostic missing");
    if (isV2) {
        auto submit = [&]() {
            int accepted;
            if (metal4) {
                auto command = [device newCommandBuffer];
                [allocator reset];
                [command beginCommandBufferWithAllocator:allocator];
                check.commandBuffer = (__bridge void *)command;
                accepted = fsr4_anr_encode_frame(&check);
                [command endCommandBuffer];
                [q4 commit:&command count:1];
                [q4 signalEvent:event value:++token];
                need([event waitUntilSignaledValue:token timeoutMS:20000], "bridge Metal4 timeout");
            } else {
                auto command = [q commandBuffer];
                check.commandBuffer = (__bridge void *)command;
                accepted = fsr4_anr_encode_frame(&check);
                [command commit];
                [command waitUntilCompleted];
                need(command.status == MTLCommandBufferStatusCompleted, "bridge Metal3 GPU failure");
            }
            return accepted;
        };
        // These two images have the same global histogram, but opposite regional
        // ranks and edge signs. Uniform swatches intentionally do not trip V.B20.
        std::vector<uint8_t> sceneBytes(size_t(w) * h * bpp);
        auto scene = [&](bool reverse) {
            for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x) {
                float level = .1f + .8f * (.6f * float(x) / w + .4f * float(y) / h);
                if (reverse) level = 1.f - level;
                auto *bytes = sceneBytes.data() + (size_t(y) * w + x) * bpp;
                if (testHdr) {
                    _Float16 v = (_Float16)level;
                    _Float16 rgba[] = {v, v, v, (_Float16)1};
                    memcpy(bytes, rgba, sizeof rgba);
                } else {
                    uint32_t code = (uint32_t)lroundf(level * (testSdr ? 255 : 1023));
                    uint32_t rgba = testSdr ? 0xff000000u | code * 0x010101u : 0xc0000000u | code * 0x100401u;
                    memcpy(bytes, &rgba, 4);
                }
            }
            [c replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:sceneBytes.data() bytesPerRow:w * bpp];
        };
        check.ui = nullptr;
        check.farPlane = INFINITY;
        check.reset = 1;
        scene(false);
        need(submit() == 2, "infinite-far frame failed to prime");
        fsr4_anr_get_status(&s);
        uint64_t primed = s.primed;
        uint64_t cuts = fsr4_anr_scene_cuts();
        check.reset = 0;
        check.rw = rw * 2 / 3;
        check.rh = rh * 3 / 4;
        check.depthOffsetX = 3;
        check.motionOffsetY = 2;
        need(submit() == 1, "DRS plus subrect lost history");
        fsr4_anr_get_status(&s);
        need(s.primed == primed && fsr4_anr_scene_cuts() == cuts, "DRS caused a reset/cut");
        scene(true);
        need(submit() == 1, "cut frame rejected");
        need(fsr4_anr_scene_cuts() == cuts + 1, "structured scene cut missed");
        readOutput();
        if (!testSrgbView) need(!memcmp(readback.contents, sceneBytes.data(), sceneBytes.size()), "cut did not output the real frame");
        else {
            const auto *stored = (const uint8_t *)readback.contents;
            for (size_t i = 0; i < sceneBytes.size(); ++i) need(abs(int(stored[i]) - sceneBytes[i]) <= 1, "cut sRGB write was double encoded");
        }
        // The same cut, written into the middle of a larger game texture.
        auto padded = texture(device, w + 16, h + 16, colorFormat, true);
        check.output = (__bridge void *)padded;
        check.outputOffsetX = 5;
        check.outputOffsetY = 7;
        scene(false);
        need(submit() == 1, "offset output rejected");
        readTexture(padded, 5, 7);
        if (!testSrgbView) need(!memcmp(readback.contents, sceneBytes.data(), sceneBytes.size()), "offset output is misplaced");
        check.output = (__bridge void *)out;
        check.outputOffsetX = check.outputOffsetY = 0;
        MTLPixelFormat depthFormat = MTLPixelFormatDepth16Unorm;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (device.depth24Stencil8PixelFormatSupported) depthFormat = MTLPixelFormatDepth24Unorm_Stencil8;
#pragma clang diagnostic pop
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depthFormat width:rw height:rh mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        auto normalizedDepth = [device newTextureWithDescriptor:desc];
        need(normalizedDepth != nil, "normalized depth unavailable");
        auto clear = [q commandBuffer];
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = normalizedDepth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = .5;
        [[clear renderCommandEncoderWithDescriptor:rp] endEncoding];
        [clear commit];
        [clear waitUntilCompleted];
        check.depth = (__bridge void *)normalizedDepth;
        need(submit() == 1, "normalized depth fell back");
    }
    fprintf(stdout,"ANR live MetalFX %s hook passed (%ux%u, generated=%llu primed=%llu extra3x=%llu, %u exact HUD pixels, 3 changing UI modes in flight, unsafe UI rejected)\n",
            metal4?"Metal4":"Metal3",w,h,(unsigned long long)s.generated,(unsigned long long)s.primed,(unsigned long long)extra3xCount,hudPixels);
    NSString *published=[NSString stringWithContentsOfFile:@(statusPath.c_str()) encoding:NSUTF8StringEncoding error:nil];
    need([published containsString:@"\ngenerated="]&&![published containsString:@"\ngenerated=0\n"],"per-game status missing");
    unlink(statusPath.c_str());rmdir(statusFolder.c_str());rmdir(statusRoot);
    unlink(preference.c_str());rmdir(preferenceDirectory);
    return 0;
}catch(const std::exception &e){fprintf(stderr,"ANR live test: %s\n",e.what());return 1;}}}

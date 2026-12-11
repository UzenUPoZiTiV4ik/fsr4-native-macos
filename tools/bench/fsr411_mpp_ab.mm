// SPDX-License-Identifier: MIT
// Full-frame M5 INT8 A/B, one process, serial alternating pairs. The baseline
// pins FSR4_MPP_OPTIMIZE=0 before loading its sessions; the candidate uses the
// probed register-only kernels and real threadgroup pipeline limits. No
// compilation, counters or diagnostic copies occur in timed command buffers.
// Metal 4 is validation-only (no unsupported classic timestamp substitution).
// For PRE, both arms use the same optimized INT8 network, with a separate cache
// for the candidate. Finite output/history is checked even when bytes differ.
// usage: fsr411_mpp_ab ROOT [--before-root ROOT] [--pre-tensor-cache DIR] [--rounds N] [--size RW RH UW UH]
//        [--models lite,exact,lossy2] [--verify-every-frame] [--mtl4] [--report FILE]
#include "../../src/fsr41x/fsr412_runtime.h"
#include "bench_gpu.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
using namespace bench;
fsr411::Frame frame(const Inputs &in,id<MTLTexture> output,unsigned rw,unsigned rh,unsigned uw,unsigned uh,unsigned index) {
    fsr411::Frame f;f.color=in.color;f.depth=in.depth;f.motion=in.motion;f.exposure=in.exposure;f.output=output;
    auto &p=f.input;p.rw=rw;p.rh=rh;p.uw=uw;p.uh=uh;
    p.geometry.color={rw,rh,0,0};p.geometry.depth=p.geometry.motion=p.geometry.color;p.geometry.output={uw,uh,0,0};
    // Eight-frame cycles include reset, full non-reset inference and reuse.
    // This avoids the reset+reuse-only classification of the two-frame replay.
    p.reset=index==0;bench::jitter(index,p.jitterX,p.jitterY);
    p.mvScaleX=p.mvScaleY=1;p.depthReversed=1;p.preExposure=1;p.hasExposureTexture=1;return f;
}
struct State {
    fsr411::View view[2];id<MTLTexture> output[2];fsr411::Options options;
    std::vector<double> neural[2],full[2],reset[2],reused[2],ratios,fullRatios,reuseRatios;
    unsigned neuralCount=0,reuseCount=0,verified=0;
};
bool identical(id<MTLCommandQueue> queue,const State &s) {
    auto history=[](const fsr411::View &v){return v.rgActive && v.rgParity?v.reprojected:v.history;};
    auto recurrent=[](const fsr411::View &v){return v.rgActive?v.rgRecurrent[v.rgParity]:v.recurrent;};
    const bool output=readback(queue,s.output[0],8,true)==readback(queue,s.output[1],8,true);
    const bool prior=readback(queue,history(s.view[0]),8,true)==readback(queue,history(s.view[1]),8,true);
    const bool features=readback(queue,recurrent(s.view[0]),4)==readback(queue,recurrent(s.view[1]),4);
    const bool exposure=readback(queue,s.view[0].autoExposure,4)==readback(queue,s.view[1].autoExposure,4);
    return output && prior && features && exposure;
}
}

int main(int argc,char **argv) {@autoreleasepool {try {
    require(argc>=2,"usage: fsr411_mpp_ab ROOT [--before-root ROOT] [--pre-tensor-cache DIR] [--rounds N] [--size RW RH UW UH] [--models lite,exact,lossy2,exact-fast,full-rg] [--verify-every-frame] [--mtl4] [--report FILE]");
    const std::string root=argv[1];std::string beforeRoot=root,models="lite,exact,lossy2",reportPath="build/fsr411_mpp_ab.json";
    std::string tensorCache;
    unsigned rounds=30,rw=1000,rh=648,uw=1712,uh=1112;bool verifyEvery=false,metal4=false;
    for(int i=2;i<argc;++i) {
        const std::string a=argv[i];
        if(a=="--rounds" && i+1<argc)rounds=std::stoul(argv[++i]);
        else if(a=="--before-root" && i+1<argc)beforeRoot=argv[++i];
        else if(a=="--pre-tensor-cache" && i+1<argc)tensorCache=argv[++i];
        else if(a=="--models" && i+1<argc)models=argv[++i];
        else if(a=="--report" && i+1<argc)reportPath=argv[++i];
        else if(a=="--size" && i+4<argc){rw=std::stoul(argv[++i]);rh=std::stoul(argv[++i]);uw=std::stoul(argv[++i]);uh=std::stoul(argv[++i]);}
        else if(a=="--verify-every-frame")verifyEvery=true;
        else if(a=="--mtl4")metal4=true;
        else throw std::runtime_error("unknown or incomplete option: "+a);
    }
    const bool tensorPre=!tensorCache.empty();
    require(!tensorPre || beforeRoot==root,"PRE comparison uses the same root and model in both arms");
    require(rounds>=2 && rounds<=1000,"rounds must be 2..1000");
    require(rw && rh && uw && uh && rw<=8192 && rh<=4320 && uw<=7680 && uh<=4320,"invalid image dimensions");
    id<MTLDevice> dev;auto queue=device_queue(dev,MTLGPUFamilyApple10,"Apple10/M5 required");
    const auto thermalStart=NSProcessInfo.processInfo.thermalState;const auto in=inputs(dev,rw,rh,0x4128u,true);
    Mtl4 m4;if(metal4)mtl4_open(m4,dev);
    struct Model {std::string name;bool lite;fsr411::Profile profile;};std::vector<Model> list;
    for(const auto &m:std::vector<Model>{{"lite",true,fsr411::Profile::Int8Lite},{"exact",false,fsr411::Profile::Exact},
        {"lossy2",false,fsr411::Profile::Lossy2},{"exact-fast",false,fsr411::Profile::ExactFast},
        {"full-rg",false,fsr411::Profile::ExactFast}})
        if((","+models+",").find(","+m.name+",")!=std::string::npos)list.push_back(m);
    require(!list.empty(),"no models selected");std::vector<State> states(list.size());
    auto encode=[&](fsr411::Runtime &rt,State &s,unsigned variant,unsigned index) {@autoreleasepool {
        std::string error;const auto f=frame(in,s.output[variant],rw,rh,uw,uh,index);
        double ms=0;
        if(metal4) {
            require(mtl4_encode(m4,dev,[&](id<MTL4CommandBuffer> cb){return rt.encode(cb,s.view[variant],f,s.options,error);},"Metal 4 GPU timeout"),error);
        } else {
            auto cb=[queue commandBuffer];require(rt.encode(cb,s.view[variant],f,s.options,error),error);
            ms=commit_timed(cb);require(std::isfinite(ms) && ms>0,"invalid GPU timestamp");
        }
        if(tensorPre) require(s.view[variant].preTensorProjection==(variant==1),
                              "wrong PRE shader selected for A/B arm");
        if(s.options.reducedGrid.enabled) {
            const auto &view=s.view[variant];
            const auto &other=s.view[1-variant];
            require(view.rgActive && !view.rgFallbackFrames && !view.rgSkippedFrames,"Full RG not active on every frame");
            require(!other.rgActive || (view.rgIW==other.rgIW && view.rgIH==other.rgIH),"Full RG grid differs");
        }
        return std::make_pair(ms,s.view[variant].skippedInference);
    }};
    // Preserve a caller's environment; both Runtime objects pin the setting
    // before the measured loop. Build/import caches separately before this tool.
    const char *oldSetting=std::getenv("FSR4_MPP_OPTIMIZE");const bool hadSetting=oldSetting!=nullptr;const std::string saved=oldSetting?oldSetting:"";
    setenv("FSR4_MPP_OPTIMIZE",tensorPre?"1":"0",1);fsr411::Runtime before(dev,beforeRoot,root+"/build");
    for(size_t i=0;i<list.size();++i) {
        auto &s=states[i];if(list[i].lite)s.options=fsr412::Options();else s.options.profile=list[i].profile;
        s.options.reducedGrid.enabled=list[i].name=="full-rg";
        s.options.reducedGrid.fastHistory=false;
        s.options.backend=fsr411::Backend::Native;s.options.allowCompile=false;s.options.optimize=1;
        for(unsigned v=0;v<2;++v)s.output[v]=texture(dev,MTLPixelFormatRGBA16Float,uw,uh);
        encode(before,s,0,0);
        require(s.view[0].backendLabel=="int8-mpp" &&
                (tensorPre || (!s.view[0].mppFeatures && !s.view[0].mppFastPasses)),"wrong baseline MPP setup");
    }
    setenv("FSR4_MPP_OPTIMIZE","1",1);fsr411::Runtime after(dev,root,tensorPre?tensorCache:root+"/build");
    for(auto &s:states){encode(after,s,1,0);require(s.view[1].mppFeatures==fsr411::kMppChainKnownMask && s.view[1].mppFastPasses>0,"candidate register-only kernels not selected");}
    if(tensorPre) for(const auto &s:states)
        require(s.view[0].mppFeatures==s.view[1].mppFeatures && s.view[0].mppFastPasses==s.view[1].mppFastPasses,
                "neural MPP schedules differ");
    if(hadSetting)setenv("FSR4_MPP_OPTIMIZE",saved.c_str(),1);else unsetenv("FSR4_MPP_OPTIMIZE");
    fsr411::Runtime *runtime[]={&before,&after};constexpr unsigned period=8,warmups=2;
    for(unsigned round=0;round<rounds+warmups;++round)for(size_t i=0;i<list.size();++i)for(unsigned index=0;index<period;++index) {
        auto &s=states[i];double t[2];bool reused[2];
        for(unsigned k=0;k<2;++k){const unsigned v=(round+index)%2?1-k:k;const auto r=encode(*runtime[v],s,v,index);t[v]=r.first;reused[v]=r.second;}
        require(reused[0]==reused[1],"inference reuse decisions differ");
        if(verifyEvery){require(identical(queue,s) || tensorPre,list[i].name+": output/history/recurrent/exposure differ");++s.verified;}
        if(round<warmups)continue;
        if(reused[0])++s.reuseCount;else ++s.neuralCount;
        if(!metal4) {
            for(unsigned v=0;v<2;++v) {
                (reused[v]?s.reused[v]:s.neural[v]).push_back(t[v]);
                if(!reused[v])(index==0?s.reset[v]:s.full[v]).push_back(t[v]);
            }
            if(reused[0])s.reuseRatios.push_back(t[1]/t[0]);
            else{s.ratios.push_back(t[1]/t[0]);if(index)s.fullRatios.push_back(t[1]/t[0]);}
        }
    }
    auto rows=[NSMutableArray new];
    for(size_t i=0;i<list.size();++i) {
        auto &s=states[i];const bool finalIdentical=identical(queue,s);
        require(finalIdentical || tensorPre,list[i].name+": final output/history/recurrent/exposure differ");++s.verified;
        if(metal4)std::printf("%-10s Metal 4: neural pairs %u, reused %u, byte-identical checks %u\n",list[i].name.c_str(),s.neuralCount,s.reuseCount,s.verified);
        else std::printf("%-10s neural median: %.3f -> %.3f ms; neural pairs %u, reused %u, byte-identical checks %u\n",list[i].name.c_str(),median(s.neural[0]),median(s.neural[1]),s.neuralCount,s.reuseCount,s.verified);
        [rows addObject:@{@"model":fsr411::ns(list[i].name),@"byte_identical":@(finalIdentical),@"verified_frame_pairs":@(s.verified),
            @"neural_pairs":@(s.neuralCount),@"reused_pairs":@(s.reuseCount),@"mpp_features":@(s.view[1].mppFeatures),@"register_only_passes":@(s.view[1].mppFastPasses),
            @"neural_before_ms":numbers(s.neural[0]),@"neural_after_ms":numbers(s.neural[1]),@"full_before_ms":numbers(s.full[0]),@"full_after_ms":numbers(s.full[1]),
            @"reset_before_ms":numbers(s.reset[0]),@"reset_after_ms":numbers(s.reset[1]),@"reused_before_ms":numbers(s.reused[0]),@"reused_after_ms":numbers(s.reused[1]),
            @"neural_before_median_ms":metal4?[NSNull null]:@(median(s.neural[0])),@"neural_after_median_ms":metal4?[NSNull null]:@(median(s.neural[1])),
            @"full_before_median_ms":metal4?[NSNull null]:@(median(s.full[0])),@"full_after_median_ms":metal4?[NSNull null]:@(median(s.full[1])),
            @"neural_paired_change_percent":s.ratios.empty()?[NSNull null]:@((median(s.ratios)-1)*100),@"full_paired_change_percent":s.fullRatios.empty()?[NSNull null]:@((median(s.fullRatios)-1)*100),
            @"reuse_paired_change_percent":s.reuseRatios.empty()?[NSNull null]:@((median(s.reuseRatios)-1)*100)}];
    }
    NSDictionary *report=@{@"device":dev.name,@"scope":metal4?(tensorPre?@"Metal 4 state validation only (no timing)":@"Metal 4 byte-identity validation only (no timing)"):@"full frame command buffer, M5 INT8, serial interleaved A/B in one process",
        @"pre_tensor_projection":@(tensorPre),
        @"root":fsr411::ns(root),@"before_root":fsr411::ns(beforeRoot),@"render":@[@(rw),@(rh)],@"output":@[@(uw),@(uh)],@"rounds":@(rounds),@"warmup_cycles":@(warmups),@"frames_per_cycle":@(period),
        @"verify_every_frame":@(verifyEvery),@"production_timing":@(!metal4 && !verifyEvery),@"low_power_mode":@(NSProcessInfo.processInfo.lowPowerModeEnabled),
        @"thermal_state_start":@(thermalStart),@"thermal_state_end":@(NSProcessInfo.processInfo.thermalState),@"models":rows};
    NSError *e=nil;auto data=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:&e];require(data!=nil,fsr411::metal_error(e));
    require([data writeToFile:fsr411::ns(reportPath) options:NSDataWritingAtomic error:&e],fsr411::metal_error(e));std::printf("report: %s\n",reportPath.c_str());return 0;
} catch(const std::exception &e){std::fprintf(stderr,"fsr411_mpp_ab: %s\n",e.what());return 1;}}}

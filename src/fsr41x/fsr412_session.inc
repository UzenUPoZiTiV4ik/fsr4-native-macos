// SPDX-License-Identifier: MIT
// Model-specific loader within fsr411::Runtime. Resource lifetime, input
// conversion and Metal 3/4 synchronization use the common runtime.

// Shared tail of every session loader: build one manifest kernel entry into
// a PSO, attach optional literal tables and record resource bindings.
// `family`/`wgError` keep each route's established diagnostics. `descriptorPso`
// requests the explicit threadgroup descriptor (all Lite kernels, MPP-tuned
// 4.1.1 entries); otherwise the plain function-based pipeline is created.
bool load_kernel_entry(const std::string &dir,NSDictionary *entry,const std::string &stage,
                       const char *family,const std::string &wgError,Kernel &k,std::string &error,
                       bool descriptorPso=true) {
    k.preTensorProjection=[entry[@"experimental_pre_tensor_projection"] boolValue];
    if (k.preTensorProjection && (!supportsApple10_ || (stage!="pre" && stage!="pre_tile" && stage!="pre_tile_inline" && stage!="pre_rg"))) {
        error="Experimental tensor PRE requires Apple GPU family 10 and a PRE kernel";return false;
    }
    NSError *e=nil;
    NSString *file=entry[@"library"];
    if (![file isKindOfClass:NSString.class] || !file.length) {error="missing shader file: "+stage;return false;}
    NSString *path=ns(dir+"/"+utf8(file));
    id<MTLLibrary> lib=nil;
    if ([file.pathExtension isEqual:@"metal"]) {
        // The generated MSL has already been translated and reflected at
        // package time. Preserve the offline compiler's per-stage math policy.
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.languageVersion=(stage == "post_mpp" || k.preTensorProjection)
            ? MTLLanguageVersion4_0 : MTLLanguageVersion2_3;
        NSString *mode=entry[@"metal_math_mode"] ?: @"default";
        if ([mode isEqual:@"ordered-no-contract"]) {
            options.mathMode=MTLMathModeSafe;
            options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        } else if ([mode isEqual:@"relaxed-fastfn"]) {
            options.mathMode=MTLMathModeRelaxed;
            options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsFast;
        } else if (![mode isEqual:@"default"]) {
            error="unsupported runtime math mode: "+stage;return false;
        }
        // The scalar HLSL oracle needs offline -O0. Native passes replace it.
        if ([entry[@"metal_optimization"] isEqual:@"-O0"]) {
            error="diagnostic kernel requires offline compilation: "+stage;return false;
        }
        NSString *source=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
        if (source) lib=[device_ newLibraryWithSource:source options:options error:&e];
    } else {
        lib=[device_ newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    }
    if (!lib) {error=std::string(family)+" library "+stage+": "+metal_error(e);return false;}
    auto fn=lib?[lib newFunctionWithName:entry[@"entry"]]:nil;
    NSArray *wg=entry[@"wgsize"];if(wg.count!=3) {error=wgError;return false;}
    k.threads=MTLSizeMake([wg[0] unsignedIntValue],[wg[1] unsignedIntValue],[wg[2] unsignedIntValue]);
    if(descriptorPso) {
        MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
        descriptor.computeFunction=fn;
        descriptor.maxTotalThreadsPerThreadgroup=k.threads.width*k.threads.height*k.threads.depth;
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth=descriptor.maxTotalThreadsPerThreadgroup%32u==0;
        k.pso=fn?[device_ newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:&e]:nil;
    } else if(fn) k.pso=[device_ newComputePipelineStateWithFunction:fn error:&e];
    if(!k.pso) {error=std::string(family)+" pipeline "+stage+": "+metal_error(e);return false;}
    if(NSString *tables=entry[@"literal_tables"]) {
        NSData *bytes=[NSData dataWithContentsOfFile:ns(dir+"/"+utf8(tables))];
        if(!bytes.length) {error=std::string("missing ")+family+" shader table";return false;}
        k.literalTables=[device_ newBufferWithBytes:bytes.bytes length:bytes.length options:MTLResourceStorageModeShared];
        if(!k.literalTables) {error=std::string("cannot allocate ")+family+" shader table";return false;}
    }
    for(NSArray *a in entry[@"buffers"]) {
        KernelBuffer binding;
        binding.index=[a[0] unsignedIntegerValue];
        const std::string name=utf8(a[1]);
        if(!kernel_buffer_kind(stage,name,binding.kind)) {
            error=std::string(family)+" unknown buffer binding "+name+" in "+stage;
            return false;
        }
        k.buffers.push_back(binding);
    }
    for(NSArray *a in entry[@"textures"]) {
        KernelTexture binding;
        binding.index=[a[0] unsignedIntegerValue];
        const std::string name=utf8(a[1]);
        binding.kind=kernel_texture_kind(name);
        if(binding.kind==KernelTextureBinding::Unknown) {
            error=std::string(family)+" unknown texture binding "+name+" in "+stage;
            return false;
        }
        k.textures.push_back(binding);
    }
    for(NSArray *a in entry[@"samplers"])k.samplers.push_back([a[0] unsignedIntegerValue]);
    return true;
}

// Probe the same cooperative tensor shape compiled into this optional
// library. Any load, execution or layout failure leaves the old POST intact.
void load_wide_post(Session &s, const std::string &key, NSDictionary *entry) {
    if (!supportsApple10_ || ![entry isKindOfClass:NSDictionary.class] ||
        ![entry[@"library"] isEqual:@"post_wide.metallib"] ||
        ![entry[@"literal_tables"] isEqual:@"post_wide.bin"]) return;
    const std::string dir = buildDir_ + "/" + key;
    Kernel kernel;
    std::string detail;
    if (!load_kernel_entry(dir, entry, "post_wide", "Wide POST", "missing threads", kernel, detail) ||
        kernel.threads.width != 256 || kernel.threads.height != 1 || kernel.threads.depth != 1 ||
        kernel.pso.threadExecutionWidth != 32 || kernel.pso.maxTotalThreadsPerThreadgroup < 256 ||
        kernel.literalTables.length != (s.modelLite ? 512u : 640u) ||
        ![entry[@"literal_tables_sha256"] isEqual:ns(sha256_bytes(kernel.literalTables.contents,
                                                                 kernel.literalTables.length))]) return;
    NSError *error = nil;
    auto lib = [device_ newLibraryWithURL:[NSURL fileURLWithPath:ns(dir + "/post_wide.metallib")] error:&error];
    auto fn = [lib newFunctionWithName:@"wide_post_layout"];
    auto probe = fn ? [device_ newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!probe || probe.threadExecutionWidth != 32) return;
    auto layout = [device_ newBufferWithLength:512 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    auto queue = [device_ newCommandQueue];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    if (!layout || !enc) return;
    [enc setComputePipelineState:probe];
    [enc setBuffer:kernel.literalTables offset:0 atIndex:0];
    [enc setBuffer:kernel.literalTables offset:0 atIndex:1];
    [enc setBuffer:layout offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted &&
        wide_post_layout(static_cast<const uint32_t *>(layout.contents)))
        s.kernels.emplace("post_wide", std::move(kernel));
}

Session *ensure_lite_session(int tier,const Fsr4InputPrepared &p,const Options &o,Kernels kind,std::string &error) {
    const bool lossy=o.profile==Profile::Int8LiteLossy;
    if(o.temporalQuality) {error="Lite does not support legacy temporal quality";return nullptr;}
    if(o.newLook && (!lossy || o.neuralTileSize || o.colorspace!=0 || tier>2160)) {
        error="new-look requires whole-frame Lite Lossy with linear input up to 4K";return nullptr;
    }
    if(o.profile!=Profile::Int8Lite && !lossy) {error="FSR 4.1.2 requires a Lite profile";return nullptr;}
    const bool portable=kind!=Kernels::Reference;
    if(lossy && !portable) {error="Lite Lossy requires auto, native, scalar or SIMD, not the AMD reference backend";return nullptr;}
    if(o.neuralTileSize && (!lossy || !fsr412_tiling::valid_size(o.neuralTileSize))) {
        error="neural tile size is only valid for Lite Lossy (128..2048, power of two)";return nullptr;
    }
    const std::string key="fsr412_"+std::to_string(tier)+"_di"+std::to_string(p.depthReversed)
        +"_lm"+std::to_string(p.lowResMV)+"_jm"+std::to_string(p.jitteredMV)+"_cs"+std::to_string(o.colorspace)
        +"_ae"+std::to_string(p.autoExposure)+"_o"+std::to_string(o.optimize)
        +"_up"+std::to_string(o.ultraPerformance)+"_pc"+std::to_string(portable)
        +(lossy?"_lossy6":"")+(o.newLook?"_nl"+std::to_string(kLiteNewLookRevision):"")+(o.neuralTileSize?"_nt"+std::to_string(o.neuralTileSize):"")
        +(o.optimize && portable && o.colorspace==0?"_v5":"")+(o.pixelFix?"_px2":"");
    const std::string cacheKey=key+"_"+kernels_label(kind);
    auto existing=sessions_.find(cacheKey);if(existing!=sessions_.end())return existing->second.get();
    if(lossy && !sourceBundle_ && !run(@[@"python3",ns(root_+"/tools/fsr412/model_data.py"),@"--verify",@"--root",ns(root_)],error)) return nullptr;
    if(o.allowCompile && !run(@[@"python3",ns(root_+"/tools/fsr412/compile_fsr412.py"),@"--root",ns(root_),
        @"--builddir",ns(buildDir_),@"--outdir",ns(buildDir_+"/"+key),@"--res",ns(std::to_string(tier)),
        @"--depth-inverted",ns(std::to_string(p.depthReversed)),@"--low-res-mv",ns(std::to_string(p.lowResMV)),
        @"--jittered-mv",ns(std::to_string(p.jitteredMV)),@"--colorspace",ns(std::to_string(o.colorspace)),
        @"--auto-exposure",ns(std::to_string(p.autoExposure)),@"--optimize",ns(std::to_string(o.optimize)),
        @"--ultra-performance",o.ultraPerformance?@"1":@"0",@"--external-post-cnb",portable?@"1":@"0",
        @"--pixelization-fix",o.pixelFix?@"1":@"0",
        @"--lossy",lossy?@"1":@"0",@"--new-look",o.newLook?@"1":@"0",
        @"--neural-tile-size",ns(std::to_string(o.neuralTileSize))],error))return nullptr;
    auto manifest=json(buildDir_+"/"+key+"/bindings.json",error);
    const std::vector<std::string> order={"pre","pad0","pass1","pad1","pad1b","pass2","pad2","pass3","pad3","post"};
    if(!manifest || ![manifest[@"version"] isEqual:@"4.1.2"] || [manifest[@"order"] count]!=order.size()) {
        if(error.empty())error="missing FSR 4.1.2 INT8 Lite graph; import the supplied DLL and compile it";return nullptr;
    }
    for(size_t i=0;i<order.size();++i) if(utf8(manifest[@"order"][i])!=order[i]) {error="FSR 4.1.2 graph order mismatch";return nullptr;}
    if([manifest[@"external_post_cnb"] boolValue]!=portable) {error="FSR 4.1.2 POST cache ABI mismatch";return nullptr;}
    if([manifest[@"pixelization_fix"] boolValue]!=o.pixelFix) {error="FSR 4.1.2 pixelization-fix variant mismatch";return nullptr;}
    if([manifest[@"lossy"] boolValue]!=lossy || [manifest[@"neural_tile_size"] unsignedIntValue]!=o.neuralTileSize) {
        error="Lite temporal/tiling shader cache mismatch";return nullptr;
    }
    if([manifest[@"new_look"] boolValue]!=o.newLook ||
       (o.newLook && [manifest[@"new_look_revision"] unsignedIntValue]!=kLiteNewLookRevision)) {
        error="Lite new-look shader revision mismatch; rebuild the shader cache";return nullptr;
    }
    if(lossy && tier<=2160 && !o.ultraPerformance && [manifest[@"post_ct_bias_revision"] unsignedIntValue]!=1u) {
        error="Lite POST revision mismatch; rebuild the shader cache";return nullptr;
    }
    auto s=std::make_unique<Session>();s->key=cacheKey;s->tier=tier;s->modelLite=true;
    s->profile=o.profile;s->ultraPerformance=o.ultraPerformance;s->externalPostCnb=portable;
    s->retrainedWeights=[manifest[@"trained"] boolValue];
    s->neuralTileSize=o.neuralTileSize;
    s->liteCacheBytesPerPixel=[manifest[@"lossy_cache_bytes_per_pixel"] unsignedIntValue];
    if((lossy && tier<=2160 && s->liteCacheBytesPerPixel!=16u) ||
       ((!lossy || tier>2160) && s->liteCacheBytesPerPixel)) {
        error="Lite Lossy raw parameter cache ABI mismatch";return nullptr;
    }
    if(lossy && tier<=2160 && (!manifest[@"kernels"][@"pre_reuse"] || !manifest[@"kernels"][@"post_full"] || !manifest[@"kernels"][@"post_reuse"])) {
        error="missing Lite Lossy specialized pre_reuse/post_full/post_reuse stages";return nullptr;
    }
    s->splitAutoExposure=true;s->order=order;
    s->preparedColor=[manifest[@"prepared_color"] boolValue];
    if(s->preparedColor!=(o.optimize && portable && o.colorspace==0)) {error="FSR 4.1.2 input color cache ABI mismatch";return nullptr;}
    if(s->preparedColor && !manifest[@"kernels"][@"prepare_color"]) {error="missing FSR 4.1.2 prepared color stage";return nullptr;}
    s->postPixelsPerGroup=manifest[@"post_pixels_per_group"]?[manifest[@"post_pixels_per_group"] unsignedIntValue]:32;
    if(s->postPixelsPerGroup!=16 && s->postPixelsPerGroup!=32) {error="invalid FSR 4.1.2 POST dispatch";return nullptr;}
    const size_t expected=tier==1080?25027392u:tier==2160?99886528u:398707392u;
    s->scratchBytes=[manifest[@"scratch_bytes"] unsignedLongLongValue];
    if(s->scratchBytes!=expected) {error="FSR 4.1.2 scratch ABI mismatch";return nullptr;}
    const uint32_t w=tier*8u/9u,h=tier/2u;
    // POST reads the final tensor in plane C. Plane A is dead after pass 3,
    // so its beginning can hold the compact, borderless CNB result.
    s->scratchLayout={expected,uint64_t(w+2u)*(h+2u)*16u,0,uint64_t(w)*h*16u,expected,w,h,w*16u};
    s->postCnbAlias=portable;
    NSString *initializer=manifest[@"initializer"];
    if (sourceBundle_) initializer=ns(buildDir_+"/"+key+"/initializer.bin");
    if(![initializer isKindOfClass:NSString.class] || !initializer.isAbsolutePath) {error="missing FSR 4.1.2 initializer provenance";return nullptr;}
    NSData *init=[NSData dataWithContentsOfFile:initializer];
    if(init.length!=27392) {error="FSR 4.1.2 Lite initializer must be 27392 bytes";return nullptr;}
    const std::string initializerHash=sha256_bytes(init.bytes,init.length);
    NSString *expectedHash=ns(o.ultraPerformance?"4c57292d9963e82dec86134060eef0c2b66214cd1a31a9e9bc73739b5fe2d1d7"
        :"4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e");
    if(lossy && !o.ultraPerformance && tier<=2160) {
        auto receipt=json(root_+"/build/fsr412_lossy/import.json",error);
        if(!receipt) return nullptr;
        expectedHash=receipt[@"initializers"][@"initializers-lite-lossy.bin"];
        // Packaged builds cannot run model_data.py. Pin the same approved
        // initializer independently of the bundled receipt.
        if (sourceBundle_ && ![expectedHash isEqual:@"899dc09a238930f67742165d0c8f741150cc3ec83780198588256aaec655d981"]) {
            error="unexpected Lite Lossy initializer receipt";return nullptr;
        }
    }
    if(![expectedHash isKindOfClass:NSString.class] || ![expectedHash isEqual:ns(initializerHash)] ||
       (manifest[@"initializer_sha256"] && ![manifest[@"initializer_sha256"] isEqual:ns(initializerHash)])) {
        error="Lite initializer identity mismatch; reimport/rebuild this profile";return nullptr;
    }
    s->initializer=[device_ newBufferWithBytes:init.bytes length:init.length options:MTLResourceStorageModeShared];
    if(!s->initializer) {error="cannot allocate FSR 4.1.2 initializer";return nullptr;}
    if(portable) {
        if(!load_native(*s,o.allowCompile,kind,error))return nullptr;
        s->nativeSequence={{"pass1",{1,4}},{"pass2",{2}},{"pass3",{3}}};
        for(int n:{1,2,3,4,13})if(!s->native.count(n)) {error="incomplete FSR 4.1.2 native graph";return nullptr;}
    }
    NSDictionary *entries=manifest[@"kernels"];
    for(NSString *name in entries) {
        NSDictionary *entry=entries[name];Kernel k;const std::string stage=utf8(name);
        if (stage == "pre_rg" && (lossy || tier != 1080 || !s->preparedColor ||
                ![entry[@"experimental_pre_tensor_projection"] boolValue] || !entry[@"literal_tables"])) {
            error="invalid reduced-grid Lite PRE";return nullptr;
        }
        if (stage == "post_wide") {
            if (kind == Kernels::Mpp && mpp_tuning_enabled() && !lossy && s->preparedColor &&
                !o.ultraPerformance && !o.pixelFix && tier <= 2160) load_wide_post(*s, key, entry);
            continue;
        }
        k.tensorSlot=entry[@"tensor_slot"]?[entry[@"tensor_slot"] intValue]:-1;
        if([entry[@"tile"] count]==2) {k.tileX=[entry[@"tile"][0] unsignedIntValue];k.tileY=[entry[@"tile"][1] unsignedIntValue];}
        if((stage.rfind("pad",0)==0 || stage.rfind("pass",0)==0) && (k.tensorSlot<0 || k.tensorSlot>=9 || !k.tileX || !k.tileY)) {
            error="invalid FSR 4.1.2 dispatch geometry: "+stage;return nullptr;
        }
        if(portable && s->nativeSequence.count(stage)) {s->kernels.emplace(stage,std::move(k));continue;}
        if(!load_kernel_entry(buildDir_+"/"+key,entry,stage,"FSR 4.1.2",
                             "missing FSR 4.1.2 threadgroup size",k,error))return nullptr;
        s->kernels.emplace(stage,std::move(k));
    }
    for(const auto &name:order)if(!s->kernels.count(name)) {error="incomplete FSR 4.1.2 graph: "+name;return nullptr;}
    for (NSString *stage in @[@"pre_tile", @"pre_reuse_tile"]) {
        NSDictionary *tile = entries[stage];
        if (!tile) continue;
        const unsigned side = [tile[@"tile_side"] unsignedIntValue];
        if (!s->preparedColor || side != 16) {error="invalid FSR 4.1.2 tiled PRE";return nullptr;}
        s->preTileSide = side;
    }
    if(NSDictionary *tile=entries[@"post_tile"] ?: entries[@"post_full_tile"] ?: entries[@"post_reuse_tile"]) {
        // The tiled POST reads every colour tap through one threadgroup tile.
        const unsigned side=[tile[@"tile_side"] unsignedIntValue];
        if(!s->preparedColor || side<8 || side>40) {error="invalid FSR 4.1.2 tiled POST";return nullptr;}
        s->postTileSide=side;
    }
    for(const char *name:{"ae","ae_finalize","rcas"})if(!s->kernels.count(name)) {error="missing FSR 4.1.2 exposure/sharpening stage";return nullptr;}
    auto result=s.get();sessions_.emplace(cacheKey,std::move(s));return result;
}

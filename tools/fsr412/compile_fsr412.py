#!/usr/bin/env python3
"""Compile the local FSR 4.1.2 INT8 Lite shader inventory to Metal.

The inventory is generated from the supplied Vulkan driver bytes by the REA
research pass.  It contains only content addressed SPIR-V translations; this
tool never loads the driver. Native MPP operators use the same manifest and
scratch ABI. Optimized linear variants share a float32 input-color transform
between PRE and POST, without changing the neural or temporal graph.
--pixelization-fix widens POST's current-frame filter where history is rejected.
"""
from __future__ import annotations

import argparse, fcntl, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fsr411.input_sanitize import REVISION as INPUT_SANITIZE_REVISION
from fsr412.optimization import (
    REVISION, POST_TILE_SIDE, POST_WIDE_SIDE, input_color_cache, color_cache_source,
    direct_color_tile, pixelization_fix, ct2d_float_dot, post_color_tile, post_exposure, pre_quad_routing,
)
from fsr412.model_data import initializer_for, patch_post_tail, load_lossy_initializer, patch_post_biases_by_tap
from fsr412.pre_convolution import pre_literal_convolution
from fsr412.pre_opt import PRE_TILE_SIDE, PRE_WIDE_SIDE, pre_exposure, pre_tile, reduced_grid_pre, register_pre_tile
from fsr412.new_look import REVISION as NEW_LOOK_REVISION
from fsr412.post_mpp import lower_projection
from common.hlsl_parse import balanced_end, argument_list

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "tools" / "fsr412" / "shader_catalog.json"


def run(cmd, cwd=None):
    p = subprocess.run([str(x) for x in cmd], cwd=cwd, capture_output=True)
    if p.returncode:
        raise RuntimeError((p.stdout + p.stderr).decode(errors="replace")[-12000:])
    return p.stdout


def pick(rows, stage, tier, opts):
    c = [x for x in rows if x.get("stage") == stage and x.get("tier") == tier]
    if stage == "pre":
        # Output-resolution motion does not dilate depth, so its inversion
        # flag is unused. Nonlinear color does not use exposure. The REA
        # catalog records these absent operations as null, not another value.
        c = [x for x in c if all(x.get(name) is None or x[name] == opts[flag]
             for name,flag in (("depth_inverted","di"),("low_res_mv","lm"),("jittered_mv","jm"),
                               ("colorspace","cs"),("auto_exposure","ae")))]
    elif stage == "post":
        c = [x for x in c if x.get("colorspace") == opts["cs"] and
             (x.get("auto_exposure") is None or x.get("auto_exposure") == opts["ae"])]
        c = [x for x in c if x.get("preset") == ("ultraperformance" if opts["up"] else "normal")]
    elif stage in ("pass1", "pass2", "pass3"):
        c = [x for x in c if x.get("preset") == ("ultraperformance" if opts["up"] else "normal")]
    if not c:
        raise RuntimeError(f"no FSR4.1.2 inventory shader for {stage}, tier {tier}, {opts}")
    # Duplicate entries are distinct compiler containers but identical stage
    # contracts. Pick the first content identity deterministically.
    return sorted(c, key=lambda x: (x["sha256"], x["offset"]))[0]


def source_for(row):
    p = ROOT / "build" / "fsr412_model" / "lite-shaders" / (row["sha256"] + ".metal")
    if not p.exists():
        p = ROOT / "build" / "fsr412_research" / "vk" / "lite" / (row["sha256"] + ".metal")
    if not p.exists():
        raise RuntimeError(f"missing decompressed source: {p}")
    return p


def support_bundle(root, builddir, colorspace, auto_exposure, source_only=False):
    # AE/RCAS have no Lite neural coefficients. Use the matching color space
    # and the split exposure ABI; a clean build can compile these three alone.
    names = ("ae", "ae_finalize", "rcas")
    for path in sorted(builddir.glob("fsr411_1080_*/bindings.json")):
        try:
            manifest = json.loads(path.read_text())
            if manifest.get("colorspace") != colorspace or manifest.get("auto_exposure") != auto_exposure or manifest.get("auto_exposure_dispatches") != 2:
                continue
            if manifest.get("input_sanitize_revision") != INPUT_SANITIZE_REVISION:
                continue
            suffix = ".metal" if source_only else ".metallib"
            libraries = [path.parent / manifest["kernels"][name]["library"] for name in names]
            if all(file.suffix == suffix and file.is_file() for file in libraries):
                return path.parent, manifest
        except (OSError, ValueError, KeyError):
            continue
    command = [sys.executable, root / "tools/fsr411/compile_fsr411.py", "--root", root,
               "--builddir", builddir, "--res", "1080", "--colorspace", str(colorspace),
               "--auto-exposure",str(auto_exposure),
               "--optimize", "1", "--profile", "exact-fast", "--only", *names]
    if source_only:
        command.append("--source-only")
    result = json.loads(run(command))
    path = Path(result["dir"]) / "bindings.json"
    return path.parent, json.loads(path.read_text())


def external_post_cnb(text: str, tier: int) -> str:
    """Replace only the POST CNB with a native-produced INT8 cache read.

    The four packed variables are the ABI between the CNB residual and the
    final CT2D/filter.  A compact native tensor at scratch byte zero stores
    precisely those sixteen bytes per half-resolution pixel.  The selected
    shader's CT2D, temporal resolve and output transfer remain in place.
    """
    body = text.index("\n{", text.index("kernel void"))
    # This coordinate is the original POST thread's half-resolution pixel.
    start = re.search(r"^        int4 _\d+ = int4\(int\((_[0-9]+)\.x\), int\(\1\.y\), 0, 0\);", text[body:], re.M)
    if not start:
        raise ValueError("POST CNB coordinate boundary not found")
    begin=body+start.start(); coordinate=start[1]
    packed=list(re.finditer(r"^        uint (_\d+) = \(\(\(uint\(clamp\(_\d+\.x, -128, 127\)\).*;\n",text[begin:],re.M))
    if len(packed)<4:
        raise ValueError("POST CNB packed output boundary not found")
    tail=packed[-4:]
    end=begin+tail[-1].end()
    stride=(tier*8//9)*16
    replacement=(f"        // Native POST-CNB cache, compact NHWC INT8 at scratch byte zero.\n"
                 f"        uint fsr412CacheWord = ({coordinate}.y * {stride}u + {coordinate}.x * 16u) >> 2u;\n")
    replacement += "".join(f"        uint {m[1]} = ScratchBuffer._m0[fsr412CacheWord + {i}u];\n" for i,m in enumerate(tail))
    return text[:begin]+replacement+text[end:]


def _call_span(text: str, open_paren: int) -> tuple[int, str]:
    """Return the argument list of the call whose '(' is at open_paren."""
    end = balanced_end(text, open_paren, message="unbalanced SPIR-V pow call")
    return end + 1, text[open_paren + 1:end]


_TRANSFER_POW_EXPONENTS = frozenset({
    "float3(0.0126833133399486541748046875)", # RemovePQ 1/m2
    "float3(0.1593017578125)",                # ApplyPQ m1
    "float3(0.4166666567325592041015625)",    # ApplySRGB 1/2.4
    "float3(2.400000095367431640625)",        # RemoveSRGB 2.4
    "float3(6.277394771575927734375)",        # RemovePQ 1/m1
    "float3(78.84375)",                       # ApplyPQ m2
})


def signed_square(text: str) -> str:
    """Replace every `powr(x, 2.0)` with a multiply.

    SPIR-V Pow with a constant exponent 2 becomes Metal `powr`, whose base
    must be nonnegative, while AMD's DXIL lowers the same source to `fmul`.
    The 4.1.2 PRE colour-distance feature squares signed chroma differences,
    so a negative base returns NaN on Metal and corrupts the temporal colour
    feature the network uses to separate current colour from stale history.
    The 4.1.1 path fixes the same expression in its HLSL sources; this is the
    equivalent correction for the translated SPIR-V. Nonnegative sRGB/PQ
    transfer-curve exponents are preserved verbatim.
    """
    result, cursor = [], 0
    while True:
        found = text.find("powr(", cursor)
        if found < 0:
            result.append(text[cursor:]); break
        end, arguments = _call_span(text, found + len("powr"))
        parts = argument_list(arguments)
        if len(parts) != 2:
            raise ValueError("unrecognized SPIR-V pow call")
        base, exponent = parts[0].strip(), parts[1].strip()
        result.append(text[cursor:found])
        if exponent in ("2.0", "2"):
            result.append(f"(({base}) * ({base}))")
        elif exponent in _TRANSFER_POW_EXPONENTS:
            result.append(text[found:end])
        else:
            raise ValueError(f"unexpected SPIR-V pow exponent {exponent!r}")
        cursor = end
    return "".join(result)


def compile_source(text: str, out: Path, source_only=False, std="macos-metal2.3"):
    generated = out.with_suffix(".metal")
    generated.write_text(text)
    return generated, stage_library(out, source_only, std)


def stage_library(out, source_only, std="macos-metal2.3"):
    source = out.with_suffix(".metal")
    if source_only:
        return source
    air = out.with_suffix(".air")
    lib = out.with_suffix(".metallib")
    run(["xcrun", "metal", "-std=" + std, "-O3", "-c", source, "-o", air])
    run(["xcrun", "metallib", air, "-o", lib])
    return lib


def compile_metal(src: Path, out: Path, entry: str, external: bool = False, tier: int = 1080, prepared=False, stage="", pixel_fix=False,
                  lossy=False, low_res_mv=True, depth_inverted=False, initializer=None, base_initializer=None, receipt=None, new_look=False, source_only=False):
    text = src.read_text()
    is_post = stage in ("post", "post_full", "post_reuse")
    if external:
        text = external_post_cnb(text, tier)
    if lossy and stage in ("post", "post_full") and initializer is not None:
        text = patch_post_tail(text, base_initializer, initializer)
    text = re.sub(r"kernel\s+void\s+(\w+)(\s*\()", r"kernel void fsr412_\1\2", text, count=1)
    text = text.replace(".xyzz, uint2", ".xyzx, uint2")
    text = signed_square(text)
    variants = {}
    if prepared and not lossy and stage == "pre" and low_res_mv and not pixel_fix:
        variants["pre_rg_direct"] = pre_literal_convolution(reduced_grid_pre(text), base_initializer)
    if prepared and stage in ("pre", "pre_reuse", "post", "post_full", "post_reuse"):
        text, formula = input_color_cache(text, 9 if is_post else 4)
        if stage == "pre":
            (out.parent / "prepare_color.metal").write_text(color_cache_source(text, formula))
    if lossy:
        from fsr412.lossy_shaders import apply_lossy_pre, apply_lossy_post
        if stage in ("pre", "pre_reuse"):
            text = apply_lossy_pre(text, tier, low_res_mv=bool(low_res_mv), depth_inverted=bool(depth_inverted), reuse_only=stage == "pre_reuse", new_look=new_look)
        elif is_post:
            post_mode = "unified" if stage == "post" else ("full" if stage == "post_full" else "reuse")
            text = apply_lossy_post(text, tier, new_look=new_look, mode=post_mode)
            if stage in ("post", "post_full") and initializer is not None and receipt is not None:
                text = patch_post_biases_by_tap(text, initializer, receipt)
    if pixel_fix and stage == "post" and not lossy:
        text = pixelization_fix(text)
    if prepared and stage in ("pre", "pre_reuse"):
        text = pre_exposure(text, skip_roundtrip=lossy)
    if is_post and (prepared or lossy):
        text = post_exposure(text)
    if prepared and stage in ("post", "post_full"):
        text = ct2d_float_dot(text)

    # Retain the cached path for ratios outside the tile and for older GPUs.
    if prepared and not lossy and stage in ("pre", "post"):
        if stage == "pre":
            routed = pre_quad_routing(text, direct=True)
            tiled = pre_tile(routed)
            wide = pre_tile(routed, side=PRE_WIDE_SIDE)
        else:
            tiled = post_color_tile(text)
            wide = post_color_tile(text, side=POST_WIDE_SIDE)
        for suffix, tile in (("_wide", wide), ("_direct", tiled)):
            direct = direct_color_tile(tile, formula)
            variants[stage + suffix] = pre_literal_convolution(direct, base_initializer) if stage == "pre" else direct
    if prepared and stage == "pre":
        text = pre_quad_routing(text)
    generated, lib = compile_source(text, out, source_only)
    return generated, lib, variants


def reflect_bindings(src: str, entry: str):
    m = re.search(r"kernel\s+void\s+" + re.escape(entry) + r"\s*\((.*?)\)\s*\{", src, re.S)
    if not m:
        raise RuntimeError(f"missing generated kernel {entry}")
    args = m.group(1); bufs=[]; tex=[]; sam=[]
    for z in re.finditer(r"\b([A-Za-z_]\w*)\s*\[\[(buffer|texture|sampler)\((\d+)\)\]\]", args):
        item=[int(z[3]), z[1]]
        if z[2]=="buffer": bufs.append(item)
        elif z[2]=="texture": tex.append(item)
        else: sam.append(item)
    # SPIR-V inventory carries the authoritative workgroup dimensions.
    return bufs, tex, sam


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=str(ROOT)); ap.add_argument("--builddir",default="build")
    ap.add_argument("--outdir",default=None); ap.add_argument("--res",type=int,choices=(1080,2160,4320),default=1080)
    ap.add_argument("--depth-inverted",type=int,choices=(0,1),default=0); ap.add_argument("--low-res-mv",type=int,choices=(0,1),default=1)
    ap.add_argument("--jittered-mv",type=int,choices=(0,1),default=0); ap.add_argument("--colorspace",type=int,choices=(0,1,2,3),default=0)
    ap.add_argument("--auto-exposure",type=int,choices=(0,1),default=0); ap.add_argument("--optimize",type=int,choices=(0,1),default=0)
    ap.add_argument("--ultra-performance",type=int,choices=(0,1),default=0); ap.add_argument("--external-post-cnb",type=int,choices=(0,1),default=0)
    ap.add_argument("--pixelization-fix","--hair-fix",dest="pixelization_fix",type=int,choices=(0,1),default=0)
    ap.add_argument("--lossy",type=int,choices=(0,1),default=0)
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument("--new-look",type=int,choices=(0,1),default=0)
    ap.add_argument("--neural-tile-size",type=int,choices=(0,128,256,512,1024,2048),default=0)
    a=ap.parse_args(); root=Path(a.root).resolve(); bdir=Path(a.builddir).resolve()
    if a.lossy and not a.external_post_cnb:
        raise ValueError("Lite Lossy requires the native/scalar/SIMD external CNB path")
    if a.lossy and a.pixelization_fix:
        raise ValueError("the pixelization fix patches the ordinary Lite POST; Lite Lossy keeps the release POST")
    if a.neural_tile_size and not a.lossy:
        raise ValueError("neural tiling is only supported by Lite Lossy")
    if a.new_look and (not a.lossy or a.colorspace != 0 or a.neural_tile_size or a.res > 2160):
        raise ValueError("new-look requires whole-frame Lite Lossy, linear input and a tier up to 2160")
    preset="ultraperformance" if a.ultra_performance else "normal"
    profile="int8-lite-lossy" if a.lossy else "int8-lite"
    init,initializer,trained=initializer_for(root,a.res,preset,profile)
    receipt=load_lossy_initializer(root)[2] if trained else None
    base_init,base_initializer,_=initializer_for(root,a.res,preset,"int8-lite")
    lossy_active=bool(a.lossy and a.res<=2160)
    prepared=bool(a.optimize and a.external_post_cnb and a.colorspace==0)
    key=f"fsr412_{a.res}_di{a.depth_inverted}_lm{a.low_res_mv}_jm{a.jittered_mv}_cs{a.colorspace}_ae{a.auto_exposure}_o{a.optimize}_up{a.ultra_performance}_pc{a.external_post_cnb}"
    if a.lossy:
        key += "_lossy6"
    if a.new_look:key+=f"_nl{NEW_LOOK_REVISION}"
    if a.neural_tile_size:key+=f"_nt{a.neural_tile_size}"
    if prepared: key+=f"_v{REVISION}"
    if a.pixelization_fix: key+="_px2"
    out=Path(a.outdir).resolve() if a.outdir else bdir/key; out.mkdir(parents=True,exist_ok=True)
    lock=(out/".compile.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=json.loads(CATALOG.read_text())["shaders"]
    opts={"di":a.depth_inverted,"lm":a.low_res_mv,"jm":a.jittered_mv,"cs":a.colorspace,"ae":a.auto_exposure,"up":a.ultra_performance}
    order=["pre","pad0","pass1","pad1","pad1b","pass2","pad2","pass3","pad3","post"]
    selected={stage:pick(rows,stage,a.res,opts) for stage in order}
    support_dir,support_manifest=support_bundle(root,bdir,a.colorspace,a.auto_exposure,a.source_only)
    digest=hashlib.sha256(json.dumps(vars(a),sort_keys=True).encode())
    extra=[init,Path(__file__).with_name("model_data.py"),Path(__file__).with_name("pre_opt.py"),Path(__file__).with_name("pre_convolution.py")]
    if a.lossy:extra += [Path(__file__).with_name("lossy_shaders.py"),Path(__file__).with_name("lossy_weights.py"),
        root/"build/fsr412_lossy/import.json",root/"src/fsr41x/fsr412_neural_tile.h",Path(__file__).with_name("neural_tiling.py")]
    if a.new_look:extra.append(Path(__file__).with_name("new_look.py"))
    for path in [Path(__file__),Path(__file__).with_name("optimization.py"),Path(__file__).with_name("post_mpp.py"),CATALOG,*extra,
                 *[source_for(row) for row in selected.values()],
                 *[support_dir/support_manifest["kernels"][s]["library"] for s in ("ae","ae_finalize","rcas")]]:
        digest.update(path.read_bytes())
    digest.update(b"runtime-msl" if a.source_only else run(["xcrun","metal","--version"]))
    fingerprint=digest.hexdigest()
    manifest_path=out/"bindings.json"
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous.get("source_hash")==fingerprint and all(
                (out/k["library"]).is_file() and (not k.get("literal_tables") or (out/k["literal_tables"]).is_file())
                for k in previous.get("kernels",{}).values()):
            print(json.dumps({"dir":str(out),"key":key,"version":"4.1.2","model":"int8-lite","cached":True}))
            return
    kernels={}; tensor_slot={"pad0":0,"pass1":0,"pad1":2,"pad1b":3,"pass2":3,"pad2":4,"pass3":4,"pad3":5}
    for stage in order:
        row=selected[stage]
        src=source_for(row); base=out/stage
        generated,lib,variants=compile_metal(src,base,row["entry"],stage=="post" and bool(a.external_post_cnb),a.res,prepared,stage,bool(a.pixelization_fix),
            lossy=lossy_active,low_res_mv=a.low_res_mv,depth_inverted=a.depth_inverted,
            initializer=initializer if trained else None,base_initializer=base_initializer,receipt=receipt,new_look=bool(a.new_look), source_only=a.source_only)
        entry="fsr412_"+row["entry"]
        bufs,tex,sam=reflect_bindings(generated.read_text(),entry)
        info={"stage":stage,"entry":entry,"library":lib.name,"wgsize":row.get("wgsize",[256,1,1]),"buffers":bufs,"textures":tex,"samplers":sam,"source_sha256":row["sha256"]}
        if stage in tensor_slot:
            info["tensor_slot"]=tensor_slot[stage]
            info["tile"]=[32,4] if stage=="pass1" else [64,1]
        elif stage=="pre":info["tile"]=[16,16]
        elif stage=="post":info["tile"]=[16,16]; info["post_pixels_per_group"]=32
        kernels[stage]=info
        for name, source in variants.items():
            if a.lossy:
                continue
            _, library = compile_source(source, out / name, a.source_only)
            buffers, textures, samplers = reflect_bindings(source, entry)
            side = {
                "pre_direct": PRE_TILE_SIDE,
                "post_direct": POST_TILE_SIDE,
                "pre_wide": PRE_WIDE_SIDE,
                "post_wide": POST_WIDE_SIDE,
            }.get(name, 0)
            kernels[name] = dict(info, stage=name, library=library.name, tile_side=side,
                                 buffers=buffers, textures=textures, samplers=samplers)
            if name in ("post_direct", "post_wide") and not a.pixelization_fix:
                # Optional Metal 4 twin. The host checks the GPU before using it.
                source, weights = lower_projection(source)
                (out / "post_projection.bin").write_bytes(weights)
                twin = name + "_mpp"
                _, library = compile_source(source, out / twin, a.source_only, "metal4.0")
                kernels[twin] = dict(kernels[name], stage=twin, library=library.name,
                                     buffers=reflect_bindings(source, entry)[0], literal_tables="post_projection.bin")
        if stage == "post" and prepared:
            # Same POST with its colour taps read from a threadgroup tile;
            # the host selects it when the tile covers every tap.
            _, library = compile_source(post_color_tile(generated.read_text()), out / "post_tile", a.source_only)
            kernels["post_tile"] = dict(info, stage="post_tile", library=library.name, tile_side=POST_TILE_SIDE)
    if lossy_active:
        row = selected["pre"]
        base = out / "pre_reuse"
        generated, lib, _ = compile_metal(
            source_for(row), base, row["entry"], False, a.res, prepared, "pre_reuse", False,
            lossy=True, low_res_mv=a.low_res_mv, depth_inverted=a.depth_inverted, new_look=bool(a.new_look), source_only=a.source_only,
        )
        entry = "fsr412_" + row["entry"]
        buffers, textures, samplers = reflect_bindings(generated.read_text(), entry)
        kernels["pre_reuse"] = {
            "stage": "pre_reuse",
            "entry": entry,
            "library": lib.name,
            "wgsize": row.get("wgsize", [256, 1, 1]),
            "buffers": buffers,
            "textures": textures,
            "samplers": samplers,
            "source_sha256": row["sha256"],
        }
        post_row = selected["post"]
        for spec_stage in ("post_full", "post_reuse"):
            spec_base = out / spec_stage
            spec_gen, spec_lib, _ = compile_metal(
                source_for(post_row), spec_base, post_row["entry"], bool(a.external_post_cnb), a.res, prepared, spec_stage, False,
                lossy=True, low_res_mv=a.low_res_mv, depth_inverted=a.depth_inverted,
                initializer=initializer if trained else None, base_initializer=base_initializer, receipt=receipt, new_look=bool(a.new_look), source_only=a.source_only,
            )
            spec_entry = "fsr412_" + post_row["entry"]
            sb, st, ss = reflect_bindings(spec_gen.read_text(), spec_entry)
            spec_info = {
                "stage": spec_stage,
                "entry": spec_entry,
                "library": spec_lib.name,
                "wgsize": post_row.get("wgsize", [256, 1, 1]),
                "buffers": sb,
                "textures": st,
                "samplers": ss,
                "source_sha256": post_row["sha256"],
                "tile": [16, 16],
                "post_pixels_per_group": 32,
            }
            kernels[spec_stage] = spec_info
            if prepared:
                tiled_stage = spec_stage + "_tile"
                _, library = compile_source(post_color_tile(spec_gen.read_text()), out / tiled_stage, a.source_only)
                kernels[tiled_stage] = dict(spec_info, stage=tiled_stage, library=library.name, tile_side=POST_TILE_SIDE)
    if prepared:
        for stage in ("pre", "pre_reuse"):
            if stage in kernels:
                register_pre_tile(kernels, out, stage, lambda text, path: compile_source(text, path, a.source_only))
        base=out/"prepare_color"
        kernels["prepare_color"]={"stage":"prepare_color","entry":"fsr412_prepare_color","library":stage_library(base,a.source_only).name,
            "wgsize":[16,16,1],"buffers":[[0,"MLSR_Optimized_Constants"]],"textures":[[0,"r_input_color"],[1,"r_auto_exposure_texture"],[2,"rw_prepared_color"]],"samplers":[]}
    for name in ("ae","ae_finalize","rcas"):
        entry=support_manifest["kernels"][name]
        for field in ("library","literal_tables"):
            if entry.get(field): shutil.copyfile(support_dir/entry[field],out/entry[field])
        kernels[name]=entry
    scratch={1080:25027392,2160:99886528,4320:398707392}[a.res]
    cache_bytes=0
    if lossy_active:
        from fsr412.lossy_shaders import CACHE_BYTES_PER_PIXEL
        cache_bytes=CACHE_BYTES_PER_PIXEL
    manifest={"version":"4.1.2","model":profile,"profile":profile,"key":key,"source_hash":fingerprint,"optimization_revision":REVISION,
        "prepared_color":prepared,"post_ct_bias_revision":1 if trained else 0,
        "pixelization_fix":bool(a.pixelization_fix),"lossy":bool(a.lossy),"lossy_active":lossy_active,"trained":trained,
        "neural_tile_size":a.neural_tile_size,"lossy_cache_bytes_per_pixel":cache_bytes,
        "new_look":bool(a.new_look),"new_look_revision":NEW_LOOK_REVISION if a.new_look else 0,
        "order":order,"kernels":kernels,"scratch_bytes":scratch,"initializer":str(init.resolve()),
        "initializer_sha256":hashlib.sha256(initializer).hexdigest(),"external_post_cnb":bool(a.external_post_cnb),"post_pixels_per_group":32,"geometry":{"pre":{"kind":"pre","tile":[16,16],"threads":[256,1,1]},"post":{"kind":"post","tile":[16,16],"threads":[256,1,1]}}}
    temporary=out/f".bindings.{os.getpid()}.json"
    temporary.write_text(json.dumps(manifest,indent=2)+"\n")
    temporary.replace(manifest_path)
    print(json.dumps({"dir":str(out),"key":key,"version":"4.1.2","model":"int8-lite","stages":len(kernels)}))

if __name__=="__main__":main()

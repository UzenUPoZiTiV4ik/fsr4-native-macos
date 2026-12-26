# SPDX-License-Identifier: MIT
"""Keep invalid input colour out of FSR 4.1.1's network and temporal state.

Applied to the generated include tree only, after every other source
transform and the portability fixes. The imported HLSL stays unchanged.

Input colour enters the graph through three functions. Each one is guarded
inside its body, so no pass, texture or extra read is added:

  PRE   LoadInputColor       mlsr_optimized_includes.hlsli
  POST  ApplyMuLaw411        post_rev_411*.hlsl, every derived POST variant
  AE    SpdLoadSourceImage   ae_tiles.hlsl / ae_finalize.hlsl

The POST guard sits in the function definition on purpose: the derived POST
variants (dense, direct, RCAS history, MPP) are generated from the already
written POST and match its `ApplyMuLaw411(r_input_color[pc], exposure)` call
sites verbatim.

Policy, per channel: values in [0, 65000] pass bit for bit, finite values
above 65000 clamp to 65000, and negative, NaN and infinite values become 0.
D3D's maxNum/minNum already drop NaN in max(x, 0); Metal's max and clamp are
undefined for NaN, and a fast-math compiler may remove isnan/isinf. The test
is therefore an unsigned compare of the IEEE bit pattern: [+0, 65000] is
exactly [0, 0x477DE800], and every other pattern has the sign bit set or a
larger magnitude.

POST's history store gets a finite-only guard. History is the one float
state that feeds itself, so a single invalid texel would otherwise spread
through PRE's bilinear Catmull-Rom taps on every later frame. Every finite
value, including values outside the input range, is stored unchanged.
"""

import re

# FSR 4.1.2 borrows the auto-exposure kernels from any finished 4.1.1 build and
# checks this number, so a cache made before the guards is not picked up.
REVISION = 1

MARKER = "FSR411_INPUT_SANITIZE"

HELPERS = """#ifndef FSR411_INPUT_SANITIZE
#define FSR411_INPUT_SANITIZE
// fsr4-mac: IEEE bit patterns of [+0, 65000] are the unsigned range
// [0, 0x477DE800]. Negative, NaN and infinite channels become 0 and finite
// channels above 65000 clamp. Integer compares survive Metal fast math.
float3 Fsr411SanitizeColor(float3 color)
{
    const uint3 bits = asuint(color);
    return float3(bits.x <= 0x477DE800u ? color.x : (bits.x < 0x7F800000u ? 65000.0f : 0.0f),
                  bits.y <= 0x477DE800u ? color.y : (bits.y < 0x7F800000u ? 65000.0f : 0.0f),
                  bits.z <= 0x477DE800u ? color.z : (bits.z < 0x7F800000u ? 65000.0f : 0.0f));
}

// Temporal state only: NaN and infinite channels become 0, every finite
// value is stored unchanged.
float3 Fsr411FiniteColor(float3 color)
{
    const uint3 exponent = asuint(color) & 0x7F800000u;
    return float3(exponent.x == 0x7F800000u ? 0.0f : color.x,
                  exponent.y == 0x7F800000u ? 0.0f : color.y,
                  exponent.z == 0x7F800000u ? 0.0f : color.z);
}
#endif

"""

SANITIZE_CALL = "Fsr411SanitizeColor("

PRE_SIGNATURE = "float3 LoadInputColor(int2 iPxPos)"
PRE_BEFORE = "float3 inputColor = r_input_color[iPxPos].rgb;"
PRE_AFTER = "float3 inputColor = Fsr411SanitizeColor(r_input_color[iPxPos].rgb);"

AE_SIGNATURE = "FfxFloat32x4 SpdLoadSourceImage(FfxFloat32x2 iPxPos, FfxUInt32 slice)"
AE_BEFORE = "float3 loaded = r_input_color[cpos].rgb;"
AE_AFTER = "float3 loaded = Fsr411SanitizeColor(r_input_color[cpos].rgb);"

POST_SIGNATURE = "float3 ApplyMuLaw411(float3 x, float exposure)"
POST_OPENING = re.compile(r"^" + re.escape(POST_SIGNATURE) + r"[ \t]*\n\{[ \t]*\n", re.M)
POST_GUARD = "    x = Fsr411SanitizeColor(x);\n"
POST_CALL = "ApplyMuLaw411("

HISTORY_BEFORE = "rw_history_color[tid] = res;"
HISTORY_AFTER = "rw_history_color[tid] = Fsr411FiniteColor(res);"

COLOR_READ = "r_input_color["
HISTORY_WRITE = "rw_history_color["


def _guard(text, before, after, what):
    """Replace one pinned expression; accept the already guarded form."""
    if text.count(before) == 0 and text.count(after) == 1:
        return text
    if text.count(before) != 1 or text.count(after) != 0:
        raise ValueError("unrecognized FSR 4.1.1 " + what)
    return text.replace(before, after)


def _with_helpers(text, signature):
    """Define the helpers once, directly above their first user."""
    if MARKER in text:
        return text
    if text.count(signature) != 1:
        raise ValueError("unrecognized FSR 4.1.1 colour entry point: " + signature)
    start = text.index(signature)
    if start and text[start - 1] != "\n":
        raise ValueError("FSR 4.1.1 colour entry point is not a definition: " + signature)
    return text[:start] + HELPERS + text[start:]


def _post_body(text):
    """Offset of ApplyMuLaw411's first statement, or -1 without one definition."""
    openings = list(POST_OPENING.finditer(text))
    return openings[0].end() if len(openings) == 1 else -1


def _post_guarded(text):
    body = _post_body(text)
    return body != -1 and text.startswith(POST_GUARD, body) and text.count(POST_GUARD) == 1


def _guard_post(text):
    """Sanitize ApplyMuLaw411's argument; its call sites stay verbatim."""
    if _post_guarded(text):
        return text
    body = _post_body(text)
    if body == -1 or POST_GUARD in text:
        raise ValueError("unrecognized FSR 4.1.1 ApplyMuLaw411 source")
    return text[:body] + POST_GUARD + text[body:]


def _audit(text):
    """Fail on any input-colour read or history store left without a guard."""
    if "r_input_color." in text:
        raise ValueError("unguarded FSR 4.1.1 input colour access")
    guarded_post = _post_guarded(text)
    position = text.find(COLOR_READ)
    while position != -1:
        if not (text.endswith(SANITIZE_CALL, 0, position)
                or (guarded_post and text.endswith(POST_CALL, 0, position))):
            raise ValueError("unguarded FSR 4.1.1 input colour read")
        position = text.find(COLOR_READ, position + 1)
    if text.count(HISTORY_WRITE) != text.count(HISTORY_AFTER):
        raise ValueError("unguarded FSR 4.1.1 history store")


def sanitize_color_inputs(text):
    """Guard every input-colour entry point and POST's history store.

    Sources without colour reads or history stores are returned unchanged.
    An unknown shape fails instead of silently keeping an unguarded read.
    """
    if PRE_SIGNATURE in text:
        text = _with_helpers(text, PRE_SIGNATURE)
        text = _guard(text, PRE_BEFORE, PRE_AFTER, "LoadInputColor source")
    if AE_SIGNATURE in text:
        text = _with_helpers(text, AE_SIGNATURE)
        text = _guard(text, AE_BEFORE, AE_AFTER, "autoexposure colour load")
    if POST_SIGNATURE in text:
        text = _with_helpers(text, POST_SIGNATURE)
        text = _guard_post(text)
    if HISTORY_WRITE in text:
        if POST_SIGNATURE not in text:
            raise ValueError("unrecognized FSR 4.1.1 history store")
        text = _guard(text, HISTORY_BEFORE, HISTORY_AFTER, "history store")
    _audit(text)
    return text

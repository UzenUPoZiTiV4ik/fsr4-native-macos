# SPDX-License-Identifier: MIT
"""Pack AMD CT2D parameters into the little-endian Metal RgHeadsTable ABI."""

import argparse
import math
import re
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TABLE = struct.Struct("<512f32if12x")


def _pack(signed_weights, biases, divisor):
    return TABLE.pack(*signed_weights, *biases, math.log2(math.e) / divisor)


def pack_lite_heads(initializer_bytes: bytes) -> bytes:
    """Transpose each stock Lite phase from [filter, recurrent] to GPU order."""
    if len(initializer_bytes) != 27392:
        raise ValueError("expected the complete 27392-byte AMD Lite initializer")
    weights = struct.unpack_from("<512b", initializer_bytes, 26752)
    biases = struct.unpack_from("<8i", initializer_bytes, 27264)
    # POST addresses bytes 128*x + 256*y, then +64 for recurrent, +0 for filter.
    # Unlike Full, the two Lite bias vectors are shared by all four phases.
    ordered = []
    for start in range(0, 512, 128):
        ordered.extend(weights[start + 64:start + 128])
        ordered.extend(weights[start:start + 64])
    return _pack(ordered, (biases[4:] + biases[:4]) * 4, 1024)


def _int_array(source, name, size):
    pattern = rf"\b{name}\s*\[\s*{size}\s*\]\s*=\s*\{{([^}}]*)\}}\s*;"
    match = re.search(pattern, source)
    if not match:
        raise ValueError(f"missing {name}[{size}]")
    values = [int(item) for item in match[1].strip().rstrip(",").split(",")]
    if len(values) != size:
        raise ValueError(f"expected {size} entries in {name}, got {len(values)}")
    return values


def pack_fsr411_heads(tables_hlsli_path: Path) -> bytes:
    """Full POST already indexes (phase, recurrent then filter, word)."""
    source = Path(tables_hlsli_path).read_text()
    words = _int_array(source, "CT2D_W", 128)
    signed_weights = struct.unpack("<512b", struct.pack("<128i", *words))
    return _pack(signed_weights, _int_array(source, "CT2D_S", 32), 2048)


def write_heads_table(model: str, preset: str, output: Path, *, root: Path = ROOT) -> Path:
    """Write one stock normal/ultraperformance table; return its path."""
    if preset not in ("normal", "ultraperformance"):
        raise ValueError(f"unknown CT2D preset: {preset}")
    root = Path(root)
    if model == "lite":
        suffix = "-ultraperformance" if preset == "ultraperformance" else ""
        source = root / "build/fsr412_model" / f"initializers-lite{suffix}.bin"
        data = pack_lite_heads(source.read_bytes())
    elif model == "full":
        family = "shaders" if preset == "normal" else "ultraperformance"
        source = root / "third_party/fsr411" / family / "reimpl411/post_rev_411_tables.hlsli"
        data = pack_fsr411_heads(source)
    else:
        raise ValueError(f"unknown CT2D model: {model}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lite", "full"), required=True)
    parser.add_argument("--preset", choices=("normal", "ultraperformance"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    write_heads_table(args.model, args.preset, args.output, root=args.root)


if __name__ == "__main__":
    main()

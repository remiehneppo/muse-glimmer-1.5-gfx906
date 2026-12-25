"""Independent CPU reference for Meta Q4 group-256 decode and BF16 cast.

Contract (see docs/ARCHITECTURE.md):
- Weights are packed uint8 [N, K/2] with K > 0 and K divisible by 256.
- Even columns occupy the low nibble (bits 0..3); odd columns occupy the high nibble (bits 4..7).
- Scale and offset are finite FP16 arrays of shape [N, K/256].
- Each group of 256 elements is decoded in FP32 as ``(q + offset) * scale``,
  then optionally cast to BF16 using IEEE-754 round-to-nearest-even (qNaN -> 0x7FC0).
"""

import numpy as np

GROUP_SIZE = 256


def _validate_inputs(packed, scale, offset):
    packed = np.asarray(packed)
    scale = np.asarray(scale)
    offset = np.asarray(offset)
    if (
        packed.ndim != 2
        or packed.dtype != np.uint8
        or packed.shape[1] == 0
        or packed.shape[1] % (GROUP_SIZE // 2) != 0
    ):
        raise ValueError(
            f"expected uint8 [N, K/2] with positive K divisible by {GROUP_SIZE}"
        )
    n = packed.shape[0]
    groups = (packed.shape[1] * 2) // GROUP_SIZE
    for name, meta in (("scale", scale), ("offset", offset)):
        if (
            meta.shape != (n, groups)
            or meta.dtype != np.float16
            or not np.isfinite(meta).all()
        ):
            raise ValueError(f"expected finite float16 {name} with shape {(n, groups)}")
    return packed, scale, offset


def unpack_codes(packed):
    """Split Meta packed uint8 [N, K/2] bytes into even/odd uint8 Q4 codes [N, K]."""
    packed = np.asarray(packed)
    if (
        packed.ndim != 2
        or packed.dtype != np.uint8
        or packed.shape[1] == 0
        or packed.shape[1] % (GROUP_SIZE // 2) != 0
    ):
        raise ValueError(
            f"expected uint8 [N, K/2] with positive K divisible by {GROUP_SIZE}"
        )
    even = packed & np.uint8(0x0F)
    odd = (packed >> np.uint8(4)) & np.uint8(0x0F)
    return np.stack((even, odd), axis=-1).reshape(packed.shape[0], packed.shape[1] * 2)


def decode_fp32(packed, scale, offset):
    """Decode Meta Q4 weights per 256-element group in FP32: (q + offset) * scale."""
    packed, scale, offset = _validate_inputs(packed, scale, offset)
    n, groups = scale.shape
    q = unpack_codes(packed).reshape(n, groups, GROUP_SIZE).astype(np.float32)
    s = scale.astype(np.float32)[:, :, np.newaxis]
    o = offset.astype(np.float32)[:, :, np.newaxis]
    return ((q + o) * s).reshape(n, groups * GROUP_SIZE)


def decode_fp64(packed, scale, offset):
    """Higher-precision FP64 decode used to separate pre-cast FP32 rounding error."""
    packed, scale, offset = _validate_inputs(packed, scale, offset)
    n, groups = scale.shape
    q = unpack_codes(packed).reshape(n, groups, GROUP_SIZE).astype(np.float64)
    s = scale.astype(np.float64)[:, :, np.newaxis]
    o = offset.astype(np.float64)[:, :, np.newaxis]
    return ((q + o) * s).reshape(n, groups * GROUP_SIZE)


def fp32_to_bf16_bits(x):
    """Convert FP32 values to raw uint16 BF16 bits using IEEE-754 RTNE (NaN -> 0x7FC0)."""
    arr = np.asarray(x)
    if arr.dtype != np.float32:
        raise ValueError("expected float32 array for BF16 cast")
    bits = np.ascontiguousarray(arr).view(np.uint32)
    exp = bits & np.uint32(0x7F800000)
    frac = bits & np.uint32(0x007FFFFF)
    is_nan = (exp == np.uint32(0x7F800000)) & (frac != np.uint32(0))
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded = ((bits + bias) >> np.uint32(16)).astype(np.uint16)
    out = np.where(is_nan, np.uint16(0x7FC0), rounded)
    return out.reshape(arr.shape)


def bf16_bits_to_fp32(bits):
    """Widen raw uint16 BF16 bit patterns losslessly to FP32."""
    arr = np.asarray(bits)
    if arr.dtype != np.uint16:
        raise ValueError("expected uint16 array of BF16 bits")
    wide = np.ascontiguousarray(arr).astype(np.uint32) << np.uint32(16)
    return wide.view(np.float32).reshape(arr.shape)


def decode_bf16(packed, scale, offset):
    """Decode Meta Q4 weights in FP32 per group 256, then cast to raw BF16 uint16 bits."""
    return fp32_to_bf16_bits(decode_fp32(packed, scale, offset))


def _rel_l2(actual, reference):
    diff = actual.astype(np.float64) - reference.astype(np.float64)
    denom = float(np.linalg.norm(reference.astype(np.float64)))
    num = float(np.linalg.norm(diff))
    if denom == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / denom


def compare_cast_error(packed, scale, offset, expected_bf16_bits=None):
    """Measure pre-cast (FP32 vs FP64), cast (BF16 vs FP32), and total (BF16 vs FP64) errors."""
    fp64 = decode_fp64(packed, scale, offset)
    fp32 = decode_fp32(packed, scale, offset)
    bf16_bits = fp32_to_bf16_bits(fp32)
    bf16_fp32 = bf16_bits_to_fp32(bf16_bits)
    raw_fp32_bits = np.ascontiguousarray(fp32).view(np.uint32)
    nonzero_low16_frac = (
        float(np.mean((raw_fp32_bits & np.uint32(0xFFFF)) != 0))
        if raw_fp32_bits.size
        else 0.0
    )

    report = {
        "pre_cast_max_abs": float(np.max(np.abs(fp32.astype(np.float64) - fp64)))
        if fp64.size
        else 0.0,
        "pre_cast_rel_l2": _rel_l2(fp32, fp64),
        "cast_max_abs": float(
            np.max(np.abs(bf16_fp32.astype(np.float64) - fp32.astype(np.float64)))
        )
        if fp32.size
        else 0.0,
        "cast_rel_l2": _rel_l2(bf16_fp32, fp32),
        "total_max_abs": float(np.max(np.abs(bf16_fp32.astype(np.float64) - fp64)))
        if fp64.size
        else 0.0,
        "total_rel_l2": _rel_l2(bf16_fp32, fp64),
        "nonzero_low16_frac": nonzero_low16_frac,
    }
    if expected_bf16_bits is not None:
        expected = np.asarray(expected_bf16_bits)
        if expected.dtype != np.uint16 or expected.shape != bf16_bits.shape:
            raise ValueError(f"expected uint16 reference with shape {bf16_bits.shape}")
        mismatches = int(np.count_nonzero(bf16_bits != expected))
        report["bit_mismatches"] = mismatches
        report["exact_bits"] = mismatches == 0
    return report

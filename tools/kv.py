"""CPU NumPy reference for Meta fractional Q4 group-32 KV cache quantization.

Contract (see .local/target/qat_quantization_spec.json, kv_cache):
- Last dimension is head_dim > 0, divisible by 32; arbitrary leading dimensions allowed.
- Even indices occupy the low nibble (bits 0..3); odd indices occupy the high nibble (bits 4..7).
- Per group of 32 elements:
    span = where(high - low > 0, high - low, abs(high))
    scale = fp16(max(span / 15.0, 2^-24))
    offset = fp16(low / scale)
    q = rtne(x / scale - offset).clamp(0, 15)
    dequant = (q + offset) * scale
"""

import numpy as np

GROUP_SIZE = 32
PACKED_GROUP_BYTES = GROUP_SIZE // 2
BYTES_PER_GROUP = PACKED_GROUP_BYTES + 4  # 16 packed bytes + fp16 scale + fp16 offset
MIN_SCALE = np.float32(2.0**-24)
_MAX_CODE = np.float32(15.0)


def quantize(x):
    """Quantize a finite array along the last dimension with fractional Q4 (group size 32).

    Returns (packed, scale, offset) with dtypes (uint8, float16, float16) and shapes
    (*leading, D // 2), (*leading, D // 32), (*leading, D // 32).
    """
    arr = np.asarray(x, dtype=np.float32)
    if (
        arr.ndim < 1
        or arr.shape[-1] == 0
        or arr.shape[-1] % GROUP_SIZE != 0
        or not np.isfinite(arr).all()
    ):
        raise ValueError(
            f"expected finite array with non-empty last dim divisible by {GROUP_SIZE}"
        )

    leading = arr.shape[:-1]
    dim = arr.shape[-1]
    groups = dim // GROUP_SIZE
    grouped = arr.reshape(*leading, groups, GROUP_SIZE)

    low = np.min(grouped, axis=-1, keepdims=True)
    high = np.max(grouped, axis=-1, keepdims=True)
    with np.errstate(over="ignore"):
        diff = high - low
        span = np.where(diff > np.float32(0.0), diff, np.abs(high))
        scale = np.maximum(span / _MAX_CODE, MIN_SCALE).astype(np.float16)
    if not np.isfinite(scale).all():
        raise ValueError("KV scale exceeds FP16")

    scale_f32 = scale.astype(np.float32)
    min_s_for_offset = np.abs(low) / np.float32(65000.0)
    need_widen = np.isfinite(min_s_for_offset) & (min_s_for_offset > scale_f32)
    if np.any(need_widen):
        widened = np.minimum(min_s_for_offset, np.float32(65504.0)).astype(np.float16)
        scale = np.where(need_widen, widened, scale)
        scale_f32 = scale.astype(np.float32)
    scale_bits = scale.view(np.uint16)
    with np.errstate(over='ignore'):
        need_bump = (np.abs(low / scale_f32) > np.float32(65504.0)) & (scale_bits < np.uint16(0x7BFF))
    if np.any(need_bump):
        scale_bits = np.where(need_bump, scale_bits + np.uint16(1), scale_bits)
        scale = scale_bits.view(np.float16)
        scale_f32 = scale.astype(np.float32)
    with np.errstate(over='ignore'):
        offset = np.clip(low / scale_f32, np.float32(-65504.0), np.float32(65504.0)).astype(np.float16)
    if not np.isfinite(offset).all():
        raise ValueError('KV offset exceeds FP16')

    offset_f32 = offset.astype(np.float32)
    q = np.clip(
        np.rint(grouped / scale_f32 - offset_f32),
        np.float32(0.0),
        np.float32(15.0),
    ).astype(np.uint8)

    even = q[..., 0::2]
    odd = q[..., 1::2]
    packed = (even | (odd << np.uint8(4))).reshape(*leading, dim // 2)
    return packed, scale.reshape(*leading, groups), offset.reshape(*leading, groups)


def dequantize(packed, scale, offset):
    """Dequantize fractional Q4 (group size 32) KV data back to float32."""
    packed = np.asarray(packed)
    scale = np.asarray(scale)
    offset = np.asarray(offset)
    if (
        packed.ndim < 1
        or packed.dtype != np.uint8
        or packed.shape[-1] == 0
        or packed.shape[-1] % PACKED_GROUP_BYTES != 0
    ):
        raise ValueError(
            f"expected uint8 packed array with non-empty last dim divisible by {PACKED_GROUP_BYTES}"
        )

    leading = packed.shape[:-1]
    groups = packed.shape[-1] // PACKED_GROUP_BYTES
    meta_shape = (*leading, groups)
    for name, meta in (("scale", scale), ("offset", offset)):
        if (
            meta.shape != meta_shape
            or meta.dtype != np.float16
            or not np.isfinite(meta).all()
        ):
            raise ValueError(f"expected finite float16 {name} with shape {meta_shape}")

    if np.any(scale <= 0):
        raise ValueError("expected positive KV scale")

    even = packed & np.uint8(0x0F)
    odd = (packed >> np.uint8(4)) & np.uint8(0x0F)
    q = (
        np.stack((even, odd), axis=-1)
        .reshape(*leading, groups, GROUP_SIZE)
        .astype(np.float32)
    )
    s = scale.astype(np.float32)[..., np.newaxis]
    o = offset.astype(np.float32)[..., np.newaxis]
    return ((q + o) * s).reshape(*leading, groups * GROUP_SIZE)

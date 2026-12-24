"""CPU reference for one Muse target projection. Shapes use [N,K] weights and [M,K] inputs."""

import numpy as np


def interleave(packed):
    """Convert Meta even/odd bytes to four low and four high codes per dword."""
    if packed.ndim != 2 or packed.dtype != np.uint8 or packed.shape[1] % 128:
        raise ValueError("expected uint8 [N,K/2] with K divisible by 256")
    q = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1, 8)
    return (q[:, :4] | (q[:, 4:] << 4)).reshape(packed.shape)


def activation(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.shape[1] or x.shape[1] % 256 or not np.isfinite(x).all():
        raise ValueError("expected finite [M,K] with K divisible by 256")
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    scale = np.maximum(amax / 127, 2**-24).astype(np.float16)
    if not np.isfinite(scale).all():
        raise ValueError("activation scale exceeds FP16")
    q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
    return q, scale


def project(weights, scale, offset, x):
    """Grouped accumulation before any output cast, using interleaved weights."""
    a, sx = activation(x)
    m, k = a.shape
    n = weights.shape[0]
    if weights.shape != (n, k // 2) or weights.dtype != np.uint8:
        raise ValueError("invalid interleaved weights")
    for meta in (scale, offset):
        if meta.shape != (n, k // 256) or meta.dtype != np.float16 or not np.isfinite(meta).all():
            raise ValueError("expected finite FP16 metadata per group")
    w = weights.reshape(n, -1, 4)
    q = np.concatenate((w & 15, w >> 4), axis=-1).reshape(n, k // 256, 256)
    y = np.zeros((m, n), dtype=np.float32)
    for g in range(k // 256):
        ag = a[:, g * 256 : (g + 1) * 256].astype(np.int32)
        dot = ag @ q[:, g].astype(np.int32).T
        total = ag.sum(axis=1, keepdims=True, dtype=np.int32)
        y += (dot.astype("f4") + total.astype("f4") * offset[:, g]) * scale[:, g]
    return y * sx

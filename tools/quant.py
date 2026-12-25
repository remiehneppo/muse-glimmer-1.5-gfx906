"""CPU reference for one Muse target projection. Shapes use [N,K] weights and [M,K] inputs."""

import numpy as np


def interleave(packed):
    """Convert Meta even/odd bytes to four low and four high codes per dword."""
    if (
        packed.ndim != 2
        or packed.dtype != np.uint8
        or not packed.shape[1]
        or packed.shape[1] % 128
    ):
        raise ValueError("expected uint8 [N,K/2] with K divisible by 256")
    q = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1, 8)
    return (q[:, :4] | (q[:, 4:] << 4)).reshape(packed.shape)


def deinterleave(packed):
    """Convert interleaved dword bytes back to Meta even/odd packed bytes."""
    if (
        packed.ndim != 2
        or packed.dtype != np.uint8
        or not packed.shape[1]
        or packed.shape[1] % 128
    ):
        raise ValueError("expected uint8 [N,K/2] with K divisible by 256")
    words = packed.reshape(-1, 4)
    q = np.concatenate((words & 15, words >> 4), axis=1).reshape(-1, 2)
    return (q[:, 0] | (q[:, 1] << 4)).reshape(packed.shape)


def group_sums(q):
    """Sum INT8 activation codes in INT32 for each 256-element K group."""
    if q.ndim != 2 or q.dtype != np.int8 or not q.shape[1] or q.shape[1] % 256:
        raise ValueError("expected int8 [M,K] with K divisible by 256")
    return q.reshape(q.shape[0], q.shape[1] // 256, 256).sum(axis=2, dtype=np.int32)


def activation(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.shape[1] or x.shape[1] % 256 or not np.isfinite(x).all():
        raise ValueError("expected finite [M,K] with K divisible by 256")
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    with np.errstate(over="ignore"):
        scale = np.maximum(amax / 127, 2**-24).astype(np.float16)
    if not np.isfinite(scale).all():
        raise ValueError("activation scale exceeds FP16")
    q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
    return q, scale


def project(weights, scale, offset, x):
    """Grouped accumulation before any output cast, using interleaved weights."""
    a, sx = activation(x)
    sums = group_sums(a)
    m, k = a.shape
    n = weights.shape[0]
    if weights.shape != (n, k // 2) or weights.dtype != np.uint8:
        raise ValueError("invalid interleaved weights")
    for meta in (scale, offset):
        if (
            meta.shape != (n, k // 256)
            or meta.dtype != np.float16
            or not np.isfinite(meta).all()
        ):
            raise ValueError("expected finite FP16 metadata per group")
    y = np.zeros((m, n), dtype=np.float32)
    for g, dot in enumerate(group_dots(weights, a)):
        total = sums[:, g : g + 1]
        y += (dot.astype("f4") + total.astype("f4") * offset[:, g]) * scale[:, g]
    return y * sx


def group_dots(weights, a):
    """Yield the INT32 contribution of each group before offset correction."""
    n, k = weights.shape[0], a.shape[1]
    w = weights.reshape(n, -1, 4)
    q = np.concatenate((w & 15, w >> 4), axis=-1).reshape(n, k // 256, 256)
    for g in range(k // 256):
        ag = a[:, g * 256 : (g + 1) * 256].astype(np.int32)
        yield ag @ q[:, g].astype(np.int32).T

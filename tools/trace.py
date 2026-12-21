"""Read diagnostic records emitted by muse, in chunk and graph execution order."""

import numpy as np

from .reference import quant

A8 = np.dtype([("dx", "<f2"), ("sum", "<i2"), ("codes", "i1", (32,))])
SHAPES = {
    "q": (32, 128),
    "k": (2, 128),
    "v": (2, 128),
    "b": (6656,),
    "z": (19968,),
    "x": (6656,),
}


def record(stream, name, pos, rows, shape, dtype="<f4"):
    size = rows * int(np.prod(shape)) * np.dtype(dtype).itemsize
    header = f"{name} {pos} {rows} {size}\n".encode()
    if stream.readline(128) != header:
        raise ValueError(f"expected trace header {header!r}")
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated {name} at token {pos}")
    return np.frombuffer(data, dtype).reshape(rows, *shape)


def check_values(name, pos, expected, actual, *, exact=False):
    if actual.shape != expected.shape:
        raise ValueError(f"{name} shape {actual.shape} != {expected.shape}")
    if exact:
        bad = expected != actual
    else:
        a, b = expected.astype("f8"), actual.astype("f8")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{name} nonfinite at chunk {pos}")
        delta = abs(b - a)
        bad = delta > 1e-4 * (1 + abs(a))
        print(f"{name} start={pos} rows={len(a)} max_abs={delta.max():.8g}")
    if bad.any():
        index = np.unravel_index(bad.argmax(), bad.shape)
        raise ValueError(
            f"{name} token={pos + index[0]} index={index[1:]} "
            f"expected={expected[index]} observed={actual[index]} mismatches={bad.sum()}"
        )


def check_layer(stream, fixture, layer, start, rows):
    for role, shape in SHAPES.items():
        name = f"blk.{layer}.{role}"
        values = record(stream, name, start, rows, shape)
        span = slice(start, start + rows)
        check_values(name, start, fixture[name][span], values)
        if role in ("b", "z"):
            packed = record(stream, name + ".a8", start, rows, (shape[0] // 32,), A8)
            # First isolate quantization on identical inputs. Then detect a rounding
            # boundary crossed because the upstream floating-point values changed.
            for key, same_input in zip(("codes", "dx", "sum"), quant(values), strict=True):
                field = name + "." + key
                check_values(field + " K03", start, same_input, packed[key], exact=True)
                check_values(
                    field + " fixture",
                    start,
                    fixture[field][span],
                    packed[key],
                    exact=True,
                )


def read_trace(stream, fixture, chunk):
    length = len(fixture["ids"])
    if not 1 <= chunk <= min(length, 512):
        raise ValueError("invalid trace chunk")
    for start in range(0, length, chunk):
        for layer in (0, 1, 2, 3, 48, 51):
            check_layer(stream, fixture, layer, start, min(chunk, length - start))
    logits = record(stream, "logits", length - 1, 1, (202048,))[0]
    greedy = record(stream, "greedy", length - 1, 1, (), "<i4")[0]
    if stream.read(1):
        raise ValueError("trailing trace data")
    if greedy != logits.argmax():
        raise ValueError(f"device greedy {greedy} differs from logit argmax {logits.argmax()}")
    return logits

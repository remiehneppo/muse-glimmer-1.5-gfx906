"""In-memory W4 layout experiments. The on-disk MI50 format stays unchanged."""

from dataclasses import dataclass

import numpy as np

from .audit_artifact import restore
from .quant import interleave
from .rows import QuantMatrix


@dataclass(frozen=True)
class Layout:
    codes: np.ndarray
    params: np.ndarray
    metadata: str
    order: str

    @property
    def nbytes(self):
        return self.codes.nbytes + self.params.nbytes

    def read(self, indices):
        """Gather arbitrary rows in logical order and recover Meta packed bytes."""
        ids = np.asarray(indices)
        codes = self.codes
        params = self.params
        if self.metadata == "split":
            params = np.moveaxis(params, 0, -1)
        if self.order == "group":
            codes = codes.swapaxes(0, 1)
            params = params.swapaxes(0, 1)
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(codes)
        ):
            raise ValueError("invalid weight row indices")
        meta = params[ids]
        return QuantMatrix(
            restore(codes[ids].reshape(ids.size, -1)), meta[..., 0], meta[..., 1]
        )


def encode(matrix, metadata, order):
    if metadata not in ("paired", "split") or order not in ("row", "group"):
        raise ValueError("unknown W4 layout")
    n, g = matrix.rows, matrix.groups
    shape = (n, g) if order == "row" else (g, n)
    codes = np.empty((*shape, 128), "u1")
    # Bound temporary nibble transforms even for the full vocabulary.
    view = codes if order == "row" else codes.swapaxes(0, 1)
    for start in range(0, n, 1024):
        block = interleave(matrix.packed[start : start + 1024])
        view[start : start + 1024] = block.reshape(-1, g, 128)
    fields = (matrix.scale, matrix.offset)
    if order == "group":
        fields = tuple(field.T for field in fields)
    params = np.ascontiguousarray(
        np.stack(fields, axis=-1 if metadata == "paired" else 0)
    )
    return Layout(codes, params, metadata, order)

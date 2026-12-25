"""Optional CPU comparison with the PyTorch expression in packed_quant_config.json."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .checkpoint import Checkpoint
from .decode import compare_cast_error


def compare(packed, scale, offset):
    n, width = packed.shape
    data = torch.from_numpy(packed.copy())
    codes = torch.empty((n, width * 2), dtype=torch.uint8)
    codes[:, ::2] = data & 15
    codes[:, 1::2] = data >> 4
    groups = codes.float().view(n, -1, 256)
    weights = (
        groups + torch.from_numpy(offset.copy()).float()[..., None]
    ) * torch.from_numpy(scale.copy()).float()[..., None]
    expected = (
        weights.view(n, -1).to(torch.bfloat16).view(torch.int16).numpy().view("u2")
    )
    result = compare_cast_error(packed, scale, offset, expected)
    if result["bit_mismatches"]:
        raise ValueError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    checkpoint = Checkpoint(parser.parse_args().root)
    print(
        compare(
            np.arange(256, dtype="u1")[None, :],
            np.array([[2**-24, 0.123]], "f2"),
            np.array([[-7.5, -3.125]], "f2"),
        )
    )
    count = 0
    for name, (_, _, _, shape) in checkpoint.entries.items():
        if name.endswith(".weight_packed"):
            compare(
                *(
                    checkpoint.rows(name.removesuffix("packed") + key, shape[0] - 1, 1)
                    for key in ("packed", "scale", "offset")
                )
            )
            count += 1
    print(f"{count} last rows matched PyTorch {torch.__version__} CPU")

"""Round-trip both FFN permutations and QKVG for every target layer."""

import argparse
from pathlib import Path

from .checkpoint import Checkpoint
from .rows import FFN_VARIANTS, LAYERS, QuantMatrix, merge_layer, split_layer


def read_layer(source, layer):
    result = {}
    for block, keys in (
        ("self_attn", ("q", "k", "v", "gate", "o")),
        ("mlp", ("gate", "up", "down")),
    ):
        for key in keys:
            prefix = f"model.language_model.layers.{layer}.{block}.{key}_proj.weight_"
            n = source.entries[prefix + "packed"][-1][0]
            alias = "ffn_" + key if block == "mlp" and key != "down" else key
            result[alias] = QuantMatrix(
                *(source.rows(prefix + s, 0, n) for s in ("packed", "scale", "offset"))
            )
    return result


def audit(layer, variant):
    restored = split_layer(merge_layer(layer, variant), variant)
    for name, matrix in layer.items():
        for field in ("packed", "scale", "offset"):
            left = getattr(matrix, field)
            right = getattr(restored[name], field)
            if (
                left.shape != right.shape
                or not (left.view("u1") == right.view("u1")).all()
            ):
                raise ValueError(f"{variant}: {name}.{field}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    source = Checkpoint(parser.parse_args().root)
    for i in range(LAYERS):
        layer = read_layer(source, i)
        for variant in FFN_VARIANTS:
            audit(layer, variant)
        del layer
        print(f"layer {i}: {FFN_VARIANTS} OK", flush=True)

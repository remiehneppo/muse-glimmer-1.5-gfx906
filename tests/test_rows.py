import unittest

import numpy as np

from tools.quant import interleave
from tools.rows import (
    FFN,
    FFN_PAIR_ROWS,
    FFN_VARIANTS,
    GROUP_SIZE,
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    KV_ROWS,
    LAYER_KEYS,
    LAYERS,
    MERGED_LAYER_KEYS,
    Q_HEADS,
    Q_ROWS,
    QKVG_ORDER,
    QKVG_ROWS,
    VOCAB,
    QuantMatrix,
    RowMap,
    ffn_map,
    merge_array,
    merge_layer,
    merge_matrix,
    qkvg_map,
    split_array,
    split_layer,
    split_matrix,
    validate_embedding_pair,
)


def _numbered_matrix(rows, k, layer_idx, branch_id):
    """Build a matrix where every row encodes (layer_idx, branch_id, row_idx)."""
    half_k = k // 2
    groups = k // GROUP_SIZE
    row_id = np.arange(rows, dtype=np.uint32)[:, None]

    col_byte = np.arange(half_k, dtype=np.uint32)[None, :]
    packed = (
        (row_id * 131 + col_byte * 17 + branch_id * 53 + layer_idx * 19) & 0xFF
    ).astype(np.uint8)
    # Stamp exact unique 32-bit header in the first 4 bytes of every row.
    tag = (
        ((np.uint32(layer_idx) & 0x3F) << 26)
        | ((np.uint32(branch_id) & 0x0F) << 22)
        | (np.arange(rows, dtype=np.uint32) & 0x3FFFFF)
    )
    packed[:, :4] = tag.view(np.uint8).reshape(rows, 4)

    # Raw 16-bit bit patterns including subnormals, -0.0, and NaN payloads.
    g = np.arange(groups, dtype=np.uint16)[None, :]
    scale_bits = (
        ((row_id & 0xFF) << 8)
        ^ (
            (
                np.uint16(layer_idx) * np.uint16(257)
                + np.uint16(branch_id) * np.uint16(41)
            )
            & 0xFFFF
        )
        ^ (g * np.uint16(7919))
    ).astype(np.uint16)
    offset_bits = (
        ((row_id & 0xFFF) << 4)
        ^ (
            (
                np.uint16(layer_idx) * np.uint16(131)
                + np.uint16(branch_id) * np.uint16(97)
            )
            & 0xFFFF
        )
        ^ (g * np.uint16(3571))
        ^ np.uint16(0x8000)
    ).astype(np.uint16)
    return QuantMatrix(
        packed, scale_bits.view(np.float16), offset_bits.view(np.float16)
    )


def _assert_matrix_bytes_equal(tc, actual, expected):
    tc.assertEqual(actual.packed.shape, expected.packed.shape)
    tc.assertEqual(actual.scale.shape, expected.scale.shape)
    tc.assertEqual(actual.offset.shape, expected.offset.shape)
    tc.assertEqual(actual.packed.tobytes(), expected.packed.tobytes())
    tc.assertEqual(actual.scale.tobytes(), expected.scale.tobytes())
    tc.assertEqual(actual.offset.tobytes(), expected.offset.tobytes())


class Rows(unittest.TestCase):
    def test_qkvg_mapping_and_half_split(self):
        mapping = qkvg_map()
        self.assertEqual(mapping.total_rows, QKVG_ROWS)
        self.assertEqual(QKVG_ROWS, 8704)
        self.assertEqual(tuple(n for n, _ in mapping.sources), QKVG_ORDER)

        np.testing.assert_array_equal(mapping.dst_indices["q"], np.arange(0, 4096))
        np.testing.assert_array_equal(mapping.dst_indices["k"], np.arange(4096, 4352))
        np.testing.assert_array_equal(mapping.dst_indices["v"], np.arange(4352, 4608))
        np.testing.assert_array_equal(
            mapping.dst_indices["gate"], np.arange(4608, 8704)
        )

        # Every Q head and K head keeps contiguous ascending rows (half-split preserved).
        for h in range(Q_HEADS):
            base = h * HEAD_DIM
            first_half = mapping.dst_indices["q"][base : base + HEAD_DIM // 2]
            second_half = mapping.dst_indices["q"][
                base + HEAD_DIM // 2 : base + HEAD_DIM
            ]
            np.testing.assert_array_equal(first_half, np.arange(base, base + 64))
            np.testing.assert_array_equal(second_half, np.arange(base + 64, base + 128))
        for h in range(KV_HEADS):
            base = h * HEAD_DIM
            dst_base = Q_ROWS + base
            first_half = mapping.dst_indices["k"][base : base + HEAD_DIM // 2]
            second_half = mapping.dst_indices["k"][
                base + HEAD_DIM // 2 : base + HEAD_DIM
            ]
            np.testing.assert_array_equal(
                first_half, np.arange(dst_base, dst_base + 64)
            )
            np.testing.assert_array_equal(
                second_half, np.arange(dst_base + 64, dst_base + 128)
            )

        # Inverse covers all 8704 rows exactly once.
        branch_id, src_row = mapping.inverse()
        np.testing.assert_array_equal(branch_id[:4096], 0)
        np.testing.assert_array_equal(src_row[:4096], np.arange(4096))
        np.testing.assert_array_equal(branch_id[4096:4352], 1)
        np.testing.assert_array_equal(src_row[4096:4352], np.arange(256))
        np.testing.assert_array_equal(branch_id[4352:4608], 2)
        np.testing.assert_array_equal(src_row[4352:4608], np.arange(256))
        np.testing.assert_array_equal(branch_id[4608:], 3)
        np.testing.assert_array_equal(src_row[4608:], np.arange(4096))

        with self.assertRaises(ValueError):
            qkvg_map(variant="paired")

    def test_ffn_mappings_both_variants(self):
        split_map = ffn_map("split")
        paired_map = ffn_map("paired")
        self.assertEqual(split_map.total_rows, FFN_PAIR_ROWS)
        self.assertEqual(paired_map.total_rows, FFN_PAIR_ROWS)
        self.assertEqual(FFN_PAIR_ROWS, 39936)

        np.testing.assert_array_equal(split_map.dst_indices["gate"], np.arange(0, FFN))
        np.testing.assert_array_equal(
            split_map.dst_indices["up"], np.arange(FFN, FFN_PAIR_ROWS)
        )
        np.testing.assert_array_equal(
            paired_map.dst_indices["gate"], np.arange(0, FFN_PAIR_ROWS, 2)
        )
        np.testing.assert_array_equal(
            paired_map.dst_indices["up"], np.arange(1, FFN_PAIR_ROWS, 2)
        )

        b_split, r_split = split_map.inverse()
        np.testing.assert_array_equal(b_split[:FFN], 0)
        np.testing.assert_array_equal(r_split[:FFN], np.arange(FFN))
        np.testing.assert_array_equal(b_split[FFN:], 1)
        np.testing.assert_array_equal(r_split[FFN:], np.arange(FFN))

        b_pair, r_pair = paired_map.inverse()
        np.testing.assert_array_equal(b_pair[::2], 0)
        np.testing.assert_array_equal(b_pair[1::2], 1)
        np.testing.assert_array_equal(r_pair[::2], np.arange(FFN))
        np.testing.assert_array_equal(r_pair[1::2], np.arange(FFN))

        with self.assertRaises(ValueError):
            ffn_map("unknown")

    def test_all_52_layers_roundtrip_both_variants_bitwise(self):
        # Full target row counts (8704 QKVG, 39936 FFN) across all 52 layers with
        # K=512 (2 groups) so every layer verifies multi-column scale/offset bytes
        # within a small RAM footprint.
        k = 512
        for variant in FFN_VARIANTS:
            for layer_idx in range(LAYERS):
                layer = {
                    "q": _numbered_matrix(Q_ROWS, k, layer_idx, 0),
                    "k": _numbered_matrix(KV_ROWS, k, layer_idx, 1),
                    "v": _numbered_matrix(KV_ROWS, k, layer_idx, 2),
                    "gate": _numbered_matrix(Q_ROWS, k, layer_idx, 3),
                    "o": _numbered_matrix(k, Q_ROWS, layer_idx, 4),
                    "ffn_gate": _numbered_matrix(FFN, k, layer_idx, 5),
                    "ffn_up": _numbered_matrix(FFN, k, layer_idx, 6),
                    "down": _numbered_matrix(k, FFN, layer_idx, 7),
                }
                merged = merge_layer(layer, ffn_variant=variant)
                self.assertEqual(set(merged.keys()), set(MERGED_LAYER_KEYS))
                self.assertEqual(
                    (merged["qkvg"].rows, merged["qkvg"].k), (QKVG_ROWS, k)
                )
                self.assertEqual(
                    (merged["gate_up"].rows, merged["gate_up"].k), (FFN_PAIR_ROWS, k)
                )

                # Spot-check row tag alignment in the merged tensor itself.
                if variant == "split":
                    self.assertEqual(
                        merged["gate_up"].packed[0, :4].tobytes(),
                        layer["ffn_gate"].packed[0, :4].tobytes(),
                    )
                    self.assertEqual(
                        merged["gate_up"].packed[FFN, :4].tobytes(),
                        layer["ffn_up"].packed[0, :4].tobytes(),
                    )
                else:
                    self.assertEqual(
                        merged["gate_up"].packed[0, :4].tobytes(),
                        layer["ffn_gate"].packed[0, :4].tobytes(),
                    )
                    self.assertEqual(
                        merged["gate_up"].packed[1, :4].tobytes(),
                        layer["ffn_up"].packed[0, :4].tobytes(),
                    )

                restored = split_layer(merged, ffn_variant=variant)
                self.assertEqual(set(restored.keys()), set(LAYER_KEYS))
                for name in LAYER_KEYS:
                    _assert_matrix_bytes_equal(self, restored[name], layer[name])

    def test_row_numbering_catches_branch_swap_and_variant_mismatch(self):
        k = 256
        layer = {
            "q": _numbered_matrix(256, k, 3, 0),
            "k": _numbered_matrix(16, k, 3, 1),
            "v": _numbered_matrix(16, k, 3, 2),
            "gate": _numbered_matrix(256, k, 3, 3),
            "o": _numbered_matrix(k, 256, 3, 4),
            "ffn_gate": _numbered_matrix(256, k, 3, 5),
            "ffn_up": _numbered_matrix(256, k, 3, 6),
            "down": _numbered_matrix(k, 256, 3, 7),
        }
        # Swapping Q and gate must fail byte check against original.
        swapped = dict(layer, q=layer["gate"], gate=layer["q"])
        merged_orig = merge_layer(
            layer, ffn_variant="split", q_rows=256, kv_rows=16, ffn_rows=256
        )
        merged_swap = merge_layer(
            swapped, ffn_variant="split", q_rows=256, kv_rows=16, ffn_rows=256
        )
        self.assertNotEqual(
            merged_orig["qkvg"].packed.tobytes(), merged_swap["qkvg"].packed.tobytes()
        )
        self.assertNotEqual(
            merged_orig["qkvg"].scale.tobytes(), merged_swap["qkvg"].scale.tobytes()
        )
        self.assertNotEqual(
            merged_orig["qkvg"].offset.tobytes(), merged_swap["qkvg"].offset.tobytes()
        )

        # Decoding with wrong FFN variant must scramble gate/up rows.
        merged_paired = merge_layer(
            layer, ffn_variant="paired", q_rows=256, kv_rows=16, ffn_rows=256
        )
        wrong_split = split_layer(
            merged_paired, ffn_variant="split", q_rows=256, kv_rows=16, ffn_rows=256
        )
        self.assertNotEqual(
            wrong_split["ffn_gate"].packed.tobytes(), layer["ffn_gate"].packed.tobytes()
        )
        self.assertNotEqual(
            wrong_split["ffn_gate"].scale.tobytes(), layer["ffn_gate"].scale.tobytes()
        )
        self.assertNotEqual(
            wrong_split["ffn_up"].offset.tobytes(), layer["ffn_up"].offset.tobytes()
        )

    def test_commutes_with_nibble_interleave_and_preserves_nan_bits(self):
        parts = {
            "gate": _numbered_matrix(8, 512, 1, 5),
            "up": _numbered_matrix(8, 512, 1, 6),
        }
        # Inject distinct signaling/quiet NaN bit patterns and -0.0.
        nan_bits = np.array([[0x7C01, 0x7E55], [0xFC01, 0xFFFF]], dtype=np.uint16)
        parts["gate"].scale[:2] = nan_bits.view(np.float16)
        parts["up"].offset[:2] = np.array(
            [[0x8000, 0x0001], [0x7FFF, 0x0000]], np.uint16
        ).view(np.float16)

        mapping = ffn_map("paired", ffn_rows=8)
        merged = merge_matrix(parts, mapping)
        interleaved_merged = QuantMatrix(
            interleave(merged.packed), merged.scale.copy(), merged.offset.copy()
        )
        interleaved_parts = {
            name: QuantMatrix(interleave(mat.packed), mat.scale, mat.offset)
            for name, mat in parts.items()
        }
        merged_interleaved = merge_matrix(interleaved_parts, mapping)
        _assert_matrix_bytes_equal(self, interleaved_merged, merged_interleaved)

        restored = split_matrix(merged, mapping)
        _assert_matrix_bytes_equal(self, restored["gate"], parts["gate"])
        _assert_matrix_bytes_equal(self, restored["up"], parts["up"])

    def test_embedding_kept_separate_from_lm_head(self):
        embed = _numbered_matrix(4, 256, 0, 8)
        lm_head = _numbered_matrix(4, 256, 0, 9)
        validate_embedding_pair(embed, lm_head, vocab=4, hidden=256)

        aliased = QuantMatrix(embed.packed, lm_head.scale, lm_head.offset)
        with self.assertRaises(ValueError):
            validate_embedding_pair(embed, aliased, vocab=4, hidden=256)

        with self.assertRaises(ValueError):
            validate_embedding_pair(embed, lm_head, vocab=VOCAB, hidden=HIDDEN)

    def test_validation_rejects_bad_maps_and_inputs(self):
        # Collision in RowMap.
        with self.assertRaises(ValueError):
            RowMap(
                "ffn",
                "bad",
                (("gate", 2), ("up", 2)),
                4,
                {"gate": np.array([0, 1]), "up": np.array([1, 2])},
            )
        # Gap / uncovered row.
        with self.assertRaises(ValueError):
            RowMap(
                "ffn",
                "bad",
                (("gate", 1), ("up", 2)),
                4,
                {"gate": np.array([0]), "up": np.array([1, 2])},
            )
        # Out of range index.
        with self.assertRaises(ValueError):
            RowMap(
                "ffn",
                "bad",
                (("gate", 2), ("up", 2)),
                4,
                {"gate": np.array([0, 1]), "up": np.array([2, 4])},
            )
        # Immutability of RowMap index arrays.
        m = ffn_map("paired", ffn_rows=4)
        with self.assertRaises(ValueError):
            m.dst_indices["gate"][0] = 99

        with self.assertRaises(TypeError):
            m.dst_indices["gate"] = np.zeros(4)
        with self.assertRaises(ValueError):
            m.dst_indices["gate"].setflags(write=True)

        # Array merge/split validation.
        with self.assertRaises(ValueError):
            merge_array({"gate": np.zeros((4, 2), "u1")}, m)
        with self.assertRaises(ValueError):
            split_array(np.zeros((7, 2), "u1"), m)

        # QuantMatrix validation.
        with self.assertRaises(ValueError):
            QuantMatrix(
                np.zeros((4, 127), "u1"), np.zeros((4, 1), "f2"), np.zeros((4, 1), "f2")
            )
        with self.assertRaises(ValueError):
            QuantMatrix(
                np.zeros((4, 128), "u1"), np.zeros((4, 2), "f2"), np.zeros((4, 1), "f2")
            )

import json
import tempfile
import unittest
from pathlib import Path

from tools.checkpoint import REVISION
from tools.profile import dispatch, save_profile, select
from tools.tune import IDENTITY, LUT, META, rank

SHAPE = ("o", 1, 6656, 4096)


def make_identity(binary_bytes):
    identity = {
        "revision": REVISION,
        "device": "AMD Instinct MI50 gfx906",
        "stack": "rocm-mock",
        "flags": "-O3 -DNDEBUG",
        "layout": "mi50-v1",
        "dtype": "w4a8-f32",
        "seed": 906,
        "binary_bytes": binary_bytes,
        "wave": 64,
        "warmup": 6,
    }
    assert set(identity) == set(IDENTITY)
    return identity


def make_samples(identity, shape, kernel_id, p50s, p95s):
    op, m, n, k = shape
    return [
        {
            **identity,
            "op": op,
            "m": m,
            "n": n,
            "k": k,
            "kernel_id": kernel_id,
            "backend": "hip",
            "correct": True,
            "trial": trial,
            "threads": 128,
            "lanes": 32,
            "unroll": 1,
            "prefetch": 0,
            "meta_exact": True,
            "rel_l2": 0,
            "meta_rel_l2": 0,
            "max_abs": 0,
            "meta_max_abs": 0,
            "dots_checked": 0,
            "gpu_p50_us": p50,
            "gpu_p95_us": p95,
            "wall_p50_us": p50 + 2.0,
            "wall_p95_us": p95 + 2.0,
            "repeats": 60,
            "num_regs": 32,
            "lds_bytes": 0,
            "local_bytes": 0,
        }
        for trial, (p50, p95) in enumerate(zip(p50s, p95s, strict=True))
    ]


def make_report(identity, shape=SHAPE):
    op, m, n, k = shape
    rows = make_samples(
        identity, shape, META, [12.0, 12.2, 12.1], [13.0, 13.2, 13.1]
    ) + make_samples(identity, shape, LUT, [8.0, 8.2, 8.1], [9.0, 9.2, 9.1])
    ranked = rank(rows, None)
    assert ranked["winner"] == LUT
    return {
        "provenance": dict(identity),
        "runs": 3,
        "max_meta_l2": None,
        "shapes": [
            {
                "op": op,
                "m": m,
                "n": n,
                "k": k,
                **ranked,
                "samples": rows,
            }
        ],
    }


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.binary = self.root / "bench"
        self.binary.write_bytes(b"fake-binary-v1!!")
        self.profile = self.root / "profile.json"
        self.identity = make_identity(self.binary.stat().st_size)
        self.report = make_report(self.identity, SHAPE)

    def test_roundtrip_selects_winner(self):
        save_profile(self.profile, self.report, self.binary)
        self.assertTrue(self.profile.is_file())
        parsed = json.loads(self.profile.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, dict)
        self.assertEqual(select(self.profile, self.identity, SHAPE, self.binary), LUT)
        self.assertEqual(
            select(self.profile, self.identity, ("q", 1, 4096, 6656), self.binary),
            META,
        )

    def test_missing_profile_falls_back_to_meta(self):
        missing = self.root / "does-not-exist.json"
        self.assertEqual(select(missing, self.identity, SHAPE, self.binary), META)

    def test_invalid_json_falls_back_to_meta(self):
        cases = (
            ("empty", ""),
            ("truncated", "{not valid json"),
            ("list", "[]"),
            ("nan", '{"bad": NaN}'),
        )
        for name, content in cases:
            with self.subTest(case=name):
                self.profile.write_text(content, encoding="utf-8")
                self.assertEqual(
                    select(self.profile, self.identity, SHAPE, self.binary), META
                )

    def test_duplicate_json_keys_fall_back_to_meta(self):
        save_profile(self.profile, self.report, self.binary)
        raw = self.profile.read_text(encoding="utf-8")
        first_key = next(iter(json.loads(raw)))
        dup = raw.replace("{", f"{{{json.dumps(first_key)}: null, ", 1)
        self.profile.write_text(dup, encoding="utf-8")
        self.assertEqual(select(self.profile, self.identity, SHAPE, self.binary), META)

    def test_changed_identity_key_falls_back_to_meta(self):
        save_profile(self.profile, self.report, self.binary)
        changed_values = {
            "revision": REVISION + "-changed",
            "device": "AMD Instinct MI50 gfx906 other",
            "stack": "rocm-other",
            "flags": "-O2",
            "layout": "mi50-v2",
            "dtype": "w4a8-f16",
            "seed": 907,
            "binary_bytes": self.identity["binary_bytes"] + 1,
            "wave": 32,
            "warmup": 7,
        }
        self.assertEqual(set(changed_values), set(IDENTITY))
        for key, value in changed_values.items():
            with self.subTest(key=key):
                other = dict(self.identity)
                other[key] = value
                self.assertEqual(select(self.profile, other, SHAPE, self.binary), META)

    def test_binary_content_change_same_size_falls_back_to_meta(self):
        save_profile(self.profile, self.report, self.binary)
        self.assertEqual(select(self.profile, self.identity, SHAPE, self.binary), LUT)
        updated = b"fake-binary-v2!!"
        self.assertEqual(len(updated), self.identity["binary_bytes"])
        self.binary.write_bytes(updated)
        self.assertEqual(self.binary.stat().st_size, self.identity["binary_bytes"])
        self.assertEqual(select(self.profile, self.identity, SHAPE, self.binary), META)

    def test_dispatch_protocol(self):
        # No GPU required. Exercise the same line-based handoff as muse-bench.
        self.binary.write_text("""#!/usr/bin/env python3
import json, os, sys
with open(sys.argv[2]) as f:
    row = json.load(f)
row["binary_bytes"] = os.stat(__file__).st_size
print(json.dumps(row), flush=True)
kernel = input()
print(json.dumps(dict(op=row["op"], candidate=kernel, kernel_id=kernel, meta_exact=True)))
""")
        self.binary.chmod(0o700)
        case = self.root / "request"
        identity = make_identity(self.binary.stat().st_size)
        case.write_text(json.dumps(dict(identity, op="o", m=1, n=6656, k=4096)))
        missing = dispatch(self.binary, self.profile, case)
        self.assertTrue(missing["fallback"])
        self.assertEqual(missing["candidate"], META)
        save_profile(self.profile, make_report(identity), self.binary)
        hit = dispatch(self.binary, self.profile, case)
        self.assertTrue(hit["profile_hit"])
        self.assertEqual(hit["candidate"], LUT)
        self.assertFalse(hit["fallback"])

    def test_wrong_shape_and_checksum(self):
        save_profile(self.profile, self.report, self.binary)
        for i, v in enumerate(("down", 2, 8704, 6656)):
            other = list(SHAPE)
            other[i] = v
            self.assertEqual(
                select(self.profile, self.identity, tuple(other), self.binary), META
            )
        data = json.loads(self.profile.read_text())
        data["report"]["shapes"][0]["winner"] = "obsolete"
        self.profile.write_text(json.dumps(data))
        self.assertEqual(select(self.profile, self.identity, SHAPE, self.binary), META)

    def test_failed_update_preserves_previous_profile(self):
        save_profile(self.profile, self.report, self.binary)
        before = self.profile.read_bytes()
        self.report["shapes"][0]["winner"] = "obsolete"
        with self.assertRaises(ValueError):
            save_profile(self.profile, self.report, self.binary)
        self.assertEqual(before, self.profile.read_bytes())
        with self.assertRaises(ValueError):
            save_profile(
                self.profile,
                dict(make_report(self.identity), max_meta_l2=0.1),
                self.binary,
            )
        self.assertEqual(before, self.profile.read_bytes())


if __name__ == "__main__":
    unittest.main()

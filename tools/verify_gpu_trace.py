"""Run muse-run --dump-dir on a fixture prompt and compare all 52-layer trace points and logits."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .checkpoint import REVISION, trace_source
from .score import SHARD_ROWS
from .trace import compare


def _shape_for_key(key, m):
    if key.endswith(".q"):
        return (m, 32, 128)
    if key.endswith((".k", ".v")):
        return (m, 2, 128)
    if key.endswith(".gated"):
        return (m, 4096)
    if key.endswith(".swiglu"):
        return (m, 19968)
    return (m, 6656)


def validate_dump_revision(meta, fixture_revision):
    revision = meta.get("revision")
    if revision != REVISION or revision != fixture_revision:
        raise ValueError(
            f"revision mismatch: GPU {revision}, fixture {fixture_revision}, pin {REVISION}"
        )
    return revision


def validate_fixture_kv_mode(fixture_mode, mode, kv_mode):
    if 'swaBF16-globalQ4' in fixture_mode and kv_mode != 'q4':
        raise ValueError(f'fixture mode {fixture_mode!r} requires --kv-mode q4, got {kv_mode!r}')
    if '-kv-' in fixture_mode and fixture_mode != f'{mode}-kv-{kv_mode}':
        raise ValueError('fixture and GPU KV modes differ')


def validate_dump_length(meta, expected_m):
    m = int(meta['m'])
    if m != expected_m:
        raise ValueError(f'dump token count mismatch: GPU {m}, fixture {expected_m}')
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mi50_model", type=Path)
    parser.add_argument(
        "ref_fixture", type=Path, help="e.g. .local/fixtures/vi/grouped"
    )
    parser.add_argument(
        "--binary", type=Path, default=Path("build-native-hip/muse-run")
    )
    parser.add_argument("--mode", choices=("grouped",), default="grouped")
    parser.add_argument("--kv-mode", choices=("fp16", "q4"), default="q4")
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="Require byte parity for matching schedules",
    )
    parser.add_argument(
        "--require-top1",
        action="store_true",
        help="Fail on a last-token top-1 mismatch",
    )
    args = parser.parse_args()

    with np.load(args.ref_fixture / "blocks.npz") as f:
        ids = f["ids"].astype("i4")
        fixture_revision = str(f["revision"])
        fixture_mode = str(f["mode"])
        try:
            validate_fixture_kv_mode(fixture_mode, args.mode, args.kv_mode)
        except ValueError as exc:
            parser.error(str(exc))

    with TemporaryDirectory(prefix="muse_gpu_trace_") as tmp:
        tmp_path = Path(tmp)
        dump_dir = tmp_path / "dump"
        cand_dir = tmp_path / "cand"
        cand_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.pop("HSA_OVERRIDE_GFX_VERSION", None)
        cmd = [
            str(args.binary),
            "--model",
            str(args.mi50_model),
            "--mode",
            args.mode,
            "--kv-mode",
            args.kv_mode,
            "--capacity",
            str(args.capacity),
            "--chunk",
            str(max(args.chunk, len(ids))),
            "--ids",
            ",".join(str(int(x)) for x in ids),
            "--dump-dir",
            str(dump_dir),
        ]
        subprocess.run(cmd, env=env, check=True)

        meta = json.loads((dump_dir / "meta.json").read_text())
        revision = validate_dump_revision(meta, fixture_revision)
        m = validate_dump_length(meta, len(ids))
        trace = {}
        for key in meta["keys"]:
            arr = np.fromfile(dump_dir / f"{key}.bin", dtype=np.float32)
            trace[key] = arr.reshape(_shape_for_key(key, m))
        trace["final_norm"] = np.fromfile(
            dump_dir / "final_norm.bin", dtype=np.float32
        ).reshape(m, 6656)
        logits = np.fromfile(dump_dir / "logits.bin", dtype=np.float32).reshape(
            m, 202048
        )

        np.savez(
            cand_dir / "blocks.npz",
            ids=ids,
            source=trace_source(),
            revision=revision,
            mode=f"hip-{args.mode}-a8-{'swaFP16-globalQ4' if args.kv_mode == 'q4' else 'fp16kv'}",
            **trace,
        )
        for start in range(0, len(ids), SHARD_ROWS):
            rows = logits[start : start + SHARD_ROWS]
            labels = ids[start + 1 : start + len(rows) + 1]
            x = rows[: len(labels)].astype("f8")
            loss = np.logaddexp.reduce(x, axis=1) - x[np.arange(len(labels)), labels]
            np.savez(
                cand_dir / f"head-{start // SHARD_ROWS}.npz", logits=rows, nll=loss
            )

        report = compare(args.ref_fixture, cand_dir, require_exact=args.require_exact)
        reference_id, gpu_id = report["logits"]["last_top1"]
        report["top1_match"] = reference_id == gpu_id
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        print(text)
        if args.require_top1 and not report["top1_match"]:
            raise SystemExit("last-token top-1 mismatch")


if __name__ == "__main__":
    main()

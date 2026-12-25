"""Persist strict GEMV measurements and validate them against the running benchmark."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from .bench_compare import _no_duplicate_keys, _reject_constant
from .checkpoint import REVISION
from .tune import IDENTITY, META, _key, rank

SCHEMA = "mi50.gemv.strict.v1"
SHAPE_KEYS = ("op", "m", "n", "k")
DEFAULT = Path("profiles/gfx906/muse-glimmer-1.5-30b.json")


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _load(text):
    return json.loads(
        text, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant
    )


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _validate(report, binary):
    identity = report["provenance"]
    if (
        set(identity) != set(IDENTITY)
        or identity["revision"] != REVISION
        or identity["binary_bytes"] != binary.stat().st_size
        or identity["wave"] != 64
        or "gfx906" not in identity["device"]
        or identity["layout"] != "mi50-v1"
        or identity["dtype"] != "w4a8-f32"
    ):
        raise ValueError("unexpected GEMV environment")
    runs = report["runs"]
    if type(runs) is not int or runs < 3 or report["max_meta_l2"] is not None:
        raise ValueError("profiles require at least three strict Meta runs")
    choices = {}
    for entry in report["shapes"]:
        shape = tuple(entry[k] for k in SHAPE_KEYS)
        if shape in choices or shape[1] != 1:
            raise ValueError("invalid or duplicate shape")
        rows = entry["samples"]
        trials = {}
        for row in rows:
            if (
                row["backend"] != "hip"
                or tuple(row[k] for k in SHAPE_KEYS) != shape
                or _json({k: row[k] for k in IDENTITY}) != _json(identity)
                or row["repeats"] < 60
            ):
                raise ValueError("mixed benchmark data")
            trials.setdefault(_key(row), set()).add(row["trial"])
        if any(
            len(ids) != runs or min(ids) != 0 or max(ids) != runs - 1
            for ids in trials.values()
        ):
            raise ValueError("missing profile trials")
        computed = rank(rows)
        if any(_json(entry[k]) != _json(v) for k, v in computed.items()):
            raise ValueError("inconsistent ranking")
        choices[shape] = computed["winner"]
    if not choices:
        raise ValueError("empty profile")
    return choices


def save_profile(path, report, binary):
    """Replace the old file only after validating all measurements."""
    path, binary = Path(path), Path(binary)
    if path.resolve() == binary.resolve():
        raise ValueError("profile path must differ from binary")
    _validate(report, binary)
    body = {
        "schema": SCHEMA,
        "binary_sha256": _digest(binary.read_bytes()),
        "report": report,
    }
    payload = _json({**body, "checksum": _digest(_json(body).encode())})
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(payload.encode())
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _lookup(path, identity, shape, binary):
    """A cache miss always requests Meta. C++ still checks buffer compatibility."""
    try:
        binary = Path(binary)
        data = _load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            return None
        checksum = data.pop("checksum")
        if checksum != _digest(_json(data).encode()):
            return None
        report = data["report"]
        if _json(report["provenance"]) != _json(identity) or data[
            "binary_sha256"
        ] != _digest(binary.read_bytes()):
            return None
        return _validate(report, binary).get(shape)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None


def select(path, identity, shape, binary):
    return _lookup(path, identity, shape, binary) or META


def dispatch(binary, path, case):
    binary = Path(binary).resolve()
    with subprocess.Popen(
        [binary, "--dispatch", case],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            line = proc.stdout.readline()
            if not line:
                raise ValueError("benchmark did not provide runtime identity")
            runtime = _load(line)
            identity = {k: runtime[k] for k in IDENTITY}
            shape = tuple(runtime[k] for k in SHAPE_KEYS)
            choice = _lookup(path, identity, shape, binary)
            key = choice or META
            output, _ = proc.communicate(key + "\n")
        finally:
            if proc.poll() is None:
                proc.kill()
    if proc.returncode:
        raise ValueError("GEMV dispatch failed")
    result = _load(output)
    if (
        result["candidate"] not in (META, key)
        or result["meta_exact"] is not True
        or result["op"] != shape[0]
    ):
        raise ValueError("inconsistent dispatch result")
    return {
        **result,
        "requested": key,
        "profile_hit": choice is not None,
        "fallback": choice is None or result["candidate"] != key,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--profile", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        results = [dispatch(args.binary, args.profile, case) for case in args.cases]
        for item in results:
            print(_json(item))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))

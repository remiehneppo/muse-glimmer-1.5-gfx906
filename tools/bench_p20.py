"""Cold-prefix, trace-free MI50 sampling ABBA. Input is one comma-separated ID row per file."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

from .mi50_telemetry import find_mi50_card, sample_device
from .model_dir import model_dir


def summarize(runs, mode):
    if len(runs) < 20 or len(runs) % 4:
        raise ValueError("need at least five complete ABBA rounds")
    ratios, ttft = [], [[], []]
    target_only = 0
    for i in range(0, len(runs), 4):
        a, b, c, d = runs[i : i + 4]
        if [r["arm"] for r in (a, b, c, d)] != ["off", mode, mode, "off"]:
            raise ValueError("invalid ABBA order")
        if len({r["seed"] for r in (a, b, c, d)}) != 1:
            raise ValueError("seed mismatch")
        for row in (b, c):
            actual = row.get("spec_sampling_mode")
            fallback = row.get("spec_fallback_reason")
            cycles = sum(row.get("block_cycles", {}).values())
            if (
                mode == "auto"
                and actual == "off"
                and not cycles
                and fallback in ("target", "cooldown")
            ):
                target_only += 1
                continue
            allowed = {"mixed", "probabilistic", "greedy"} if mode == "auto" else {mode}
            if actual not in allowed or fallback != "" or cycles <= 0:
                raise ValueError(
                    f"missing verify or unexpected sampling mode: {actual}, {fallback}"
                )
        if a["digest"] != d["digest"] or (
            mode == "greedy"
            and (a["digest"] != b["digest"] or a["digest"] != c["digest"])
        ):
            raise ValueError("target parity failure")
        for baseline, spec in ((a, b), (d, c)):
            ratios.append(spec["decode_tok_s"] / baseline["decode_tok_s"])
            ttft[0].append(baseline["ttft_ms"])
            ttft[1].append(spec["ttft_ms"])
    p95 = [sorted(values)[math.ceil(0.95 * len(values)) - 1] for values in ttft]
    return {
        "pairs": len(ratios),
        "target_only_runs": target_only,
        "spec_speedup": statistics.geometric_mean(ratios),
        "target_ttft_p95_ms": p95[0],
        "spec_ttft_p95_ms": p95[1],
        "repeat_matches": sum(
            runs[i + 1]["digest"] == runs[i + 2]["digest"]
            for i in range(0, len(runs), 4)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, nargs="+")
    parser.add_argument(
        "--binary", type=Path, default=Path("build-native-hip/muse-run")
    )
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=262144)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=("greedy", "probabilistic", "auto"),
        default=["greedy", "probabilistic", "auto"],
    )
    parser.add_argument(
        "--block",
        nargs="+",
        choices=("4", "8", "16", "adaptive"),
        default=["4", "8", "16", "adaptive"],
    )
    args = parser.parse_args()
    if args.rounds < 5 or args.tokens < 5:
        parser.error("need >=5 rounds and >=5 generated tokens")
    if os.getenv("HSA_OVERRIDE_GFX_VERSION"):
        parser.error("unset HSA_OVERRIDE_GFX_VERSION")
    dev = find_mi50_card()
    root = model_dir()
    for prompt in args.prompts:
        ids = [int(x) for x in prompt.read_text().strip().split(",")]
        if len(ids) + args.tokens > args.capacity:
            parser.error("reserve space for generated tokens in capacity")
        for adapter in (None, "mrfakename"):
            base = [
                args.binary,
                "--model",
                root / "glimmer-target.mi50",
                "--ids-file",
                prompt,
                "--max-tokens",
                str(args.tokens),
                "--capacity",
                str(args.capacity),
                "--chunk",
                "512",
                "--temp",
                "1",
                "--top-k",
                "64",
                "--top-p",
                ".95",
                "--warmup",
                "--bench",
            ]
            if adapter:
                base += [
                    "--adapter",
                    adapter,
                    "--adapter-strength",
                    ".75",
                    "--adapters-dir",
                    root / "adapters",
                ]
            for mode in args.mode:
                for block in args.block:
                    runs = []
                    for i in range(args.rounds):
                        seed = 906 + i
                        for arm in ("off", mode, mode, "off"):
                            if sample_device(dev)["power_cap_w"] != 178:
                                raise RuntimeError("expected MI50 power cap of 178 W")
                            cmd = base + ["--seed", str(seed)]
                            if arm != "off":
                                cmd += [
                                    "--assistant",
                                    root / "glimmer-assistant.mi50",
                                    "--spec-draft-sampling",
                                    arm,
                                    "--draft-block",
                                    block,
                                ]
                            row = json.loads(subprocess.check_output(cmd))
                            if (
                                row["prefill_tokens_run"] != len(ids)
                                or row["decode_tok_s"] <= 0
                            ):
                                raise ValueError("invalid cold-prefix sample")
                            digest = hashlib.sha256(
                                json.dumps(row.pop("out_ids")).encode()
                            ).hexdigest()
                            runs.append(dict(row, arm=arm, seed=seed, digest=digest))
                    print(
                        json.dumps(
                            dict(
                                prompt=prompt.name,
                                adapter=adapter,
                                mode=mode,
                                prompt_sha256=hashlib.sha256(
                                    prompt.read_bytes()
                                ).hexdigest(),
                                block=block,
                                runs=runs,
                                **summarize(runs, mode),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()

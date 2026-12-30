"""Compare two MI50 Auto schedulers on the same ordered sampling requests."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from .atem import MetaAtemTemplate
from .mi50_telemetry import find_mi50_card, sample_device
from .model_dir import model_dir
from .p17_prompt import PROMPT_SHA256


def requests(root, prompt):
    if prompt:
        data = prompt.read_bytes()
        if hashlib.sha256(data).hexdigest() != PROMPT_SHA256:
            raise ValueError("expected pinned P17 prompt")
        ids = json.loads(data)
        for n in (8192, 32768):
            yield "prefill", ids[:n], 1, 906
            yield "extend", ids[: n + 39], 128, 906
        return

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(root / "target/tokenizer.json"))
    template = MetaAtemTemplate()
    cases = {
        "short": list(map(int, Path("docs/results/short.ids").read_text().split(",")))
    }
    for name, question in (
        (
            "code",
            "Write a Python function that merges overlapping intervals. Include tests.",
        ),
        ("vi", "Vì sao bầu trời có màu xanh? Giải thích cho học sinh lớp 5."),
    ):
        text = template.render(
            [{"role": "user", "content": question}],
            reasoning_effort="low",
            current_date="2026-12-30",
        )
        cases[name] = tokenizer.encode(text, add_special_tokens=False).ids
    for name, ids in cases.items():
        for seed in (906, 907, 908):
            yield name, ids, 32 if name == "short" else 64, seed


def run(binary, mode, root, jobs, context):
    cmd = [
        binary,
        "--serve",
        "--model",
        root / "glimmer-target.mi50",
        "--capacity",
        "262144",
        "--chunk",
        "512",
        "--warmup",
    ]
    if context:
        cmd += [
            "--adaptive-split-k",
            "--adapter",
            "mrfakename",
            "--adapter-strength",
            ".75",
            "--adapters-dir",
            root / "adapters",
            "--kv-cache-vram-mib",
            "1024",
            "--kv-cache-checkpoint-tokens",
            "8192",
            "--kv-cache-min-tokens",
            "512",
        ]
    if mode != "target":
        cmd += [
            "--assistant",
            root / "glimmer-assistant.mi50",
            "--spec-draft-sampling",
            mode,
            "--draft-block",
            "adaptive" if mode == "auto" else "4",
        ]
    payload = "".join(
        json.dumps(
            {
                "ids": ids,
                "request_id": "test",
                "reset": not context,
                "max_tokens": n,
                "temp": 1,
                "seed": seed,
                "top_k": 64,
                "top_p": 0.95,
            }
        )
        + "\n"
        for _, ids, n, seed in jobs
    )
    lines = subprocess.check_output(cmd, text=True, input=payload).splitlines()
    for (case, ids, n, seed), line in zip(jobs, lines, strict=True):
        r = json.loads(line)
        if r.get("prompt_tokens") != len(ids) or r.get("generated_tokens") != n:
            raise ValueError(f"unexpected generation length for {case}")
        if case == "extend" and r["prefill_tokens_run"] != 39:
            raise ValueError("prefix reuse failed")
        if mode in ("greedy", "probabilistic") and n > 1 and not r.get("dflash_cycles"):
            raise ValueError("fixed draft mode skipped verify")
        digest = hashlib.sha256(json.dumps(r.pop("out_ids")).encode()).hexdigest()
        yield dict(arm=mode, case=case, seed=seed, digest=digest, **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "--candidate", type=Path, default=Path("build-native-hip/muse-run")
    )
    parser.add_argument(
        "--prompt", type=Path, help="P17 JSON for the 8K/32K LoRA sessions"
    )
    parser.add_argument(
        "--mode", choices=["auto", "greedy", "probabilistic", "target"], default="auto"
    )
    args = parser.parse_args()
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    root, device = model_dir(), find_mi50_card()
    jobs = list(requests(root, args.prompt))
    binaries = {"base": args.baseline, "new": args.candidate}
    refs = {}
    for index, label in enumerate(("base", "new", "new", "base")):
        if sample_device(device)["power_cap_w"] != 178:
            raise RuntimeError("expected MI50 cap 178 W")
        for row in run(binaries[label], args.mode, root, jobs, bool(args.prompt)):
            key = row["case"], row["prompt_tokens"], row["seed"]
            if (
                args.mode != "auto"
                and refs.setdefault(key, row["digest"]) != row["digest"]
            ):
                raise ValueError(f"output mismatch for {key}")
            print(json.dumps(dict(binary=label, index=index, **row)), flush=True)


if __name__ == "__main__":
    main()

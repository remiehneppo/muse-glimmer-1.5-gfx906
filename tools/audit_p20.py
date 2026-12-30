"""MI50 P20 short holdouts, repeatability and one-token session restore checks."""

import hashlib
import json
import os
import subprocess
from functools import cache

from tokenizers import Tokenizer

from .atem import AtemStreamParser, MetaAtemTemplate, extract_tool_schemas
from .eval_attention_quality import _NEEDLE_FILLER_TEXT, build_needle_prompt
from .mi50_telemetry import inspect_device
from .model_dir import model_dir

root = model_dir()


@cache
def tokenizer():
    return Tokenizer.from_file(str(root / "target/tokenizer.json"))


@cache
def template():
    return MetaAtemTemplate()


def encode(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_station",
            "description": "Return the current temperature of a weather station.",
            "parameters": {
                "type": "object",
                "properties": {"station": {"type": "string"}},
                "required": ["station"],
            },
        },
    }
]


def chat(text, functions=None):
    return encode(
        template().render(
            [{"role": "user", "content": text}],
            tools=functions,
            reasoning_effort="low",
            current_date="2026-12-30",
        )
    )


def prompts():
    for depth in (0.1, 0.5, 0.9):
        ids, _ = build_needle_prompt(
            2048,
            depth,
            encode("\nImportant note: The secret verification passkey is 739154.\n"),
            encode(
                "\nQuestion: What is the secret verification passkey mentioned above?\nAnswer: The secret verification passkey is"
            ),
            filler_ids=encode(_NEEDLE_FILLER_TEXT),
        )
        yield f"needle_{depth}", ids, 16
    yield (
        "python",
        chat(
            "What is the exact output of this Python code? Reply with the number only.\nprint(sum(i*i for i in range(5)))"
        ),
        128,
    )
    yield (
        "tool",
        chat(
            "Call lookup_station for station HN27 now. Do not answer in prose.", tools
        ),
        128,
    )


def score(name, ids):
    text = tokenizer().decode(ids, skip_special_tokens=False)
    if name.startswith("needle"):
        return "739154" in text
    parser = AtemStreamParser(extract_tool_schemas(tools))
    events = parser.feed(text) + parser.finish()
    if name == "python":
        return "".join(v for k, v in events if k == "text").strip() == "30"
    calls = [v for k, v in events if k == "tool_call"]
    return (
        len(calls) == 1
        and calls[0].name == "lookup_station"
        and json.loads(calls[0].arguments) == {"station": "HN27"}
    )


def command(mode, adapter, capacity):
    cmd = [
        "build-native-hip/muse-run",
        "--serve",
        "--model",
        str(root / "glimmer-target.mi50"),
        "--capacity",
        str(capacity),
        "--chunk",
        "512",
    ]
    if adapter:
        cmd += [
            "--adapter",
            adapter,
            "--adapter-strength",
            ".75",
            "--adapters-dir",
            str(root / "adapters"),
        ]
    if mode != "off":
        cmd += [
            "--assistant",
            str(root / "glimmer-assistant.mi50"),
            "--spec-draft-sampling",
            mode,
            "--draft-block",
            "4",
        ]
    return cmd


def run(mode, cases):
    cmd = command(mode, "mrfakename", 4096)
    payload = "".join(
        json.dumps(
            {
                "ids": ids,
                "request_id": name,
                "seed": 906,
                "temp": 1,
                "top_k": 64,
                "top_p": 0.95,
                "reset": True,
                "max_tokens": limit,
            }
        )
        + "\n"
        for name, ids, limit in cases
    )
    output = subprocess.run(
        cmd, input=payload, text=True, stdout=subprocess.PIPE, check=True
    )
    for (name, ids, _), line in zip(cases, output.stdout.splitlines(), strict=True):
        row = json.loads(line)
        if mode != "off" and (
            row.get("spec_sampling_mode") != mode
            or not sum(row["block_cycles"].values())
        ):
            raise ValueError(f"no verification for {name}")
        tokens = row["out_ids"]
        yield {
            "name": name,
            "mode": mode,
            "prompt_tokens": len(ids),
            "generated": len(tokens),
            "digest": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            "passed": score(name, tokens),
            "cycles": sum(row.get("block_cycles", {}).values()),
        }


def restore(tier, adapter):
    cmd = command("probabilistic", adapter, 262144)
    cmd += ["--kv-cache-min-tokens", "1", f"--kv-cache-{tier}-mib", "512"]

    def turn(session, seed=None, reset=False, limit=1):
        row = {
            "ids": [200000, 101, 102 if session == "a" else 104],
            "session_id": session,
            "workspace_id": "demo",
            "max_tokens": limit,
            "temp": 1,
            "top_k": 64,
            "top_p": 0.95,
            "reset": reset,
        }
        if seed is not None:
            row.update(seed=seed)
        return json.dumps(row) + "\n"

    prompt = (
        turn("a", 906)
        + turn("a", limit=16)
        + turn("a", 906, True)
        + turn("b")
        + turn("a", limit=16)
        + turn("a", 907)
        + turn("a", 907, True)
    )
    rows = [
        json.loads(line)
        for line in subprocess.check_output(cmd, input=prompt, text=True).splitlines()
    ]
    ids = [r["out_ids"][0] for r in rows]
    if not (
        ids[0] == ids[2]
        and rows[1]["out_ids"] == rows[4]["out_ids"]
        and all(rows[i]["spec_sampling_mode"] == "probabilistic" for i in (1, 4))
        and ids[5] == ids[6]
        and rows[4][tier + "_hits"] >= 1
    ):
        raise RuntimeError("session RNG restore mismatch")
    return {
        "tier": tier,
        "adapter": adapter,
        "ids": ids,
        "matched_tokens": len(rows[4]["out_ids"]),
        "hit": rows[4][tier + "_hits"],
        "capacity": rows[4]["capacity"],
    }


def main():
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    before = inspect_device()
    if not before["ecc_clean"] or before["power_cap_w"] != 178:
        raise RuntimeError("expected clean ECC and MI50 178 W power cap")
    cases = list(prompts())
    runs = [
        list(run(mode, cases))
        for mode in ("off", "greedy", "probabilistic", "probabilistic")
    ]
    for target, matched, sampled, repeat in zip(*runs, strict=True):
        if not all(r["passed"] for r in (target, matched, sampled, repeat)):
            raise RuntimeError(f"failed holdout: {target['name']}")
        if (
            target["digest"] != matched["digest"]
            or sampled["digest"] != repeat["digest"]
        ):
            raise RuntimeError(f"token parity failure: {target['name']}")
    restores = [
        restore(tier, adapter)
        for tier in ("ram", "vram")
        for adapter in (None, "mrfakename")
    ]
    after = inspect_device()
    if not after["ecc_clean"] or after["ecc"].keys() != before["ecc"].keys():
        raise RuntimeError("incomplete or nonzero ECC counters after audit")
    print(json.dumps({"holdout": runs, "restore": restores}, indent=2))


if __name__ == "__main__":
    main()

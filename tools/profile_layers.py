"""Join separate rocprofv3 passes for fixed grouped Q4 probes on gfx906."""

import csv
import math
import sys
from itertools import pairwise
from pathlib import Path
from statistics import mean


def read_pass(directory, suffix):
    (path,) = directory.rglob("*_" + suffix + ".csv")
    with path.open() as stream:
        yield from csv.DictReader(stream)


def counters(directory):
    result = {}
    for row in read_pass(directory, "counter_collection"):
        entry = result.setdefault(row["Dispatch_Id"], {"name": row["Kernel_Name"]})
        counter = row["Counter_Name"]
        if counter in entry or entry["name"] != row["Kernel_Name"]:
            raise ValueError(f"ambiguous dispatch in {directory}")
        entry[counter] = float(row["Counter_Value"])
    return result


def stages(mode, adaptive=False):
    # Probe positions start at 2048, so all global layers use multiple splits.
    if mode == "pp":
        attention = "prefill_attention_fa2_s" if adaptive else "prefill_attention"
    else:
        attention = "wave_attention" if adaptive else "ordered_attention"
    yield -1, "embed", "embed_lookup_norm"
    yield 0, "input_norm", "batched_rmsnorm_a8"
    mat = "gemm_prefill" if mode == "pp" else "interleaved_gemv"
    for i in range(52):
        yield i, "qkvg", mat
        glob = i % 4 == 3
        yield (
            i,
            "kv_write",
            "qkv_norm_kv_write_global_q4" if glob else "qkv_norm_rope_kv_write",
        )
        yield i, "attention", attention
        if glob or (adaptive and mode == "tg"):
            yield i, "reduce", "attention_splitk_reduce"
        yield i, "a8", "attention_a8"
        yield i, "out", mat
        yield i, "pre_ffn", "batched_post_norm_res_pre_norm_a8"
        yield i, "gate_up", mat
        if mode == "tg":
            yield i, "swiglu1", "batched_swiglu_stage1"
        yield i, "swiglu", "batched_swiglu_a8"
        yield i, "down", mat
        yield i, "res_norm", "batched_post_norm_res"
    if mode == "pp":
        yield 52, "final_norm", "batched_rmsnorm_a8"
        yield 52, "lm_head", "interleaved_gemv"
        yield 52, "softcap", "apply_softcap"
    else:
        yield 52, "lm_head", "tiled_lm_head_greedy_stage1"
        yield 52, "greedy", "greedy_stage2"
        yield 52, "advance", "decode_step_epilogue"


def read_bytes(p):
    # ROCm gfx906 FETCH_SIZE, including both EA interfaces.
    return sum(
        64 * p[k + "_sum"] - 32 * p[k + "_32B_sum"]
        for k in ("TCC_EA_RDREQ", "TCC_EA1_RDREQ")
    )


def trace_samples(trace, schedule, repeats, base):
    # rocprofv3 can flush adjacent dispatches out of order on this single stream.
    trace = sorted(trace, key=lambda row: int(row["Dispatch_Id"]))
    # Skip loader, individual operation probes, graph capture and warmup.
    starts = [
        i for i, r in enumerate(trace) if "::embed_lookup_norm(" in r["Kernel_Name"]
    ][-repeats:]
    if (
        len(starts) != repeats
        or starts[-1] + len(schedule) != len(trace)
        or any(end - start < len(schedule) for start, end in pairwise(starts))
    ):
        raise ValueError(f"{base}: unexpected trace length or missing samples")
    for j, (layer, stage, expected) in enumerate(schedule):
        rows = [trace[start + j] for start in starts]
        for row in rows:
            name = row["Kernel_Name"]
            if "::" + expected not in name or (
                stage == "attention" and "::" + expected + "<" not in name
            ):
                raise ValueError((base, row["Dispatch_Id"], expected, name))
        yield layer, stage, rows


def duration_us(row):
    return (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1000


def profile(root, pos, mode):
    base = str(pos) + mode
    trace = list(read_pass(root / (base + "trace"), "kernel_trace"))
    pmc = counters(root / (base + "pmc"))
    util = counters(root / (base + "ALU"))
    schedule = list(stages(mode))
    repeats = 2 if mode == "pp" else 4
    for layer, stage, rows in trace_samples(trace, schedule, repeats, base):
        samples = []
        for row in rows:
            key = row["Dispatch_Id"]
            name = row["Kernel_Name"]
            p, u = pmc[key], util[key]
            if name != p["name"] or name != u["name"]:
                raise ValueError((base, key, name, p["name"], u["name"]))
            samples.append(
                {
                    "us": duration_us(row),
                    "read_bytes": read_bytes(p),
                    "waves": p["SQ_WAVES_sum"],
                    "valu_inst": p["SQ_INSTS_VALU"],
                    "valu_busy": u["VALUBusy"],
                    "active_lanes": u["VALUUtilization"],
                    "mem_busy": u["MemUnitBusy"],
                }
            )
        kind = (
            "outer"
            if layer not in range(52)
            else ("global" if layer % 4 == 3 else "local")
        )
        yield dict(
            pos=pos,
            mode=mode,
            layer=layer,
            kind=kind,
            stage=stage,
            blocks=math.prod(
                int(row["Grid_Size_" + d]) // int(row["Workgroup_Size_" + d])
                for d in "XYZ"
            ),
            sgpr=row["SGPR_Count"],
            vgpr=row["VGPR_Count"],
            lds=row["LDS_Block_Size"],
            scratch=row["Scratch_Size"],
            **{k: round(mean(s[k] for s in samples), 3) for k in samples[0]},
        )


if __name__ == "__main__":
    writer = None
    for pos in (2048, 32768, 131072):
        for mode in ("pp", "tg"):
            for result in profile(Path(sys.argv[1]), pos, mode):
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=list(result), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(result)

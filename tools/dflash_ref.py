"""Pure-NumPy BF16 reference implementation of DFlash-2 speculative drafter + unit checks."""

from __future__ import annotations

import json
import math
import mmap
import struct
from pathlib import Path

import numpy as np

MASK_TOKEN_ID = 201818
EXPECTED_TAPS = [1, 13, 25, 37, 49]
NUM_LAYERS = 5
HIDDEN_SIZE = 6656
ATTN_Q_HEADS = 32
ATTN_KV_HEADS = 8
HEAD_DIM = 128
CONV_GROUP_SIZE = 16
CONV_NUM_GROUPS = HIDDEN_SIZE // CONV_GROUP_SIZE  # 416
RMS_EPS = 1e-5
ROPE_THETA = 500000.0
SLIDING_WINDOW = 2048
SELECTOR_TOP_K = 16


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE BF16 uint16 using round-to-nearest-even."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = ((u + bias) >> np.uint32(16)).astype(np.uint16)
    nan_val = ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_val, rounded)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    """Widen BF16 uint16 array to exact float32."""
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to exact BF16-representable float32."""
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def rmsnorm_bf16(x: np.ndarray, weight_f32: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    """Uncentered RMSNorm over the last axis: round_bf16(x / rms(x) * w)."""
    xf = np.asarray(x, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32) + eps)
    return round_bf16(xf * inv_rms * weight_f32)


def half_split_rope(x: np.ndarray, positions: np.ndarray, theta: float = ROPE_THETA) -> np.ndarray:
    """Half-split RoPE over [..., head_dim] in FP32, rounded to BF16."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
    angles = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos = round_bf16(np.cos(angles).astype(np.float32))[:, None, :]
    sin = round_bf16(np.sin(angles).astype(np.float32))[:, None, :]
    xf = np.asarray(x, dtype=np.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return round_bf16(np.concatenate([o1, o2], axis=-1))


def apply_dynamic_conv2(
    x: np.ndarray,
    base_kernel_side: np.ndarray,
    k_proj_side: np.ndarray,
    group_size: int = CONV_GROUP_SIZE,
) -> np.ndarray:
    """Two-tap grouped dynamic convolution over block [M, H], clamped at pos 0 inside block.

    base_kernel_side: [2 (tap), H]
    k_proj_side:      [M, 2 (tap), H // group_size]
    """
    m, h = x.shape
    num_groups = h // group_size
    xf = round_bf16(x)
    x_prev = np.zeros_like(xf)
    if m > 1:
        x_prev[1:] = xf[:-1]

    k0 = round_bf16(
        base_kernel_side[0][None, :]
        + np.repeat(k_proj_side[:, 0, :], group_size, axis=-1).reshape(m, num_groups * group_size)
    )
    k1 = round_bf16(
        base_kernel_side[1][None, :]
        + np.repeat(k_proj_side[:, 1, :], group_size, axis=-1).reshape(m, num_groups * group_size)
    )
    return round_bf16(xf * k0 + x_prev * k1)


def bf16_linear(x: np.ndarray, w_bf16_f32: np.ndarray, round_out: bool = True) -> np.ndarray:
    """BF16 x BF16^T linear with FP32 accumulation."""
    y = np.asarray(x, dtype=np.float32) @ np.asarray(w_bf16_f32, dtype=np.float32).T
    return round_bf16(y) if round_out else y


def _select_top_k(row: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(row, dtype=np.float32)
    clean = np.where(np.isfinite(arr), arr, np.float32(-np.inf))
    if not (0 < top_k <= clean.shape[0]):
        raise ValueError("top_k must satisfy 0 < top_k <= vocab size")
    if top_k == clean.shape[0]:
        chosen = list(range(clean.shape[0]))
    else:
        kth_idx = int(np.argpartition(-clean, top_k - 1)[top_k - 1])
        thresh = clean[kth_idx]
        above = np.flatnonzero(clean > thresh)
        need = top_k - above.size
        equal = np.flatnonzero(clean == thresh)[:need] if need > 0 else np.empty(0, dtype=np.int64)
        chosen = above.tolist() + equal.tolist()
    chosen.sort(key=lambda tid: (-float(clean[tid]), int(tid)))
    cand = np.array(chosen[:top_k], dtype=np.int32)
    return cand, clean[cand]


def candidate_selector_greedy(
    anchor_token: int,
    logits: np.ndarray,
    h_sel: np.ndarray,
    pred_codebook: np.ndarray,
    succ_codebook: np.ndarray,
    top_k: int = SELECTOR_TOP_K,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Run DFlash-2 CandidateSelector greedy walk over B-1 predicted positions.

    Tie-breaking is deterministic: top_k candidates are ordered by descending
    unary logit (and smaller token id on exact logit tie), and ties in full
    edge score prefer earlier candidates in that deterministic list.
    """
    slots, vocab = logits.shape
    cand_ids = np.empty((slots, top_k), dtype=np.int32)
    unary_logits = np.empty((slots, top_k), dtype=np.float32)

    for s in range(slots):
        cand_ids[s], unary_logits[s] = _select_top_k(logits[s], top_k)

    selected: list[int] = []
    prev = int(anchor_token)
    for s in range(slots):
        pred_vec = (
            np.asarray(pred_codebook[prev], dtype=np.float32) * np.asarray(h_sel[s], dtype=np.float32)
        )
        succ_vecs = np.asarray(succ_codebook[cand_ids[s]], dtype=np.float32)
        scores = unary_logits[s] + succ_vecs @ pred_vec
        best_idx = int(np.argmax(scores))
        chosen = int(cand_ids[s, best_idx])
        selected.append(chosen)
        prev = chosen
    return selected, cand_ids, unary_logits


class _SafetensorsReader:
    _DTYPES = {
        "U8": np.dtype("<u1"),
        "F16": np.dtype("<f2"),
        "BF16": np.dtype("<u2"),
        "F32": np.dtype("<f4"),
    }

    def __init__(self, path: Path):
        self._f = None
        self._mm = None
        self._data_start = 0
        self.meta = None
        try:
            self._f = path.open("rb")
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
            if len(self._mm) < 8:
                raise ValueError("file too short for header length")
            hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
            if not (0 < hdr_len <= (1 << 20)):
                raise ValueError("invalid header length")
            if 8 + hdr_len > len(self._mm):
                raise ValueError("header length exceeds file size")
            self._data_start = 8 + hdr_len
            self.meta = json.loads(bytes(self._mm[8 : 8 + hdr_len]).decode("utf-8"))
            if not isinstance(self.meta, dict):
                raise ValueError("safetensors header must be a JSON object")
        except Exception:
            self.close()
            raise

    def close(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._f is not None and not self._f.closed:
            self._f.close()
        elif self._f is not None:
            self._f = None

    def array(self, key: str) -> np.ndarray:
        info = self.meta[key]
        if not isinstance(info, dict):
            raise ValueError("safetensors entry must be a dict")
        offsets = info.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            raise ValueError("data_offsets must be a 2-element list/tuple")
        off0, off1 = offsets
        if type(off0) is not int or type(off1) is not int:
            raise ValueError("data_offsets must contain strict ints")
        if not (0 <= off0 <= off1) or self._data_start + off1 > len(self._mm):
            raise ValueError("data_offsets out of bounds")
        shape = info.get("shape")
        if not isinstance(shape, (list, tuple)) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError("shape must be a list/tuple of non-negative strict ints")
        dt = self._DTYPES[info["dtype"]]
        if (off1 - off0) != math.prod(shape) * dt.itemsize:
            raise ValueError("data_offsets size does not match shape and dtype")
        arr = np.frombuffer(
            self._mm, dtype=dt, count=(off1 - off0) // dt.itemsize, offset=self._data_start + off0
        )
        return arr.reshape(tuple(shape))

    def bf16_f32(self, key: str) -> np.ndarray:
        return bf16_u16_to_f32(self.array(key))

    def bf16_rows(self, key: str, row_indices: np.ndarray) -> np.ndarray:
        return bf16_u16_to_f32(self.array(key)[row_indices])

    def _dequant_w4(self, packed: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
        n, half_k = packed.shape
        k = half_k * 2
        q = np.empty((n, k), dtype=np.float32)
        q[:, 0::2] = (packed & np.uint8(0x0F)).astype(np.float32)
        q[:, 1::2] = (packed >> np.uint8(4)).astype(np.float32)
        q = q.reshape(n, k // 256, 256)
        q += offset.astype(np.float32)[..., None]
        q *= scale.astype(np.float32)[..., None]
        return round_bf16(q.reshape(n, k))

    def w4_bf16_rows(self, prefix: str, row_indices: np.ndarray | None = None) -> np.ndarray:
        packed = self.array(prefix + ".weight_packed")
        scale = self.array(prefix + ".weight_scale")
        offset = self.array(prefix + ".weight_offset")
        if row_indices is not None:
            packed = packed[row_indices]
            scale = scale[row_indices]
            offset = offset[row_indices]
        return self._dequant_w4(packed, scale, offset)

    def w4_bf16_slice(self, prefix: str, r0: int, r1: int) -> np.ndarray:
        packed = self.array(prefix + ".weight_packed")[r0:r1]
        scale = self.array(prefix + ".weight_scale")[r0:r1]
        offset = self.array(prefix + ".weight_offset")[r0:r1]
        return self._dequant_w4(packed, scale, offset)


class DFlash2Reference:
    """CPU BF16 reference model loading assistant + target W4 embed/lm_head from safetensors."""

    def __init__(self, assistant_dir: Path, target_dir: Path):
        self.asst = _SafetensorsReader(assistant_dir / "model.safetensors")
        self.tgt0 = _SafetensorsReader(target_dir / "model-00001-of-00004.safetensors")
        self._bf16_cache: dict[str, np.ndarray] = {}
        self.k_cache: list[list[np.ndarray]] = [[] for _ in range(NUM_LAYERS)]
        self.v_cache: list[list[np.ndarray]] = [[] for _ in range(NUM_LAYERS)]
        self.ctx_len = 0

    def close(self):
        self.asst.close()
        self.tgt0.close()

    def reset(self):
        self.k_cache = [[] for _ in range(NUM_LAYERS)]
        self.v_cache = [[] for _ in range(NUM_LAYERS)]
        self.ctx_len = 0

    def _w4_linear(
        self, x: np.ndarray, key: str, round_out: bool = True, chunk_rows: int = 4096
    ) -> np.ndarray:
        n_rows = self.asst.meta[key + ".weight_packed"]["shape"][0]
        xf = np.asarray(x, dtype=np.float32)
        out = np.empty((xf.shape[0], n_rows), dtype=np.float32)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(n_rows, r0 + chunk_rows)
            w_chunk = self.asst.w4_bf16_slice(key, r0, r1)
            out[:, r0:r1] = xf @ w_chunk.T
        return round_bf16(out) if round_out else out

    def _bf16(self, key: str) -> np.ndarray:
        if key not in self._bf16_cache:
            self._bf16_cache[key] = self.asst.bf16_f32(key)
        return self._bf16_cache[key]

    def _embed(self, token_ids: list[int]) -> np.ndarray:
        idx = np.asarray(token_ids, dtype=np.int64)
        return self.tgt0.w4_bf16_rows("model.language_model.embed_tokens", idx)

    def _lm_head_logits(self, pred_hidden: np.ndarray, chunk_rows: int = 4096) -> np.ndarray:
        vocab = self.tgt0.meta["lm_head.weight_packed"]["shape"][0]
        logits = np.empty((pred_hidden.shape[0], vocab), dtype=np.float32)
        xh = np.asarray(pred_hidden, dtype=np.float32)
        for r0 in range(0, vocab, chunk_rows):
            r1 = min(vocab, r0 + chunk_rows)
            w_chunk = self.tgt0.w4_bf16_slice("lm_head", r0, r1)
            logits[:, r0:r1] = xh @ w_chunk.T
        return logits

    def commit_context(self, taps_bf16: np.ndarray) -> np.ndarray:
        """Project [T, 5*6656] hidden taps -> hidden_norm -> append K/V to SWA caches."""
        taps = round_bf16(taps_bf16)
        fc_out = self._w4_linear(taps, "fc")
        ctx_hidden = rmsnorm_bf16(fc_out, self._bf16("hidden_norm.weight"))
        t = ctx_hidden.shape[0]
        pos = np.arange(self.ctx_len, self.ctx_len + t, dtype=np.int64)
        for i in range(NUM_LAYERS):
            p = f"layers.{i}.self_attn."
            k = self._w4_linear(ctx_hidden, p + "k_proj").reshape(t, ATTN_KV_HEADS, HEAD_DIM)
            k = rmsnorm_bf16(k, self._bf16(p + "k_norm.weight"))
            k = half_split_rope(k, pos)
            v = self._w4_linear(ctx_hidden, p + "v_proj").reshape(t, ATTN_KV_HEADS, HEAD_DIM)
            self.k_cache[i].append(k)
            self.v_cache[i].append(v)
        self.ctx_len += t
        return ctx_hidden

    def draft_block(
        self,
        anchor_token: int,
        block_size: int = 16,
        trace_out: dict[str, np.ndarray] | None = None,
    ) -> list[int]:
        ids = [int(anchor_token)] + [MASK_TOKEN_ID] * (block_size - 1)
        h = self._embed(ids)
        if trace_out is not None:
            trace_out["embed"] = h.copy()
        pos = np.arange(self.ctx_len, self.ctx_len + block_size, dtype=np.int64)
        scale = np.float32(1.0 / np.sqrt(float(HEAD_DIM)))

        for i in range(NUM_LAYERS):
            lp = f"layers.{i}."
            ap = lp + "self_attn."
            h_norm = rmsnorm_bf16(h, self._bf16(lp + "input_layernorm.weight"))

            k_attn = bf16_linear(h_norm, self._bf16(lp + "attention_conv.kernel_projection.weight"))
            k_attn = k_attn.reshape(block_size, 2, 2, CONV_NUM_GROUPS)
            attn_base = self._bf16(lp + "attention_conv.base_kernel")
            h_conv0 = apply_dynamic_conv2(h_norm, attn_base[0], k_attn[:, 0])

            q = self._w4_linear(h_conv0, ap + "q_proj").reshape(block_size, ATTN_Q_HEADS, HEAD_DIM)
            k_d = self._w4_linear(h_conv0, ap + "k_proj").reshape(
                block_size, ATTN_KV_HEADS, HEAD_DIM
            )
            v_d = self._w4_linear(h_conv0, ap + "v_proj").reshape(
                block_size, ATTN_KV_HEADS, HEAD_DIM
            )
            q = half_split_rope(rmsnorm_bf16(q, self._bf16(ap + "q_norm.weight")), pos)
            k_d = half_split_rope(rmsnorm_bf16(k_d, self._bf16(ap + "k_norm.weight")), pos)

            if self.ctx_len > 0:
                k_ctx = np.concatenate(self.k_cache[i], axis=0)[-SLIDING_WINDOW:]
                v_ctx = np.concatenate(self.v_cache[i], axis=0)[-SLIDING_WINDOW:]
                k_all = np.concatenate([k_ctx, k_d], axis=0)
                v_all = np.concatenate([v_ctx, v_d], axis=0)
            else:
                k_all, v_all = k_d, v_d

            attn_out = np.empty((block_size, ATTN_Q_HEADS, HEAD_DIM), dtype=np.float32)
            for hq in range(ATTN_Q_HEADS):
                hkv = hq // (ATTN_Q_HEADS // ATTN_KV_HEADS)
                scores = (q[:, hq, :] @ k_all[:, hkv, :].T) * scale
                scores -= np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                attn_out[:, hq, :] = round_bf16(probs @ v_all[:, hkv, :])

            o_raw = self._w4_linear(attn_out.reshape(block_size, ATTN_Q_HEADS * HEAD_DIM), ap + "o_proj")
            o_conv = apply_dynamic_conv2(o_raw, attn_base[1], k_attn[:, 1])
            h = round_bf16(h + o_conv)

            m_norm = rmsnorm_bf16(h, self._bf16(lp + "post_attention_layernorm.weight"))
            k_mlp = bf16_linear(m_norm, self._bf16(lp + "mlp_conv.kernel_projection.weight"))
            k_mlp = k_mlp.reshape(block_size, 2, 2, CONV_NUM_GROUPS)
            mlp_base = self._bf16(lp + "mlp_conv.base_kernel")
            m_conv0 = apply_dynamic_conv2(m_norm, mlp_base[0], k_mlp[:, 0])

            gate = self._w4_linear(m_conv0, lp + "mlp.gate_proj")
            up = self._w4_linear(m_conv0, lp + "mlp.up_proj")
            sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))
            swiglu = round_bf16(gate * sig * up)
            mlp_raw = self._w4_linear(swiglu, lp + "mlp.down_proj")
            mlp_conv = apply_dynamic_conv2(mlp_raw, mlp_base[1], k_mlp[:, 1])
            h = round_bf16(h + mlp_conv)

            if trace_out is not None:
                trace_out[f"layer_{i}"] = h.copy()

        final_h = rmsnorm_bf16(h, self._bf16("norm.weight"))
        pred_h = final_h[1:]
        logits = self._lm_head_logits(pred_h)
        h_sel = bf16_linear(
            pred_h, self._bf16("candidate_selector.hidden_projection.weight")
        )
        slots = logits.shape[0]
        cand_ids = np.empty((slots, SELECTOR_TOP_K), dtype=np.int32)
        unary_logits = np.empty((slots, SELECTOR_TOP_K), dtype=np.float32)
        for s in range(slots):
            cand_ids[s], unary_logits[s] = _select_top_k(logits[s], SELECTOR_TOP_K)
        drafts: list[int] = []
        prev = int(anchor_token)
        for s in range(slots):
            pred_vec = self.asst.bf16_rows(
                "candidate_selector.predecessor_codebook", np.array([prev], dtype=np.int64)
            )[0] * h_sel[s]
            succ_vecs = self.asst.bf16_rows(
                "candidate_selector.successor_codebook", cand_ids[s].astype(np.int64)
            )
            scores = unary_logits[s] + succ_vecs @ pred_vec
            chosen = int(cand_ids[s, int(np.argmax(scores))])
            drafts.append(chosen)
            prev = chosen
        if trace_out is not None:
            trace_out["final_norm"] = final_h.copy()
            trace_out["logits"] = logits.copy()
            trace_out["cand_ids"] = cand_ids
            trace_out["unary_logits"] = unary_logits
            trace_out["drafts"] = np.asarray(drafts, dtype=np.int32)
        return drafts

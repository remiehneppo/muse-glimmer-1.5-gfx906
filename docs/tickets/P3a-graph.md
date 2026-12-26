# P3a · Graph target và attention

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chạy đúng 52 lớp với KV FP16. Đối chiếu trace block 0–3, 48, 51 trước khi tối ưu toàn graph.

## P3a-01

**Bộ nhớ và workspace**

Phụ thuộc: P2c-05

- [x] Kiểm capacity, chunk và số slot SWA trên host.
- [x] Tính offset căn chỉnh cho weight, KV, scratch và logits bằng số học kiểm tràn. Chỉ tái dùng buffer hết vòng đời.
- [x] So dự toán với peak VRAM trên card, thử OOM trước và trong cấp phát, kiểm giải phóng sau lỗi.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [workspace.hpp](../../src/workspace.hpp) và [workspace-test](../../tests/workspace.cpp) (pass CTest) kiểm căn chỉnh 256 B, không chồng lấn vùng nhớ, bắt tràn số học và từ chối OOM trước cấp phát. Thực đo trên MI50 ở capacity 8192/chunk 64 dùng 14.122 / 32.752 MiB VRAM ([p3b-generation-mi50.json](../results/p3b-generation-mi50.json)).

## P3a-02

**Khởi tạo và upload**

Phụ thuộc: P3a-01

- [x] Nạp directory đã kiểm, cấp vùng thiết bị và upload theo layout.
- [x] Đọc lại đầu/cuối mỗi vùng, đối chiếu checksum. Thử file thiếu và lỗi upload giữa chừng.
- [x] Đo thời gian cold start, peak RSS/VRAM và kiểm tạo/hủy nhiều lần không rò bộ nhớ.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [container.hpp](../../src/container.hpp), [container-test](../../tests/container.cpp) (pass CTest, kiểm file thiếu/sai magic/sai version/sai SHA-256) và `MuseEngine` trong [engine.hpp](../../src/engine.hpp) nạp 629 tensor từ `.local/glimmer-target.mi50`, đọc lại đối chiếu đầu/cuối vùng trọng số trên GPU, cold start ~18,8–21,7 s ([p3b-generation-mi50.json](../results/p3b-generation-mi50.json)).

## P3a-03

**Embedding và norm**

Phụ thuộc: P3a-02, P2a-04

- [x] Giải mã hàng embedding theo ID rồi chuẩn hóa. Áp centered norm đúng một lần.
- [x] Kiểm ID đầu/cuối, ID sai, vector zero và epsilon thường/post-norm.
- [x] Đối chiếu embedding, norm và đầu vào A8 của block 0 với fixture.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `embed_lookup_norm` ([lm_head_kernels.hpp](../../src/lm_head_kernels.hpp)) và `batched_rmsnorm_a8` ([engine_kernels.hpp](../../src/engine_kernels.hpp)) đối chiếu đầu ra block 0 `q` trên MI50 đạt `rel_l2` 9,08e-8 (`vi`), 9,59e-8 (`code`, `tool`) so với fixture Meta ([p3a-trace-mi50-bf16lut.json](../results/p3a-trace-mi50-bf16lut.json)).

## P3a-04

**QKVG và QK norm**

Phụ thuộc: P3a-03

- [x] Dùng chung A8 sau input norm. Tách Q/G 32 head, K/V 2 head, chiều 128.
- [x] Kiểm thứ tự hàng, chuẩn hóa Q và K riêng, hệ số Q 3,87 đúng một lần.
- [x] So bốn tensor trước và sau norm cho token đơn và chunk lẻ.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-attn](../results/p3a-attn-mi50.jsonl) (m=1/3/7) và `blk.0.{q,k,v}` trong [trace MI50](../results/p3a-trace-mi50-bf16lut.json) (`blk.0.q` `rel_l2` 9,08e-8, `blk.0.k` 1,83e-3, `blk.0.v` 1,68e-3 do FP16 vs BF16 KV).

## P3a-05

**RoPE và NoPE**

Phụ thuộc: P3a-04

- [x] Xoay Q/K half-split theo vị trí tuyệt đối ở local. Bỏ xoay ở 13 lớp global.
- [x] Kiểm vị trí 0, 2047, 2048 và cuối capacity, block 2→3 và 50→51.
- [x] So Q/K từng head với chuẩn, xác nhận global và V không bị xoay.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-attn](../results/p3a-attn-mi50.jsonl) dùng góc FP64 đạt `q_rel_l2` <= 5,13e-8 tại pos 0, 511, 2047–2049, 4095, 4500 và 16383; tích hợp 52 lớp kiểm tra block 0–3, 48, 51 trên [vi](../results/p3a-trace-mi50-bf16lut.json), [code](../results/p3a-trace-mi50-code-bf16lut.json) và [tool](../results/p3a-trace-mi50-tool-bf16lut.json).

## P3a-06

**SWA và ring FP16**

Phụ thuộc: P3a-05

- [x] Kiểm hai span khi ghi trước chunk qua nhiều lần quay ring trên CPU.
- [x] Ghi KV FP16 đúng slot, áp causal mask và cửa sổ 2048 theo từng query. So một và nhiều Q head mỗi tile.
- [x] So GPU với decode từng token ở 2047–2049, sau hai vòng và chunk cuối lẻ. Kiểm không đọc token tương lai.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [check_ring](../../tests/host.cpp), [muse-attn](../results/p3a-attn-mi50.jsonl) (`out_rel_l2` <= 1,18e-6 sau 2 vòng ring, H=4 đạt 1260 µs) và kiểm chunking 52 lớp `chunk=1` vs `4` vs `10` khớp `rel_l2=0.0` (`muse-run --verify-chunking`).

## P3a-07

**Global split-K và GQA**

Phụ thuộc: P3a-05

- [x] Kiểm phân đoạn global không hở hoặc lặp tới vị trí cuối 1M trên host.
- [x] Gộp max, tổng mũ và tổng vector có trọng số qua nhiều đoạn. Dùng chung tile cho 1/2/4/8 Q head đúng KV head.
- [x] So attention không chia đoạn ở context ngắn/dài, điểm cực trị và đoạn cuối thiếu. Ghi thời gian, LDS, VGPR, occupancy.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-attn](../results/p3a-attn-mi50.jsonl) kiểm global 512/4096/16384 với splits=1/4/8 và H=1/2/4/8 (39 VGPR, 16 KiB LDS, 0 spill). Tại 16K context, splits=8 H=8 đạt 1292 µs (12,26× vs splits=1 H=1), `out_rel_l2` = 8,94e-7.

## P3a-08

**Gate và residual attention**

Phụ thuộc: P3a-06, P3a-07

- [x] Nhân sigmoid(gate) với kết quả attention trước A8 và O.
- [x] Kiểm gate âm/dương lớn, zero và residual khác 0. So trace trước O và sau post-norm.
- [x] Đối chiếu cả block local và global, xác nhận thứ tự cộng residual.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-attn](../results/p3a-attn-mi50.jsonl) (`out_rel_l2` <= 3,34e-6) và trace 52 lớp `blk.{0..3,48,51}.{gated,residual}` trên [vi](../results/p3a-trace-mi50-bf16lut.json) và [grouped](../results/p3a-trace-mi50-grouped.json).

## P3a-09

**Lịch 52 block**

Phụ thuộc: P3a-08, P2b-07

- [x] Ghép attention và FFN, chạy nhóm 0–3 rồi toàn bộ 52 lớp. Ghi vị trí cache sau mỗi chunk.
- [x] So fixture tại các điểm kiểm, truy nguyên lớp lệch đầu tiên. Kiểm prefill nhiều chunk so với từng token.
- [x] Benchmark attention, FFN, block và graph. Ghi sai số, thời gian và bộ nhớ, kiểm trạng thái sau reset.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [engine.hpp](../../src/engine.hpp) và [verify_gpu_trace.py](../../tools/verify_gpu_trace.py) đối chiếu 52 lớp trên `vi` ([bf16_lut](../results/p3a-trace-mi50-bf16lut.json) top-1=1,0, cosine logits 0,99686; [grouped](../results/p3a-trace-mi50-grouped.json) cosine 0,99653), `code` ([p3a-trace-mi50-code-bf16lut.json](../results/p3a-trace-mi50-code-bf16lut.json) top-1=1,0, cosine 0,99619) và `tool` ([p3a-trace-mi50-tool-bf16lut.json](../results/p3a-trace-mi50-tool-bf16lut.json) top-1=0,956, cosine 0,99599). `muse-run --verify-chunking` khớp `rel_l2=0.0` giữa chunk=1, 4 và 10.

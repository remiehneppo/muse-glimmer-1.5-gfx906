# P3c · Phiên và điều phối

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — So kết quả với chạy từ đầu và đo TTFT trước khi mở DFlash-2. Không chia sẻ KV giữa các phiên.

## P3c-01

**Nhận diện prefix**

Phụ thuộc: P3b-04

- [x] Kiểm quan hệ tiền tố theo ID khi nối, trùng, ngắn hơn và phân nhánh.
- [x] Lưu ID đã ghi KV, vị trí tuyệt đối, revision, tokenizer, chế độ KV và validity của logits cuối.
- [x] Kiểm token vừa lấy mẫu chưa ghi, hậu tố rỗng, đổi mode và reset. Hủy cache khi không tương thích.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [PrefixState](../../src/prefix.hpp) và [tests/prefix.cpp](../../tests/prefix.cpp) trên CPU, kết hợp `muse-run --test-prefix-reuse` trên MI50 xác nhận tái sử dụng KV prefix khớp từng token với chạy lạnh từ đầu (16 token, warm TTFT 158,24 vs cold 188,76 ms).

## P3c-02

**Tái sử dụng KV trong phiên**

Phụ thuộc: P3c-01, P3b-05

- [x] Chạy riêng hậu tố, dùng logits hợp lệ khi trùng. Tính lại khi mất lịch sử SWA.
- [x] Kiểm [sửa chunk cuối trong một phiên target](../results/mi50-single-agent.md) qua biên vòng SWA, đối chiếu ID greedy với reset và đo TTFT.
- [x] So logits và ID với chạy từ đầu cho nối, trùng, rút ngắn, phân nhánh và hai vòng ring.
- [x] Ghi số ID thực sự xử lý, TTFT lạnh/ấm và peak VRAM cho cùng prompt.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `muse-run --test-prefix-reuse` (`grouped`, `capacity=8192`) khớp từng token với chạy lạnh từ đầu cả 5 kịch bản: nối 12 token (`prefill_tokens_run=6`, warm `160,72` vs cold `140,23 ms`), trùng (`prefill_tokens_run=0`, warm `0,06 ms`), rút ngắn (`6/6`), phân nhánh (`6/6`), và qua hai vòng SWA ring (`4120 -> 4136`, `prefill_tokens_run=16`, warm `227,39 ms` vs cold `21338,59 ms`, `peak_vram=14184 MiB`), cộng thêm `muse-run --serve` và `tools/chat.py --interactive`; log [p3c-prefix-reuse-mi50.json](../results/p3c-prefix-reuse-mi50.json).

## P3c-03

**Một stream và workspace**

Phụ thuộc: P3b-05

- [x] Cấp phát trước decode, đưa vị trí và trạng thái sampler lên GPU.
- [x] Dùng profiler kiểm không cấp phát hay đồng bộ host theo lớp. Kiểm reset, lỗi và số lần copy.
- [x] So kết quả với đường chuẩn, lưu timeline, số launch, khoảng trống GPU và p50/p95.

Bằng chứng: 26/12/2026 · MI50 32 GiB · Đưa `off_decode_pos`, `off_decode_tok`, `off_rope_freq`, `off_swiglu_peaks` vào [WorkspacePlan](../../src/workspace.hpp), thêm `batched_post_norm_res_pre_norm_a8` (48 VGPR, 0 spill), `batched_swiglu_stage1/a8_stage2` (78 block, 19 VGPR, 0 spill) và `tiled_lm_head_greedy_stage1` (8-lane gộp, 23 VGPR, 0 spill) trong [MuseEngine](../../src/engine.hpp); `ctest` 18/18 đạt, `vi` `bf16_lut` giữ `top1=1,0`, `ppl=24,35` ([p3c-trace-vi-mi50.json](../results/p3c-trace-vi-mi50.json)), `grouped` M=128 `verify-chunking` `rel_l2=0,0`; decode `grouped` rút từ `38,05 ms` (`26,27 tok/s`, 630 launch) xuống `33,47 ms` (`29,88 tok/s`, 577 launch, `p50=33,50 ms`, `p95=33,88 ms`, `host_gap=0,01 ms`); prefill M=128 đạt `380,91 tok/s`; log [p3c-decode-baseline-mi50.json](../results/p3c-decode-baseline-mi50.json), [p3c-decode-profile-mi50.jsonl](../results/p3c-decode-profile-mi50.jsonl), [p3c-prefill-check-mi50.jsonl](../results/p3c-prefill-check-mi50.jsonl).

## P3c-04

**Đánh giá HIP Graphs**

Phụ thuộc: P3c-02, P3c-03

- [x] Thêm [trace thời gian từng layer](../INFERENCE_LOGGING.md) theo request, kiểm tra bật/tắt giữa các lượt và giữ đường HIP Graph khi không trace.
- [x] Từ timeline, ghi quyết định có cần capture decode shape cố định hay không.
- [x] Nếu thử capture, kiểm đổi shape, buffer, prefix, replay và fallback. Nếu bỏ qua, ghi bằng chứng chi phí launch thấp.
- [x] So chất lượng, TTFT và latency khi có thử nghiệm. Ghi đường mặc định và lý do chọn.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `muse-run --test-graph` kiểm capture/replay HIP Graph (1 launch/bước) cho `grouped` greedy (`graph_on 29,33 tok/s`, `p50=34,00 ms`, `p95=34,87 ms` vs `graph_off 28,83 tok/s`, `p50=34,84 ms`, 1 capture/63 replay), top-k/top-p giữ RNG trên GPU (`1 capture/63 replay`), vượt biên split-K `pos=2040->2059` (`2 capture/19 replay`), prefix + `reset()`, và fallback `--no-graph`; 100% khớp từng token; log [p3c-hip-graph-mi50.json](../results/p3c-hip-graph-mi50.json). Mặc định bật HIP Graph cho GPU-sampler (`--no-graph` để tắt).

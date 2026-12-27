# P11 · Cache KV tầng VRAM và batched decode

[Bảng tiến độ](README.md) · [ADR-0002](../adr/ADR-0002-tiered-kv-and-batched-decode.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p11-tier-1-hbm2-session-cache-coalesced-dma--batched-decode-tier-t3t2-adr-0002)

**Điều kiện kết thúc** — Chốt `ADR-0002`, tận dụng 17,5 GiB HBM2 nhàn rỗi làm L1 Session Pool, tối ưu PCIe Gen3 cho L2 RAM và phục vụ đồng thời `B=2..8` phiên cách ly nghiêm ngặt theo `workspace_id`.

## P11-01

**Chốt ADR-0002 và quy hoạch WorkspacePlan đa slot kèm VRAM pool**

Phụ thuộc: P4-05

- [ ] Hoàn thiện thông số bộ nhớ trong `docs/adr/ADR-0002-tiered-kv-and-batched-decode.md` (`162,5 MiB/slot` ở `16K, chunk=512`; `227,5 MiB/slot` ở `32K, chunk=512`) và chuyển trạng thái sang `Đã chấp nhận`.
- [ ] Mở rộng `WorkspacePlan` hỗ trợ `--batch-slots S` (`1..8`) và `--kv-cache-vram-mib` với kiểm tra tràn số và báo lỗi VRAM tường minh (`check_vram`).
- [ ] Cập nhật `tests/workspace.cpp` kiểm thử phân bổ VRAM cho các tổ hợp `S ∈ {1, 4, 8}`, `GlobalQ4`/`Fp16` và `--vram-matrix`.

## P11-02

**Coalesced PCIe DMA hai bộ đệm và kernel scatter-gather KV**

Phụ thuộc: P11-01

- [ ] Thêm `KvTransfer::copy_blocks` dùng hai vùng `hipHostMalloc` `64 MiB` luân phiên, `memcpy` song song và chỉ phát 1 lệnh `hipMemcpyAsync` cho mỗi batch block.
- [ ] Viết kernel `kv_scatter_gather_planes` trên GPU chuyển đổi giữa vùng staging phẳng và 78/26 mặt phẳng KV ring/global.
- [ ] Chạy `muse-run --verify-cache 32768` xác nhận khớp byte 100% và đo `tools/bench_sessions.py` kiểm tốc độ khôi phục từ RAM đạt `>= 10,5 GB/s` (`<= 11 ms` ở 8K).

## P11-03

**Tầng L1 HBM2 Session Pool tràn LRU xuống L2 Host RAM**

Phụ thuộc: P11-02

- [ ] Thêm `VramSlab` vào `src/session_cache.hpp` cho phép giữ block 512 token trên HBM2 (phục hồi D2D) và tự động giáng cấp block LRU sang L2 DDR4 RAM khi vượt `--kv-cache-vram-mib`.
- [ ] Mở rộng `tests/session_cache.cpp` kiểm tra đầy đủ vòng đời promote, demote L1->L2, eviction, chia sẻ block Radix và `clear_cache` theo workspace/session.
- [ ] Đo `tools/bench_sessions.py` xác nhận L1 VRAM hit ở 8K đạt `< 0,3 ms` (zero-copy slab handle) hoặc `<= 0,40 ms` (D2D copy `115,9 MB`).

## P11-04

**Multi-slot KV và bước Batched Decode B=1..8 với HIP Graph**

Phụ thuộc: P11-01

- [ ] Mở rộng `qkv_norm_rope_kv_write` và `wave_attention` nhận mảng thiết bị `d_slot_ids[B]` và `d_positions[B]` để xử lý `B` phiên độc lập trong cùng bước `M = B`.
- [ ] Triển khai `MuseEngine::enqueue_batched_decode_step(B)` dùng chung 1 lượt đọc trọng số qua `interleaved_gemv<Groups, B>` (`B <= 4`) / `gemm_prefill<8>` (`B = 5..8`) và capture `hipGraphExec_t` theo bậc `B_pad ∈ {1, 2, 4, 8}`.
- [ ] Đối chiếu bit-exact từng token của từng slot trong batch `B=4, 8` (gồm cả đường batched `lm_head`) khớp với chạy đơn lẻ `B=1` trên MI50 và đo tổng thông lượng đạt `>= 135 tok/s` tại `B=4..8`.

## P11-05

**Lập lịch continuous batching cách ly theo workspace trong serve và HTTP**

Phụ thuộc: P11-03, P11-04

- [ ] Nâng cấp vòng điều phối `--serve` trong `src/muse_run.hip.cpp` thành bộ lập lịch liên tục nhiều slot, xen kẽ chunk prefill mới giữa các bước decode batch.
- [ ] Cập nhật `tools/server.py` đẩy đồng thời tối đa `S` request không khóa tuần tự một `asyncio.Lock` cho toàn GPU, bảo đảm khóa `PrefixKey::workspace` và hủy đơn lẻ qua `request_id`.
- [ ] Chạy `tests/test_server.py`, kiểm tra cách ly multi-workspace và đo `tools/bench_agent.py` với `4–32` phiên xác nhận giảm `> 70%` độ trễ hàng đợi `p50`.

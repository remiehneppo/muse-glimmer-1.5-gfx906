# P11 · Cache KV tầng VRAM và batched decode

[Bảng tiến độ](README.md) · [ADR-0002](../adr/ADR-0002-tiered-kv-and-batched-decode.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p11-tier-1-hbm2-session-cache-coalesced-dma--batched-decode-tier-t3t2-adr-0002)

**Điều kiện kết thúc** — Chốt `ADR-0002`, tận dụng 17,5 GiB HBM2 nhàn rỗi làm L1 Session Pool, tối ưu PCIe Gen3 cho L2 RAM và phục vụ đồng thời `B=2..8` phiên cách ly nghiêm ngặt theo `workspace_id`.

## P11-01

**Chốt ADR-0002 và quy hoạch WorkspacePlan đa slot kèm VRAM pool**

Phụ thuộc: P4-05

- [x] Hoàn thiện thông số bộ nhớ trong `docs/adr/ADR-0002-tiered-kv-and-batched-decode.md` (`162,5 MiB/slot` ở `16K, chunk=512`; `227,5 MiB/slot` ở `32K, chunk=512`) và chuyển trạng thái sang `Đã chấp nhận`.
- [x] Mở rộng `WorkspacePlan` hỗ trợ `--batch-slots S` (`1..8`) và `--kv-cache-vram-mib` với kiểm tra tràn số và báo lỗi VRAM tường minh (`check_vram`).
- [x] Cập nhật `tests/workspace.cpp` kiểm thử phân bổ VRAM cho các tổ hợp `S ∈ {1, 4, 8}`, `GlobalQ4`/`Fp16` và `--vram-matrix`.

Bằng chứng: 2026-12-28, `ADR-0002` chuyển `Đã chấp nhận`, `ctest` 16/16 (`workspace` PASS), `muse-run --vram-matrix --chunk 512 --batch-slots 4 --kv-cache-vram-mib 4096` trên MI50 (`16K q4` 4 slots + 4 GiB = `19171/32732 MiB`, `128K q4` 4 slots + 4 GiB = `21162 MiB`).

## P11-02

**Coalesced PCIe DMA hai bộ đệm và kernel scatter-gather KV**

Phụ thuộc: P11-01

- [x] Thêm `KvTransfer::copy_blocks` dùng pool pinned L2 giới hạn `2 GiB` (zero-memcpy DMA trực tiếp) cùng hai vùng `hipHostMalloc` `2 MiB` chuẩn DDIO dự phòng cho pageable, `memcpy` 4 luồng và 1 lệnh `hipMemcpyAsync` liền khối mỗi block/batch.
- [x] Viết kernel `kv_scatter_gather_planes_kernel` trên GPU (xoay chunk theo `(plane, bi)` tránh HBM2 partition camping, đạt **`726,75 GB/s`** / `0,319 ms` ở 8K) chuyển đổi giữa vùng staging phẳng và 78/26 mặt phẳng KV ring/global.
- [x] Chạy `muse-run --verify-cache 32768` xác nhận khớp byte 100% (`18,360 ms`, `11,88 GB/s`) và `tools/bench_sessions.py --tokens 8192`: **`restore_ms p50 = 9,862 ms` (`11,75 GB/s`, `3,06×` nhanh hơn `30,16 ms`)**.

Bằng chứng: 2026-12-28, `check-isa.sh` 10/10 Wave64 zero spill (`muse_run`: 139 kernels), MI50 `verify-cache 32768` (`cache_exact=true`, `218,1 MB`, `18,360 ms` = `11,88 GB/s`), `verify-cache 131072` (`627,0 MB`, `53,890 ms` = `11,64 GB/s`), `bench_sessions.py --tokens 8192 --vram-mib 0` (`s=1`: `9,862/10,284 ms`, `s=4`: `10,004/10,384 ms`, `cold_save_ms=15,965 ms`), lưu tại [p11-02-03-vram-cache-mi50.json](../results/p11-02-03-vram-cache-mi50.json).

## P11-03

**Tầng L1 HBM2 Session Pool tràn LRU xuống L2 Host RAM**

Phụ thuộc: P11-02

- [x] Kiểm thử lỗi promote block dùng chung và hạch toán logits khi L1 đầy trong `tests/session_cache.cpp`.

- [x] Thêm `VramSlab` / `VramAllocator` vào `src/session_cache.hpp` cho phép giữ block 512 token, `logits` (`808 KB`) và assistant ring (`40 MiB`) trên HBM2 (phục hồi D2D) và tự động giáng cấp block LRU sang L2 DDR4 RAM khi vượt `--kv-cache-vram-mib` (`demotions=63` kiểm khớp byte tại `32K`).
- [x] Mở rộng `tests/session_cache.cpp` kiểm tra đầy đủ vòng đời promote, demote L1->L2, eviction, chia sẻ block Radix, chế độ L1-only và `clear_cache` theo workspace/session.
- [x] Đo `tools/bench_sessions.py --tokens 8192 --vram-mib 4096`: kernel D2D **`0,319 ms` (`726,75 GB/s`)**, end-to-end `restore_ms p50 = 0,495 ms (s=4) / 0,572 ms (s=1)` (`ttft_ms p50 = 1,04–1,12 ms`, **`60,9×` nhanh hơn L2 cũ**); `128K` L1 hit: **`2,483 ms`** (so với `53,890 ms` L2 RAM).

Bằng chứng: 2026-12-28, `ctest` 16/16 (`session-cache` + `test_server` PASS), MI50 `verify-cache 32768 --kv-cache-vram-mib 4096` (`1,056 ms`, `vram_hits=1`), `verify-cache 32768 --kv-cache-vram-mib 64` (`vram_demotions=63`, `cache_exact=true`), `verify-cache 4096` real (`0,732 ms`), `verify-cache 131072 --kv-cache-vram-mib 4096` (`2,483 ms`, `save=2,115 ms`, `cache_exact=true`), `bench_sessions.py --tokens 8192 --vram-mib 4096` (`s=1`: `0,572 ms`, `s=4`: `0,495 ms`), lưu tại [p11-02-03-vram-cache-mi50.json](../results/p11-02-03-vram-cache-mi50.json). Ghi chú: end-to-end `0,495–0,572 ms` gồm `logits` D2D + radix + sync quanh kernel D2D `0,319 ms`.

## P11-04

**Multi-slot KV và bước Batched Decode B=1..8 với HIP Graph**

Phụ thuộc: P11-01

- [ ] Mở rộng `qkv_norm_rope_kv_write` và `wave_attention` nhận mảng thiết bị `d_slot_ids[B]` và `d_positions[B]` để xử lý `B` phiên độc lập trong cùng bước `M = B`.
- [ ] Triển khai `MuseEngine::enqueue_batched_decode_step(B)` dùng chung 1 lượt đọc trọng số qua `interleaved_gemv<Groups, B>` (`B <= 4`) / `gemm_prefill<8>` (`B = 5..8`) và capture `hipGraphExec_t` theo bậc `B_pad ∈ {1, 2, 4, 8}`.
- [ ] Đối chiếu bit-exact từng token của từng slot trong batch `B=4, 8` (gồm cả đường batched `lm_head`) khớp với chạy đơn lẻ `B=1` trên MI50 và đo tổng thông lượng đạt `>= 135 tok/s` tại `B=4..8`.

## P11-05

**Lập lịch continuous batching cách ly theo workspace trong serve và HTTP**

Phụ thuộc: P11-03, P11-04

- [x] Nâng cấp vòng điều phối `--serve` trong `src/muse_run.hip.cpp` thành bộ lập lịch liên tục nhiều slot, xen kẽ chunk prefill mới giữa các bước decode batch.
- [x] Cập nhật `tools/server.py` đẩy đồng thời tối đa `S` request không khóa tuần tự một `asyncio.Lock` cho toàn GPU, bảo đảm khóa `PrefixKey::workspace` và hủy đơn lẻ qua `request_id`.
- [ ] Chạy `tests/test_server.py`, kiểm tra cách ly multi-workspace và đo `tools/bench_agent.py` với `4–32` phiên xác nhận giảm `> 70%` độ trễ hàng đợi `p50`.

Bằng chứng: [P21](P21-multi-request.md) đã kiểm tra S=2..3 qua gateway với attention tách đoạn. Cổng B=4..8 và chỉ tiêu queue của P11 còn mở.

# ADR-0002: Phân tầng KV Session Cache (L1 HBM2 VRAM + L2 Host RAM) và Continuous Batched Decode trên MI50 32 GiB

**Trạng thái:** Đã chấp nhận (`2026-12-28`) · Nghiệm thu tại [P11-01](../tickets/P11-vram-cache-and-batching.md#p11-01) (ưu tiên `P11-01/02/03` L1 HBM2 + L2 Coalesced DMA cho kịch bản coding agent 1 người dùng `B=1` ngữ cảnh dài `128K–512K+`; hoãn triển khai `P11-04/05` batched decode phía sau `--batch-slots 1`).

## Bối cảnh

Sau Đợt 6 ([SESSION_CACHE.md](../SESSION_CACHE.md)), engine và gateway `tools/server.py` xử lý các yêu cầu tuần tự theo batch `B=1` và chỉ lưu snapshot KV ở Host DDR4 RAM (`SessionCache`). Số liệu đo thực tế trên MI50 32 GiB (`32.732 MiB` khả dụng) và host Xeon E5-2686 v4 (PCIe Gen3 x16 `12,4 GB/s`) chỉ ra ba nút thắt lớn:

1. **Lãng phí ~17,5 GiB HBM2 tốc độ 770,5 GB/s**: Ở cấu hình phục vụ mặc định (`capacity=32768`, `GlobalQ4`), target `grouped` chỉ chiếm `~14,6 GiB` VRAM, bỏ trống hơn nửa dung lượng HBM2 của card.
2. **Băng thông `KvTransfer` bị phân mảnh trên PCIe Gen3**: `KvTransfer::copy` thực hiện `std::memcpy` đơn luồng sang bộ đệm pinned rồi phát 26–78 lệnh `hipMemcpyAsync` kích thước nhỏ (`80–256 KiB`) kèm `hipStreamSynchronize` sau mỗi block 512 token, khiến tốc độ khôi phục 8K từ RAM chỉ đạt `3,84–4,47 GB/s` (`30,16 ms`, bằng ~33% trần PCIe Gen3).
3. **Bỏ phí 95,4% năng lực tính toán khi decode đa phiên**: Tại `M=1`, một bước sinh token phải đọc toàn bộ `13,97 GB` trọng số nhưng chỉ dùng `2,31 / 50,0 TOPS` (`4,6%`). Trong bài đo 32 coding agent đồng thời ([mi50-round6-agent.jsonl](../results/mi50-round6-agent.jsonl)), phục vụ tuần tự `B=1` làm độ trễ hàng đợi `p50` vọt lên `14.099 ms`.

![Hình: Kiến trúc bộ nhớ 32 GiB HBM2 và 6 trụ cột tối ưu P8–P13](../diagrams/H01-mi50-execution-and-memory-hierarchy.drawio)

## Quyết định

1. **Gộp DMA PCIe theo lô với double-buffering và GPU scatter/gather (`P11-02`)**: Bổ sung `KvTransfer::copy_blocks` dùng hai vùng `hipHostMalloc` `64 MiB` luân phiên với `std::memcpy` song song và chỉ phát 1 lệnh `hipMemcpyAsync` liền khối lên VRAM staging, sau đó kernel `kv_scatter_gather_planes` rải/gom vào 78/26 mặt phẳng KV ở tốc độ HBM2 `770 GB/s`.
2. **Phân tầng KV Session Cache 2 lớp L1 HBM2 + L2 DDR4 (`P11-03`)**: Bổ sung `--kv-cache-vram-mib` (mặc định `0` cho CLI đơn lẻ, `8192–12288 MiB` cho gateway) làm tầng L1 `VramSlab` dùng chung cây Radix hiện có. Truy cập trúng L1 trên `8K` (`115,9 MB` KV = `81,8 MB` SWA + `34,1 MB` Global) chạm sàn vật lý D2D `~0,30 ms` ở băng thông `762–795 GB/s`, vì vậy chỉ đạt `< 0,3 ms` bằng cơ chế trỏ trực tiếp (zero-copy slab handle) hoặc đặt ngân sách `<= 0,40 ms` nếu dùng `hipMemcpyDeviceToDevice`; khi L1 đầy, block LRU tự động giáng cấp bất đồng bộ xuống L2 DDR4 RAM thay vì bị hủy.
3. **Multi-Slot KV và Continuous Batched Decode `B=1..8` (`P11-04`, `P11-05`)**: Mở rộng `WorkspacePlan` cấp `--batch-slots S` (`S <= 8`). Dung lượng VRAM thực mỗi slot: **`162,5 MiB/slot`** ở `16K GlobalQ4, chunk=512` (`ring=2560`: `97,5 MiB` SWA + `65,0 MiB` Global), `147,9 MiB/slot` ở `16K, chunk=128`, và **`227,5 MiB/slot`** ở `32K, chunk=512`. Bộ lập lịch trong `tools/server.py` và `--serve` gom tối đa `B <= S` phiên đang decode thành một bước forward `M = B` (dùng chung 1 lượt đọc trọng số qua `interleaved_gemv<Groups, B>` cho `B <= 4` hoặc `gemm_prefill<8>` cho `B = 5..8`, tách slot tại kernel attention) và duy trì cách ly tuyệt đối theo `workspace_id`.

## Các phương án đã cân nhắc

- **Giữ `SessionCache` chỉ ở RAM và bật nén LZ4**: Đã đo trong Đợt 6 ([mi50-round6-parity.json](../results/mi50-round6-parity.json)), LZ4 không tiết kiệm đủ 5% trên block 512 token nên vẫn chiếm `23,45 MB`, trong khi làm thời gian lưu tăng từ `17,63` lên `29,52 ms`. Loại vì chậm hơn và không giải quyết nghẽn `B=1`.
- **Chạy nhiều tiến trình worker trên cùng MI50**: Mỗi tiến trình nạp bản sao trọng số `13,7 GiB`, 2 tiến trình đã vượt quá `27,4 GiB` chưa tính KV và scratch, không vừa MI50 32 GiB. Loại.
- **Triển khai PagedAttention hạt mịn 16 token ngay từ đầu**: Yêu cầu viết lại toàn bộ bảng trang cho 39 lớp SWA ring + 13 lớp Global Q4 nhóm 32. Chọn giải pháp block 512 token cho cache và `S <= 8` slot liên tiếp/ring cho decode để giữ nguyên `kv_q4_kernels.hpp` và bảo toàn tốc độ `wave_attention`.

## Hệ quả

- **Tích cực**: Thời gian khôi phục 8K giảm từ `30,16 ms` xuống `< 0,3 ms` (zero-copy L1) hoặc `<= 0,40 ms` (D2D L1) và `<= 11 ms` (L2 RAM); tổng thông lượng phục vụ đa phiên `B=4..8` kỳ vọng tăng lên `~135–170 tok/s`, giảm >70% thời gian chờ hàng đợi.
- **Tiêu cực / Đánh đổi**: Tăng độ phức tạp của `WorkspacePlan`, `KvTransfer` và vòng điều phối `--serve`; tăng tiêu thụ VRAM theo số slot `S` (`162,5 MiB/slot` tại `16K, chunk=512`; `227,5 MiB/slot` tại `32K, chunk=512`) và vùng L1 pool cấu hình.
- **Rủi ro & Giảm thiểu**: Rủi ro rò rỉ KV giữa các `workspace_id` hoặc lệch `HIP Graph` theo `B` được kiểm soát bằng `PrefixKey::workspace`, padding `B_pad ∈ {1, 2, 4, 8}` trong `DecodeGraphKey`, **cổng kiểm parity bit-exact giữa `B=1..4` (`interleaved_gemv`), `B=5..8` (`gemm_prefill<8>`) và batched `lm_head` so với chạy đơn `B=1`**, cùng bộ test fuzzing trộn nhiều `workspace_id`, hủy giữa chừng và tràn L1→L2 bắt buộc ở `P11-05`.

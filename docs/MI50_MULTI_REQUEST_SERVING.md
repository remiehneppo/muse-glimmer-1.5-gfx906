# Phục vụ nhiều request trên một MI50

Khảo sát T0 ngày 30/12/2026 trước khi triển khai. Xem [kết quả thử nghiệm P21](results/mi50-p21.md) và [ADR-0005](adr/ADR-0005-multi-request.md) cho phiên bản mới. Đề xuất triển khai theo [ADR-0002](adr/ADR-0002-tiered-kv-and-batched-decode.md) và [P11-04/05](tickets/P11-vram-cache-and-batching.md#p11-04). Các ticket này còn mở.

**Khuyến nghị thử hai slot dùng chung một bản trọng số.** Tách hai câu hỏi khi đo. Request ngắn có thể bắt đầu trong khi request dài đang sinh hay không? Tổng số token hữu ích mỗi giây có tăng so với cấu hình một phiên có DFlash-2 hay không?

## Kiểm tra trực tiếp

Gateway chạy grouped, GlobalQ4, capacity 262144, chunk 512, L1 10240 MiB, RAM 24576 MiB, tối đa 3 session cache, adaptive split-K, DFlash-2 adaptive, vision và mrfakename 0.75. Số session cache là giới hạn lưu trạng thái. CLI tại thời điểm khảo sát từ chối chạy thật với nhiều slot dù có hỗ trợ tính dung lượng qua `--vram-matrix`.

Pi Coding Agent dùng provider muse, model muse-glimmer-1.5-30b để rà soát gateway. Request hoàn tất với 1909 token, 63,15 token/s theo log. Sau đó hai client cùng vượt qua một barrier và gửi POST streaming tới `/v1/chat/completions`, temperature 0, max_tokens 64, prompt “Count up from 1 to 200 in words.” và tương tự từ 2. Kết quả từ log inference cục bộ lúc 20h13 giờ Việt Nam và đồng hồ monotonic phía client.

| Request theo thứ tự xử lý | Chờ khóa | TTFT engine | Đến first_token từ lúc vào hàng | Client hoàn tất | HTTP / token |
|---|---:|---:|---:|---:|---:|
| 1 | 0,75 ms | 391,19 ms | 394,16 ms | 1,444 s | 200 / 64 |
| 2 | 1427,65 ms | 394,16 ms | 1824,59 ms | 2,724 s | 200 / 64 |

Cả hai có sự kiện SSE sau khoảng 16 ms. Dùng [first_token.elapsed_ms](../tools/serve_backend.py#L1395) để thấy thời gian chờ. Trong thử nghiệm, health báo busy và một yêu cầu chờ, phản hồi trong 2,7–6,4 ms. Trước thử nghiệm, log lúc 20h08 ghi nhận một lượt chờ 15,95 s và nhận token đầu sau 56,79 s. Một lượt khác bị hủy sau khi đã chờ 44,60 s. Chưa xác định nguyên nhân hủy. Một cặp thử chỉ xác nhận việc xếp hàng.

Trong cửa sổ lấy mẫu 2 giây từ 20h12 đến 20h13, health luôn báo engine sống, GPU busy tối đa 100%, nhiệt độ edge tối đa 52 °C, VRAM tối đa khoảng 30991 MiB, các bộ đếm CE/UE đọc được đều bằng 0. Sau thử nghiệm, metrics báo 0 failed, 0 restart và 2 lượt hủy đã có từ trước. Đây là quan sát ngắn, chưa kiểm tra tải kéo dài.

## Ba phương án

| Phương án | Lợi ích | Chi phí và điều kiện chọn |
|---|---|---|
| 1. Giữ B=1, hàng đợi giới hạn theo workspace, luân phiên có tăng ưu tiên theo thời gian chờ | Giảm tình trạng một agent chiếm hết hàng đợi. Có thể trả 429 kèm Retry-After khi quá tải | Request đang chạy vẫn chặn request mới. Chỉ dùng như bước đệm |
| 2. Hai slot thường trú, xen kẽ prefill và continuous batching | Một slot kết thúc có thể nhận việc ngay. Hai hàng decode dùng chung lần đọc trọng số | Cần đổi giao thức, tách KV và trạng thái sinh. Ưu tiên phương án này |
| 3. Cấp phát KV theo trang cho các lớp global, giữ SWA dạng ring | Giảm phần KV đặt trước khi đa số phiên ngắn và một số ít phiên rất dài | Cần bảng trang, quản lý vòng đời, kernel và kiểm thử mới. Chỉ làm khi số đo cho thấy slot cố định giới hạn số phiên. Xem lại ADR trước khi đổi |

[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md#backend) tách hàng đợi HTTP khỏi server_context, gom các sequence tương thích vào một lần llama_decode. [vLLM](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill) ưu tiên decode và dùng ngân sách token còn lại cho prefill. [Strata-inference](https://github.com/SuperLLMModel/Strata-inference/blob/main/docs/BATCHING.md) nhận từng prompt và xen decode giữa các chunk theo thời gian thực đo. Áp dụng trên MI50 bằng cách đo thời gian mỗi chunk, thử 64/128/256/512 token và chọn theo p95 khoảng cách token của stream đang chạy. Dành lượt cho prompt chờ lâu để tránh bỏ đói. [PagedAttention](https://arxiv.org/abs/2309.06180) là tham chiếu cho phương án 3.

## Ngân sách bộ nhớ

Theo [Plan](../src/plan.hpp#L11), [WorkspacePlan](../src/workspace.hpp#L140) và [Q4](../src/kv_q4_kernels.hpp#L22), với chunk 512, mỗi slot cần 39 × 2 × 2560 × 512 byte cho SWA và 13 × 2 × capacity × 160 byte cho global KV.

| Capacity mỗi slot | KV target mỗi slot | Tổng 2 slot | Tổng 4 slot |
|---|---:|---:|---:|
| 32K | 227,5 MiB | 455 MiB | 910 MiB |
| 128K | 617,5 MiB | 1235 MiB | 2470 MiB |
| 256K | 1137,5 MiB | 2275 MiB | 4550 MiB |

Đỉnh do engine báo là 31126/32752 MiB. Nếu giữ nguyên phần còn lại và thêm một slot 256K, chỉ còn khoảng 489 MiB trước chi phí graph, scratch mới và trạng thái assistant. Thử L1 8192 MiB cho 2 × 256K ở lần chạy benchmark riêng, kiểm tra đỉnh thực, tỷ lệ hit và DMA xuống RAM. Chưa xác nhận cấu hình này vừa bộ nhớ. Tránh nhân bản tiến trình vì mỗi worker nạp lại trọng số.

## Thứ tự thử nghiệm

1. **Giao thức và cách ly.** [Backend](../tools/serve_backend.py#L698) giữ khóa từ lúc [nhận việc](../tools/serve_backend.py#L1049) đến [dọn trạng thái](../tools/serve_backend.py#L1461). [Vòng native](../src/muse_run.hip.cpp#L1531) chạy handle_line tuần tự. Thêm phiên bản JSONL có mã nội bộ duy nhất cho submit, token, ACK, cancel, error và done. Một đầu đọc stdout và một đầu ghi stdin. Ánh xạ mã tới workspace đã xác thực và request_id. Chặn ACK cũ sau tái sử dụng slot. Giới hạn buffer theo stream, tạm dừng riêng slot đọc chậm. Thay [next/stop trần](../tools/serve_backend.py#L1417) và [SIGUSR1](../tools/serve_backend.py#L827) bằng điều khiển theo mã khi S > 1. Nếu process chết, kết thúc rõ ràng toàn bộ request liên quan.
2. **Hai slot với decode luân phiên B=1 làm đối chứng.** Mỗi slot có vị trí, KV, sampler/RNG, stop, lịch sử và checkpoint riêng. Một scheduler C++ sở hữu GPU. Giữ CLI cũ mặc định S=1. Thử text target-only trước, cùng adapter, không trộn vision hoặc DFlash vào batch đầu tiên. Xếp các request chưa tương thích vào lượt riêng, bảo toàn cấu hình người dùng.
3. **Gộp decode B=2 rồi B=4.** Truyền slot và position theo hàng cho RoPE, ghi KV và attention. Kiểm tra cả lm_head, padding và slot kết thúc sớm. Giữ workspace và adapter trong PrefixKey, adapter và B_pad trong DecodeGraphKey. Chỉ mở DFlash đa phiên sau khi tách KV assistant, draft, rollback và RNG từng slot theo [ADR-0004](adr/ADR-0004-dflash-sampling.md). Assistant giữ W4A16/BF16.
4. **Đo trước khi đổi mặc định.** So sánh S=1 có và không DFlash, S=2 luân phiên và S=2 batched cùng dữ liệu. Chạy 1/2/4/8/16/32 client, prompt ngắn xen 32K/256K, cache nóng/lạnh, hủy giữa chừng, client chậm và trùng ID khác workspace. Dùng [bench_agent](../tools/bench_agent.py) trong phiên benchmark riêng với max_tokens 128 trở lên. Đo queue p50/p95, TTFT gồm chờ, khoảng cách token p95, token/s mỗi stream và tổng, VRAM, lỗi và restart. So khớp greedy bit-exact từng slot theo lịch fixed với B=1, chạy trace 52 lớp, CTest và ISA Wave64 không spill. Giữ thay đổi thứ tự cộng sau adaptive-split-k. Mốc giảm trên 70% queue p50 và ít nhất 135 token/s tại B=4..8 là mục tiêu P11, chưa có số đo xác nhận.

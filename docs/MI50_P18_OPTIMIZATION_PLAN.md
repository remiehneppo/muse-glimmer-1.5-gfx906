# P18 · Tối ưu độ trễ cho coding agent trên MI50

[Kết quả](results/mi50-p18.md) · [Checklist](tickets/P18-agent.md) · [Nền P17](results/mi50-p17.md)

Mục tiêu là giảm thời gian từ lúc gửi yêu cầu đến khi nhận đủ câu trả lời trên một MI50 32 GiB. Đo riêng thời gian nạp model, token đầu (TTFT), decode và tổng thời gian từng lượt. Tách prompt mới khỏi nối tiếp, sửa cuối, chuyển phiên và phục hồi. Một lượt nạp 8K có thể chiếm phần lớn thời gian của cả chuỗi và che mất hồi quy ở lượt ngắn.

Đã hoàn tất đo kernel, KV phiên và [kiểm tra chính sách DFlash](results/mi50-p18.md#p18-03--chọn-block-dflash). [P18-01](results/mi50-p18.md#p18-01--gemm-prefill) giữ GEMM hiện tại vì TTFT chỉ giảm dưới 0,3%. [P18-02](results/mi50-p18.md#p18-02--global-attention) giữ bố trí LDS hiện tại vì cả ba biến thể chậm hơn tại 32K và 128K. [P18-05](results/mi50-p18.md#p18-05--gemv-và-lm-head) giữ HIP Graph và GEMV hiện tại. [P18-06](results/mi50-p18.md#p18-06--gateway-và-cache-phiên) xác nhận phục hồi KV giữa hai workspace tách biệt và sửa ghi nhận thời gian tokenize.

**[Nghiệm thu P18-07](results/mi50-p18.md#p18-07--nghiệm-thu).** Hoàn thành 8/8 thử nghiệm. Tổng thời gian hai yêu cầu giảm 2,63%, chưa đạt mục tiêu 5%. Giữ mặc định. TTFT 4K khi bật DFlash và cache giảm 3,38%.

## Thứ tự triển khai

1. **P18-00 · Định vị chi phí.** Dùng P17, grouped W4A8, Global Q4, adaptive shift 8 và chunk 512. Đo kernel trên prompt thật 2K và probe 32K. Tách 39 lớp local và 13 lớp global, tính cả reduce. Lưu VGPR, LDS, số launch và thời gian GPU.
2. **P18-04 · KV phiên.** Bỏ thu tap và chiếu KV assistant cho chunk sẽ bị ghi đè hoàn toàn trước checkpoint kế tiếp. Đối chiếu vòng BF16 trung gian, cuối prompt và ID sau restore. Giữ lịch checkpoint hiện có.
3. **P18-03 · DFlash.** Đo ms/token phát cho block 4/8/16, adaptive và target đơn trên code, JSON, tiếng Việt. Tính cả draft, verify, rollback và commit. Thử dừng sớm khi chi phí vượt target ở hai chu kỳ liên tiếp. Đo chi phí lấy timestamp và tách dữ liệu chọn chính sách khỏi holdout.
4. **P18-01 · GEMM prefill.** Bắt đầu từ gate/up và down. Đo M=64/128/256/512, thay một tham số tile hoặc số wave mỗi lần. Loại cấu hình spill, đổi thứ tự cộng fixed hoặc chỉ thắng microbenchmark. Kiểm tra lại TTFT 2K/8K/32K.
5. **P18-02 · Attention.** Đo riêng đọc Q4, tính attention và reduce ở 32K/128K. Ưu tiên tái sử dụng dữ liệu giữa các head GQA. Mọi thay đổi thứ tự cộng phải nằm sau adaptive và qua kiểm định chất lượng P17.
6. **P18-05 · Decode.** Đo GEMV và LM head khi dùng HIP Graph, theo dõi băng thông đọc và số lần capture. Chạy greedy 128 token trên KV thật, báo p50 và p95.
7. **P18-06 · Gateway.** Đo từ client tới SSE đầu và cuối, so với JSONL nội bộ, tách tokenize, xếp hàng và restore. Kiểm tra huỷ request, cách ly workspace và giới hạn cache.
8. **P18-07 · Nghiệm thu.** Chạy lại từng cấu hình được giữ và tổ hợp cuối. Công bố cả trường hợp chậm hơn và lệnh quay về cấu hình nền.

## Tiêu chí đề xuất

- Sàng lọc bằng ABBA với cùng ID, một worker GPU mỗi lần. Khi quyết định thay mặc định, chạy ít nhất ba vòng ABBA, báo trung vị và độ phân tán theo từng workload. Mục tiêu giảm ít nhất 5% tổng thời gian tác vụ, không tăng TTFT ngắn hoặc p95 decode quá 2%. Ghi VRAM, công suất đo được và token/J. Giữ giới hạn 178 W.
- Tách probe KV giả khỏi TTFT thật. Không gộp số đo có profiler vào ABBA. So sánh prompt dài bằng cùng số token đầu ra, kiểm tra số token thật đã prefill và số token cache hit.
- Bảo toàn trọng số QAT và thứ tự cộng FP32 của lịch fixed. Đối chiếu trace 52 lớp, greedy ID và kiểm tra Wave64, zero spill. Nếu thay đổi số học adaptive, chạy lại KL, PPL, top-1 và needle theo [P17](MI50_P17_OPTIMIZATION_PLAN.md). Giữ DFlash BF16 và LoRA ở chế độ tùy chọn.

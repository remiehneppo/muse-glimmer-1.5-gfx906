# T20 — K17 và K18 · Tối ưu prefill và TTFT

ACTIVE · Chính · Phụ thuộc a sau [T07](T07-gemv.md), b sau a và [T18](T18-cli.md)

## Thực hiện

<a id="t20a"></a>

**T20a sau T07**. Thử K17 trên Gate/Up và Down ở M=16,64,512 và đuôi 65. Dùng K03/K04 và cùng mẫu T08 như T07. So [các layout](../BENCHMARK.md#layout-ab) trên cả hai đường. Kiểm số học, chi phí unpack theo tile, LDS và spill. Sau khi cố định layout, đếm tài nguyên và kiểm disassembly của K17. So nạp trước một bước khi trace cho thấy chờ dữ liệu, ghi cả tác động lên occupancy và phần dư. Ghi quyết định 144/148 B theo vai trò cho T14 và T16 trước khi chuyển sang bước b. Đây là phép thử shape, chưa đo TTFT.

- [ ] Ghi lựa chọn layout cho từng vai trò và log M=1,16,64,65,512. Cho phép T14/T16 bắt đầu khi bước này xong.

**T20b sau T18 và T20a**. Hoàn thiện K17 và K18 FP16. So M=1 với tiled, kiểm ring tại W và R, mask từng query, phần dư và append. Đo prompt mới, quét microbatch theo [T20](../BENCHMARK.md). Kiểm lại các thay đổi K03 và SwiGLU của T14 ở M>1. Thử chia sẻ weight cho 2/4/8 cột ở phần dư và append ngắn. Khi chấm điểm, kiểm ID kế tiếp qua biên chunk. So ứng viên với layout gốc trên tập tuning. T21 dùng lại đường này.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] T20a đối chiếu layout cho cả GEMV và GEMM FFN. T20b so pp512/2048/8192, cold và warm TTFT, append, tg128 và peak. Kiểm M=1,5,6,16,17,32,33,48,49,64,65,512, biên W và R, phần dư và token cuối.
- [ ] Lưu lệnh, manifest, log và kết quả T20 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.

# P19 · Giảm thời gian chờ khi sửa prompt

[Kết quả](results/mi50-p19.md) · [Checklist](tickets/P19-agent.md) · [Nghiệm thu P18](results/mi50-p18.md#p18-07--nghiệm-thu)

P18 giảm 2,63% tổng thời gian trên hai prompt mới. Với coding agent, một thay đổi nhỏ ở cuối yêu cầu cũng có thể khiến engine phải nạp lại hàng nghìn token. P19 đo phần có thể tái sử dụng trong chuỗi nhiều lượt. Đánh giá riêng chi phí lưu thêm KV ở các lượt không sửa.

## Thử nghiệm

1. **P19-00 · Đối chứng.** Lưu binary P18 và hash. Nạp 512 token, nối 2.560 token, sửa ID cuối, đổi phiên và trở về. Tách target đơn và DFlash. Dùng checkpoint định kỳ 4.096 và ngân sách VRAM 1.024 MiB.
2. **P19-01 · Checkpoint trước chunk cuối.** Thêm tối đa một mốc mỗi lần prefill. Giữ mốc định kỳ và cuối prompt. Kiểm tra vị trí RoPE, cửa sổ BF16 của assistant và prefix không thẳng hàng. Nếu không cấp cache, từ chối cờ mới.
3. **P19-02 · Áp lực cache.** Quét ngân sách 128/256/512 MiB, RAM, VRAM và hai tầng. So với lưu mỗi 512 token. Đo tỷ lệ hit, số lần đẩy xuống RAM, số lần loại checkpoint, giới hạn phiên và độ trễ phục hồi sau huỷ.
4. **P19-03 · Phạm vi sửa.** Tách chèn, xoá và thay thế tại các vị trí cách cuối 1/128/512/513/2.048 token. Đo cả tool result, prompt chỉ nối và trường hợp không có chunk nào tái sử dụng được. Đối chiếu ID với cùng lịch prefill.
5. **P19-04 · Gateway.** Replay Chat và Responses qua loopback với hai workspace. Đo SSE nội dung đầu và DONE, kiểm tra huỷ, cách ly và khả năng quay về chế độ cũ. Tách thời gian model khỏi tokenize và hàng đợi.
6. **P19-05 · Nghiệm thu.** Chạy ba vòng ABBA trên hội thoại độc lập ở 4K và 32K. Báo trung vị, MAD, VRAM, điện năng và token/J cho từng tải. Công bố cả chi phí khi không có sửa cuối.

## Tiêu chí đề xuất

Để cân nhắc bật mặc định, cần giảm ít nhất 10% tổng thời gian trên tải có sửa, không tăng TTFT ở lượt chỉ nối hoặc p95 decode quá 2%, giữ ngân sách hai tầng và không có sai khác ID khi lịch số học giống nhau. Một vòng ABBA chỉ dùng để sàng lọc. Giữ nguyên trọng số, thứ tự cộng, cache key, giới hạn điện 178 W và chế độ LoRA hiện có. Các thử nghiệm đổi thứ tự cộng phải qua cổng chất lượng P17. Chạy một worker GPU mỗi lần.

# ADR 0005 · Lịch thực thi tĩnh

Lịch tĩnh 13 nhóm 3 local + 1 global, một stream HIP. Đo eager trước. Chỉ thử capture khi có lợi ích đủ lớn, hủy trạng thái dở dang khi lỗi sau ghi KV.

T07/T20a có thể thay thứ tự nạp trước và phép tính độc lập trong cùng kernel. [T26](../tickets/T26-persistent.md) chỉ thí nghiệm persistent kernel trong phạm vi FFN sau khi có mốc T22. Lịch eager vẫn là chuẩn đối chiếu. Tách thử nghiệm giữ workgroup xử lý nhiều tile khỏi thử nghiệm giảm số launch. Giữ nguyên thứ tự phụ thuộc giữa các layer và quy tắc commit KV.

[Cơ sở](../RESEARCH.md) · [Điều kiện bật](../BENCHMARK.md)

# P19 · Giảm thời gian chờ khi sửa prompt

[Kế hoạch](../MI50_P19_OPTIMIZATION_PLAN.md) · [Kết quả](../results/mi50-p19.md)

## P19-00

**Đối chứng nhiều lượt (T1)**

Phụ thuộc: P18-07

- [x] Lưu binary, hash và replay năm lượt trên prompt P18.
- [x] So sánh phần prefill lại cho target đơn và DFlash.

Bằng chứng: [Đối chứng năm lượt](../results/mi50-p19.md#đo-trên-vram).

## P19-01

**Lưu thêm checkpoint trước chunk cuối (T2)**

Phụ thuộc: P19-00

- [x] Đồng bộ cờ engine và gateway, kiểm tra điều kiện ngân sách và biên SWA.
- [x] Đo ABBA VRAM, kiểm tra ID sau đổi phiên và prefix lệch biên trên RAM.

Bằng chứng: [Kiểm tra checkpoint](../results/mi50-p19.md#kiểm-tra-ram-và-dflash).

## P19-02

**Áp lực cache (T2)**

Phụ thuộc: P19-01

- [ ] Đo RAM, VRAM và hai tầng trên ba ngân sách.
- [ ] Kiểm tra loại checkpoint, huỷ và giới hạn phiên.

## P19-03

**Phạm vi sửa và tool result (T1)**

Phụ thuộc: P19-01

- [ ] Đo chèn, xoá, thay thế trên năm khoảng cách và lượt chỉ nối.
- [ ] Đối chiếu ID và lượng KV có thể dùng lại trên tool result.

## P19-04

**Gateway nhiều workspace (T1)**

Phụ thuộc: P19-02, P19-03

- [ ] Đo Chat, Responses và các mốc SSE.
- [ ] Kiểm tra huỷ, cách ly và quay về chế độ cũ.

## P19-05

**Nghiệm thu (T2)**

Phụ thuộc: P19-04

- [ ] Đo ba vòng ABBA trên 4K và 32K độc lập.
- [ ] Kiểm tra hồi quy, tài nguyên và quyết định mặc định.

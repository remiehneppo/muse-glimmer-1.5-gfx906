# P17 · Tối ưu prefill và decode context dài trên MI50

[Kế hoạch, KPI và lệnh đo](../MI50_P17_OPTIMIZATION_PLAN.md) · [Kết quả P17](../results/mi50-p17.md) · [Kết quả P16](../results/mi50-p16.md) · [Tiến độ](README.md)

## P17-00

**Đo nền P16 (T1)**

Phụ thuộc: P16-02

- [x] Lưu binary, hash, flags và tập ID thật. Đo fixed và adaptive nạp đủ 32K và adaptive 128K.
- [x] Đo fixed 128K và cả hai lịch 256K, lặp lại các lượt nền.
- [x] Ghi TTFT, decode p50/p95, VRAM, điện năng và probe 512K, gần 1M.

Bằng chứng: [Kết quả P17](../results/mi50-p17.md#nền-p16).

## P17-01

**Split-K cho decode dài (T2)**

Phụ thuộc: P17-00

- [x] So shift 8/9, đo partial, reduction 512 segment và workgroup trống.
- [x] Kiểm tra biên segment, cache, HIP Graph, parity target/verify và chất lượng trước khi chọn dispatch.

Bằng chứng: [Kết quả P17](../results/mi50-p17.md#split-k).

## P17-02

**Dense Flash Attention Wave64 (T2)**

Phụ thuộc: P17-00

- [x] Đo riêng Wave64, register blocking và packed Q4 LDS trên tile đầy và tile biên.
- [x] Đối chiếu ISA, occupancy, trace và TTFT toàn prompt 4K với P16. Ghi quyết định cho từng kernel.

Bằng chứng: [Dense FA2](../results/mi50-p17.md#dense-fa2).

## P17-03

**Sparse thích ứng theo layer và context (T3)**

Phụ thuộc: P17-00

- [x] Đo độ nhạy từng layer, K=128/192/256 và nhóm 1/2/4 hàng. Kiểm tra causal.
- [x] Đo top-K Wave64 với nhóm 1/2/4 hàng, đối chiếu danh sách cũ và CPU.
- [x] Hiệu chỉnh fallback dense trên tập riêng. Ngưỡng thử nghiệm giữ dense ở cả 13 layer trên đoạn kiểm tra.
- [x] Kiểm định holdout và needle để quyết định về sparse decode. Needle 20K đạt 3/3 nhưng holdout Python trượt PPL và top-1. Dừng ứng viên này, chưa đủ điều kiện mở rộng tới 256K.

Bằng chứng: [Kết quả P17](../results/mi50-p17.md#sparse-prefill).

## P17-04

**GEMM Gate/Up và Down (T2)**

Phụ thuộc: P17-00

- [x] Đo ba register tile, kiểm tra spill và đối chiếu gemm_ref trên dữ liệu tổng hợp repack.
- [x] Đo lịch metadata, chia sẻ tổng activation và fusion epilogue Gate/Up với SwiGLU.
- [x] So bit-exact với gemm_ref, loại spill và kiểm tra mức tăng trên engine với 10 cặp mỗi độ dài.

Bằng chứng: [Kết quả P17](../results/mi50-p17.md#gemm).

## P17-05

**DFlash và lookup theo chi phí (T2)**

Phụ thuộc: P17-01

- [x] Đo calibration, acceptance, block 4/8/16 và bypass trên probe code 128K.
- [x] Đo lại theo context với nhiều block cố định và prompt không lặp.
- [x] Chạy ABBA target, lookup, DFlash và hybrid trên code, chat, reasoning và tool calling. Kiểm tra greedy, rollback và streaming.

Bằng chứng: [Streaming và speculation](../results/mi50-p17.md#streaming-và-speculation) · [Probe và kiểm định](../results/mi50-p17.md#kiểm-định).

## P17-06

**Tái sử dụng KV nhiều lượt (T2)**

Phụ thuộc: P17-00

- [x] Đo cold, append, sửa đuôi, chuyển phiên và restore RAM so với tính lại suffix.
- [x] Kiểm tra radix, checkpoint, VRAM và copy bất đồng bộ theo ADR-0002. Đối chiếu token và TTFT.

Bằng chứng: [Kết quả P17](../results/mi50-p17.md#cache).

## P17-07

**Tích hợp và nghiệm thu (T2)**

Phụ thuộc: P17-01, P17-02, P17-03, P17-04, P17-05, P17-06

- [x] So Dense Quality với phần đủ điều kiện của Long Context Turbo trên prompt thật 32K và tám tình huống ngắn. Giữ mặc định hiện tại vì TTFT ngắn tăng trên 2%.
- [x] Chạy các cổng kiểm định kỹ thuật, lưu báo cáo và cập nhật tài liệu, dashboard. Không phát hành preset. Chưa xác nhận chất lượng dài tới 256K.

Bằng chứng: [Nghiệm thu P17-07](../results/mi50-p17.md#nghiệm-thu-p17-07) · [Kiểm định](../results/mi50-p17.md#kiểm-định) · [ABBA và chất lượng](../results/mi50-p17d.json) · [Checkpoint](../results/mi50-p17d-checkpoint.json).

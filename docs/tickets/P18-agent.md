# P18 · Tối ưu độ trễ cho coding agent

[Kế hoạch và tiêu chí](../MI50_P18_OPTIMIZATION_PLAN.md) · [Số đo](../results/mi50-p18.md)

## P18-00

**Đo chi phí kernel (T1)**

Phụ thuộc: P17-07

- [x] Ghi trace thật 2K và probe 32K cho prefill và decode trên P17.
- [x] Kiểm tra lịch 52 lớp, tách attention local/global và báo tài nguyên.

Bằng chứng: [Trace P18](../results/mi50-p18.md#kernel).

## P18-04

**Giảm chi phí DFlash giữa các checkpoint (T2)**

Phụ thuộc: P18-00

- [x] Kiểm tra biên chunk, prefix lệch, checkpoint dày và vòng BF16 sau ghi đè.
- [x] So ID tại checkpoint trung gian với prefill mới, đo ABBA cold, append, edit, switch và restore.

Bằng chứng: [Cache phiên](../results/mi50-p18.md#cache-phiên).

## P18-03

**Chọn block theo chi phí DFlash (T2)**

Phụ thuộc: P18-04

- [x] Đo chi phí trên code, JSON, tiếng Việt cho target và bốn lịch draft.
- [x] Kiểm tra chính sách dừng sớm trên holdout và ghi quyết định.

Bằng chứng: [Đo chi phí, kiểm tra chính sách và quyết định](../results/mi50-p18.md#p18-03--chọn-block-dflash).

## P18-01

**GEMM prefill (T2)**

Phụ thuộc: P18-00

- [x] Đo tile gate/up và down theo M và mức sử dụng VGPR.
- [x] Đối chiếu trace và TTFT trên ba độ dài.

Bằng chứng: [GEMM, TTFT và trace fixed](../results/mi50-p18.md#p18-01--gemm-prefill).

## P18-02

**Global attention (T2)**

Phụ thuộc: P18-00

- [x] Đo tái sử dụng Q4 và chi phí reduce ở 32K và 128K.
- [x] Kiểm chứng số học, chất lượng và prefill thật.

Bằng chứng: [Trace 32K và 128K, kiểm tra từng byte và ABBA 4K](../results/mi50-p18.md#p18-02--global-attention).

## P18-05

**GEMV và LM head (T2)**

Phụ thuộc: P18-00

- [x] Đo băng thông và chi phí HIP Graph khi decode.
- [x] So p50, p95 và greedy ID cho 128 bước decode.

Bằng chứng: [Trace 32K, ABBA và kiểm tra 128 bước decode](../results/mi50-p18.md#p18-05--gemv-và-lm-head).

## P18-06

**Độ trễ gateway (T1)**

Phụ thuộc: P18-04

- [x] Phân rã SSE đầu và cuối so với JSONL.
- [x] Kiểm tra huỷ, cách ly workspace và áp lực cache.

Bằng chứng: [Đo loopback, huỷ và phục hồi cache](../results/mi50-p18.md#p18-06--gateway-và-cache-phiên).

## P18-07

**Nghiệm thu hệ thống (T2)**

Phụ thuộc: P18-01, P18-02, P18-03, P18-04, P18-05, P18-06

- [x] Chạy ABBA tổ hợp trên holdout, báo hồi quy và điện năng.
- [x] Xác nhận các cổng chất lượng, mặc định và cách quay về bản nền.

Bằng chứng: [Nghiệm thu ba vòng ABBA](../results/mi50-p18.md#p18-07--nghiệm-thu). Tổng thời gian giảm 2,63%, chưa đạt ngưỡng 5%. Giữ mặc định.

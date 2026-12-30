# P2b · Autotuner và FFN

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có profile chạy được trên đúng stack, đường dự phòng và kết quả so sánh FFN trước/sau fusion.

## P2b-01

**Danh mục kernel**

Phụ thuộc: P2a-07

- [x] Đặt ID ổn định cho từng kernel, shape, dtype, layout và yêu cầu căn chỉnh.
- [x] Liệt kê kernel hợp lệ theo M/N/K và cung cấp đường chuẩn tương thích.
- [x] Thử ID trùng, thiếu kernel, K không hợp lệ và buffer lệch căn. Không dispatch sai layout.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [Danh mục](https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/blob/ff4325b69e0ff344df70643a13da5f5eb6def0c3/src/catalog.hpp) 8 cấu hình, [test host](https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/blob/4c130509bffd46514f35d716aceb2a7eff9221cf/tests/catalog.cpp) kiểm ID trùng/thiếu/sai shape/lệch căn và [dispatch MI50](../results/p2b-profile-dispatch-mi50.jsonl) xác minh 5/5 shape qua kiểm trước launch.

## P2b-02

**Tìm cấu hình gfx906**

Phụ thuộc: P2b-01

- [x] Sinh cấu hình theo bảng autotuner trong kiến trúc. Lọc Wave64, LDS, tile, unroll, prefetch và vector load.
- [x] Chạy correctness trước timing, lưu lý do loại, giới hạn số specialization và ghi kích thước binary.
- [x] Thử tập có kernel sai nhưng nhanh, tập rỗng và kết quả hòa. Lặp lại với cùng seed và ghi độ dao động.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677` · [tools.tune 3 lượt](../results/p2b-tune-mi50.json) chạy đủ 120 cấu hình (24 × 5 shape) cùng seed 906, kiểm dot/vùng canh/khớp bit Meta trước khi xếp hạng. Lưu profile chuẩn [muse-glimmer-1.5-30b.json](https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/blob/a860bb0e667db158a101f5f669baf17df4faedef/profiles/gfx906/muse-glimmer-1.5-30b.json).

## P2b-03

**Profile và dispatch**

Phụ thuộc: P2b-02

- [x] Lưu JSON theo model, stack, flags, phiên bản kernel, layout, dtype, op và M/N/K.
- [x] Khôi phục lựa chọn khi khớp hoàn toàn. Dùng kernel chuẩn khi profile thiếu, lỗi hoặc quá cũ.
- [x] Đổi từng khóa và layout đang nạp, kiểm ID được gọi và output bằng đường chuẩn.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [tools.profile](../results/p2b-profile-dispatch-mi50.jsonl) trả 5/5 `profile_hit=true`, `fallback=false`, `meta_exact=true` (`gemv.bf16_lut.v1` cho `qkvg`/`gate_up`/`down`/`head`, `gemv.meta.v1` cho `o`). [Test profile](https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/blob/4c130509bffd46514f35d716aceb2a7eff9221cf/tests/test_profile.py) và [dispatch](https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/blob/4c130509bffd46514f35d716aceb2a7eff9221cf/tests/dispatch.cpp) kiểm đổi khóa, SHA-256 và fallback.

## P2b-04

**So layout trọng số**

Phụ thuộc: P1-07, P2b-03

- [x] So metadata tách/xen, load, thứ tự hàng và layout riêng embedding/LM head.
- [x] Đảo từng layout về nguồn QAT. Đo nạp, VRAM, đọc embedding và quét vocab, tính chi phí bản sao.
- [x] Lưu lựa chọn theo shape. Loại bản sao không có lợi ích đo được hoặc vượt ngân sách KV và scratch.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-layout](../results/p2b-layout-mi50.json) đo `202048×6656` (693.428.736 B): upload `row_interleaved` 68,09 ms (10,18 GB/s) vs `row_split_meta` 74,75 ms; tra 256 embedding khớp bit (50,43 vs 46,03 µs); quét vocab M=1 khớp bit (`row_interleaved` **1023,97 µs** nhanh hơn `row_split_meta` 1170,39 µs). Chốt giữ một bản sao `mi50-v1`, loại bỏ bản sao phụ (+21 MB / +693 MB).

## P2b-05

**Gate/up theo cặp**

Phụ thuộc: P2b-04

- [x] Tính hai hàng cùng chỉ số từ một vector A8 và thử dùng chung activation.
- [x] Đối chiếu hai nhánh riêng trước SiLU, kiểm cặp đầu/cuối và hàng không đều ở tile cuối.
- [x] Đo số lần launch, byte trung gian, latency và spill so với hai projection độc lập.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-gate-up](../results/p2b-gate-up-mi50.jsonl) khớp bit (`independent_exact=true`, 0 spill). 1 launch gộp nhanh hơn 2 launch riêng trên cả 3 nhánh: `meta` 614,62 vs 681,18 µs; `bf16_lut` 487,18 vs 511,66 µs; `grouped` 253,03 vs 308,23 µs (1,22×).

## P2b-06

**SwiGLU và A8 đầu vào down**

Phụ thuộc: P2b-05, P2a-04

- [x] Gộp SiLU × up và amax cục bộ. Gộp cực đại của toàn bộ 19968 phần tử trước khi tính sx.
- [x] Đặt cực đại ở tile cuối và thử z toàn 0. So z, scale, mã A8 và tổng nhóm với pipeline tách.
- [x] Ghi trace và đo latency gồm đồng bộ liên workgroup và ghi z trung gian.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-swiglu](../results/p2b-swiglu-mi50.jsonl) qua 406 ca (4 tổng hợp + 402 trace Meta), `split_exact=true`, `scale_changed=0`, `codes_changed=0`, `sums_changed=0`. Đường gộp nhanh hơn đường tách (~13,28–13,52 µs vs 14,88–15,20 µs, z_bytes=79.872).

## P2b-07

**Down và post-norm**

Phụ thuộc: P2b-06, P1-08

- [x] Tính down cùng tổng bình phương cục bộ, gộp toàn hàng, post-norm rồi cộng residual.
- [x] So trace từng điểm trên block 0–3, 48, 51. Kiểm epsilon và residual đúng một lần.
- [x] Đo FFN hoàn chỉnh gồm A8, byte trung gian và số launch. Giữ đường tách nếu fusion không cải thiện.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-down](../results/p2b-down-mi50.jsonl) (54 ca) và [muse-ffn](../results/p2b-ffn-mi50.jsonl) (54 ca) đều `split_exact=true`. Toàn chuỗi FFN 6 launch gộp nhanh hơn 10 launch tách trên cả 3 nhánh: `meta` 1010,2 vs 1057,7 µs; `bf16_lut` 826,4 vs 883,2 µs; `grouped` 470,9 vs 537,7 µs (1,14×; 2,15× vs Meta), intermediate 353.508 B. Chốt giữ đường fusion 6 launch.

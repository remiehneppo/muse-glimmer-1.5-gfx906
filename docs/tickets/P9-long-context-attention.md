# P9 · Attention ngữ cảnh dài fdot2 và TileQ

[Bảng tiến độ](README.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p9-attention-ngữ-cảnh-dài-v_dot2_f32_f16--tileq-tier-t1) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Đạt các mốc thông lượng và chất lượng P9-01 đến P9-04, xác nhận tác động ở cuối prompt bằng [trace 52 layer](../MI50_LAYER_TRACE.md). Ưu tiên P9-06, P9-07, P9-08 theo thứ tự này. Giữ thay đổi thứ tự FP32 dưới `--adaptive-split-k` trong lúc kiểm định.

[Bổ sung ngày 27/12 · đối chiếu llama.cpp và tối ưu lịch cố định](../results/mi50-vs-llama.md). Kết quả 8K này không thay thế mục tiêu adaptive 64K và 1M.

[Bổ sung ngày 27/12 · prefill và decode 32K–128K](../results/mi50-long-q4.md). Đo cả prompt 32K nạp đầy đủ và chi phí nối chunk ở nhiều độ sâu. Giữ nguyên các mốc nghiệm thu của P9.

[Phân tích 52 layer và bộ đếm MI50](../results/mi50-layers.md). Đo riêng prefill và decode ở 2K, 32K, 128K. Các tiêu chí nghiệm thu P9 giữ nguyên.

## P9-01

**GQA WaveHalf đa head với v_dot2_f32_f16 cho SWA**

Phụ thuộc: P4-05

- [ ] Chuyển `WaveHalf` trong `src/wave_attention.hpp` sang tích lũy `Half2` dùng `__builtin_amdgcn_fdot2` và mở `Heads = 2, 4` cho 39 lớp SWA FP16 từ `pos >= 512`.
- [x] Kiểm tra 0 spill trên `tools/check-isa.sh`, xác nhận hiện diện `v_dot2_f32_f16` trong ISA và sai số L2 tương đối `< 1e-5` trên `muse-attn`.
- [ ] Đo `rocprofv3` xác nhận thời gian 39 lớp SWA ở `8K` giảm từ `1,06 ms` xuống `<= 0,55 ms/tok`.

Bằng chứng: 27/12/2026 · [A/B, sai số và phản biện P9-01](../results/p9-01-mi50.md). Runtime adaptive dùng hai head FP32 từ 16 split. Hai biến thể `fdot2` 2 và 4 head có bù sai số nằm trong `muse-attn`. Đo SWA 8K còn 0,702 ms/token, chưa đạt 0,55 ms/token.

## P9-02

**Giải mã Q4 dùng chung LDS Half2 cho 8-16 head Global**

Phụ thuộc: P9-01

- [x] Viết kernel `gqa_tile_attention_q4<Heads=8, 16>` giải mã hợp tác tile `16` khóa `KvQ4Group` vào `8 KiB` LDS dưới dạng `Half2` và tính `Q·K` bằng `v_dot2_f32_f16` (kèm nhánh thử nghiệm lượng tử hóa `Q` sang INT8 dùng `sdot4` cho `>= 64K`).
- [ ] Cập nhật `attention_splits` trong `src/attention.hpp` và khóa `DecodeGraphKey` tương ứng với lưới GQA mới, bảo đảm `muse-kv-q4` vượt mọi ca test biên 8K/64K/1M.
- [ ] Đo tại `64K` và `1M` trên MI50 xác nhận decode `64K >= 40,5 tok/s` và `1M >= 25 tok/s`.

Bằng chứng: 27/12/2026 · [Đo kernel, A/B và phản biện P9-02](../results/p9-02-mi50.md). Đã thử cả hai biến thể LDS và INT8. Sai số vượt ngưỡng nên chưa đưa lưới này vào runtime. Adaptive Q4 giữ Wave FP32 hai head, đổi mốc 256 split sang 131.072. Khóa graph có sẵn chế độ KV và số split. 40 ca benchmark qua kiểm phép tính. Decode KV tổng hợp đạt 36,79 token/s ở 64K và 12,75 token/s gần 1M.

## P9-03

**FlashAttention-2 TileQ cho prefill ngữ cảnh dài**

Phụ thuộc: P4-05

- [x] Mở rộng `src/prefill_attention.hpp` với kernel `prefill_attention_fa2_s` opt-in dưới `--adaptive-split-k` (không chạy khi DFlash verify): `TileQ = 4` (`Block=512`, `16 waves/CU`, `62–63 VGPR`, zero spill), `TileK = 64` (`m >= 128`, `32 KiB` LDS) / `TileK = 32` (`16 <= m < 128`, `16 KiB` LDS), `WaveHalf2` K/V LDS, `v_dot2_f32_f16`, `v_exp_f32`, DPP `dpp_sum_8` (zero LDS swizzle) và fast-path không mặt nạ. (Đã thử `TileQ=8` `fa2_2h` và `fa2_4h` 16-lane nhưng chậm hơn do `109–128 VGPR` / `8 waves/CU`; bỏ `v_cvt_pkrtz` vì `rel_l2` tăng gấp >2× mà chỉ nhanh hơn `1,8–2,3%`.)
- [x] Đối chiếu `muse-attn` (`rel_l2 <= 3,15e-4`, zero spill trên 10/10 đơn vị ISA), `muse-run --verify-chunking` khớp `0,000000e+00`, `--adaptive-split-k --test-dflash` PASS (`ring_wrap_2048_exact=true`), [dist](../results/p9-06-fa2-dist-mi50.json) (`mean_kl=0,000898`, `ppl_delta_pct=-0,365%`, `top1/top5=100%` trên `192/192`), [needle 8K/32K](../results/p9-06-fa2-needle-mi50.json) (`6/6`), [needle 128K](../results/p9-06-fa2-needle-128k-mi50.json) (`1/1`).
- [x] Đo A/B prefill `8.192` token (`chunk=512`) trên MI50 đạt **`479,00 tok/s`** (`17.102,1 ms`, `1,175×` so với fixed `407,69 tok/s`, vượt mốc `>= 470 tok/s`); `32K` đạt **`413,89 tok/s`** (`79.171,1 ms`, `1,346×` so với fixed `307,41 tok/s`, tiết kiệm `27,4 s`); `128K` full prompt đạt **`278,39 tok/s`** (`470,83 s`, `1,73×` so với `161,1 tok/s` trước FA2).

Bằng chứng: 28/12/2026 · [Benchmark & rocprofv3 FA2 final](../results/p9-06-fa2-prefill-mi50.json) · [Dist](../results/p9-06-fa2-dist-mi50.json) · [Needle 8K/32K](../results/p9-06-fa2-needle-mi50.json) · [Needle 128K](../results/p9-06-fa2-needle-128k-mi50.json). Tiến trình microbench `fa2_q4_32k_m512_s16`: fixed `76,85 ms` → v1 `50,15 ms` → v2 (`t2_k16` spill `20 B`) `39,70 ms` → v3 (`t2_k16`, `v_exp_f32` + DPP, zero spill) `34,50 ms` → `t2_k32` `33,36 ms` → `t4_k32` `31,27 ms` → **`t4_k64` `30,83 ms` (`2,49×`)**; `swa_4k_m512_s1`: fixed `5,50 ms` → **`t4_k64` `2,49 ms` (`2,21×`)**. Probe 52 layer `c512_p32768`: fixed `2.011,91 ms` → v1 `1.613,47 ms` → **`1.343,09 ms` (`1,50×`)**; `c512_p131072`: fixed `4.742,09 ms` → v1 `3.401,37 ms` → **`2.417,10 ms` (`1,96×`)**. Trace `rocprofv3` `pos=32256, chunk=512`: Global ×13 **`356,34 ms`** (fixed `975,06 ms`, v1 `605,28 ms`, `VALUBusy=81,76%`, `MemUnitBusy=9,93%`, `SQ_INSTS_VALU` `3,43B → 2,07B`, `SQ_INSTS_VMEM_RD` `100,4M → 13,0M`), SWA ×39 **`95,14 ms`** (fixed `224,92 ms`, v1 `127,07 ms`, `LDSBankConflict=0,00`, `VALUBusy=63,85%`), tổng GPU **`1.357,07 ms`** (nhanh hơn `llama.cpp` `1.735,42 ms` **`1,28×`**; `gemm_prefill` ×208 nay chiếm `61,7%` = `837,16 ms`). (Bằng chứng lịch sử `TileQ=2` FP32: [p9-03-mi50.md](../results/p9-03-mi50.md).)

[Bổ sung 28/12 · một coding agent](../results/mi50-single-agent.md). FA2 Q4 mở tám cặp khóa trên tile đầy đủ. Wave Q4 hai head tách nibble bằng bốn vị trí byte. Vẫn giới hạn ở adaptive, giữ nguyên mục tiêu P9-02 và P9-06.

## P9-04

**Kiểm định sai số phân phối, recall và tốc độ 8K-1M**

Phụ thuộc: P4-05

- [x] Chạy `tools/eval_attention_quality.py --mode dist` đo KL, cosine, top-1/top-5 và PPL giữa lịch cố định và `--adaptive-split-k` trên tập holdout độc lập (`vi`, `en`, `py`) với KV thật.
- [x] Chạy `tools/eval_attention_quality.py --mode needle` kiểm tra truy hồi kim đầu/giữa/cuối tại `8K`, `32K` và `128K` trên MI50 đạt `100%` recall với Global Q4 KV thật.
- [x] Lưu báo cáo benchmark tổng hợp vào `docs/results/` và ghi rõ điều kiện khuyến nghị bật mặc định hay giữ opt-in.

Bằng chứng: 27/12/2026 · **Phán quyết: `established`**. Đã sửa phương pháp đo trong `tools/eval_attention_quality.py` (văn bản thực tokenized tại `prefix_len=4200` để kích hoạt cả `WaveHalf<2>` và `WaveQ4<2>` `splits=64`; filler tự nhiên + so khớp văn bản decode + sanity check lịch cố định; sửa lỗi lệch 1 bước tính `ref_ppl`/`cand_ppl`). [Dist](../results/p9-04-dist-mi50.json) (`192` bước, `vi`/`en`/`py`, KV thật): `mean_kl=0,000333` (ngưỡng `<= 0,05`), `ref_ppl=1,242618`, `cand_ppl=1,242617`, `ppl_delta_pct=-0,000066%` (`vi: -0,218%`, `en: +0,219%`, `py: -0,0007%`, ngưỡng `<= ±2,0%`), `top1=100%` (`192/192`), `top5=100%` (`192/192`), lệch greedy rollout đầu tiên: `vi@28`, `en@35`, `py@none`. [Needle](../results/p9-04-needle-mi50.json) (`8K/32K/128K` × `0,1/0,5/0,9`, KV Global Q4 thật): **`9/9` (`100%` recall)**, `fixed_sanity_found=true` tại `8K/0,5`; tốc độ E2E adaptive: `8K` pp `403,8–405,8` / tg `41,0–41,1`, `32K` pp `307,3–307,6` / tg `38,35–38,37`, `128K` pp `161,1–161,2` / tg `30,69–30,76 tok/s`. **Khuyến nghị**: giữ lịch cố định làm mặc định cho đối chiếu bit-exact với trace 52 layer (`ADR-0001`), và khuyến nghị bật `--adaptive-split-k` cho suy luận ngữ cảnh dài (`--serve`).

## P9-05

**Đo từng bước của 52 layer trên MI50**

Phụ thuộc: P4-05

- [x] Thu trace và bộ đếm riêng cho prefill và decode cố định ở 2K, 32K, 128K.
- [x] Đối chiếu [hai lịch fixed và adaptive trên 52 layer](../results/mi50-layers-ab.md) ở 2K, 32K, 128K và đo decode không profiler.
- [x] Lưu [CSV 3.384 dòng](../results/mi50-layers.csv) và [hướng dẫn tái lập](../MI50_LAYER_TRACE.md) kèm truy vấn theo layer.
- [x] [Đối chiếu llama.cpp ở 32K](../results/mi50-layers.md) và phân biệt prompt nạp đủ với KV trung tính.

Bằng chứng: 27/12/2026 · `c4fdc38` · [Trace 52 layer và đối chứng 32K](../results/mi50-layers.md).

## P9-06

**Giảm số lệnh Global prefill cuối prompt**

Phụ thuộc: P9-05

- [ ] Đo A/B từng biến thể tái sử dụng K/V với cùng thứ tự FP32. So valu_inst, VGPR, LDS và ms của 13 layer Global.
- [ ] So chunk 128 ở 2K, 32K và 128K. Đo TTFT toàn prompt 32K và trung bình bốn chunk 512 cuối với mốc 975,06 ms Global và 2.130,14 ms tổng GPU mỗi chunk.
- [ ] Kiểm tile lẻ, biên split, trace grouped, Wave64 và zero spill. Chỉ giữ biến thể cải thiện thời gian tổng qua các lượt xen kẽ và kiểm hồi quy ngắn.

Ghi chú (28/12/2026): Giữ mở các ô trên vì chưa sửa nhánh **lịch cố định** FP32. Nhánh opt-in `--adaptive-split-k` (`P9-03` FA2 final) đã giải quyết nút thắt thực tế tại `pos=32256, chunk=512`: Global Q4 ×13 **`975,06 → 356,34 ms`** (`2,74×`, `VALUBusy=81,76%`, `MemUnitBusy=9,93%`), SWA ×39 **`224,92 → 95,14 ms`** (`2,36×`), tổng GPU **`2.130,14 → 1.357,07 ms`** (nhanh hơn `llama.cpp` `1.735,42 ms` `1,28×`). Xem [p9-06-fa2-prefill-mi50.json](../results/p9-06-fa2-prefill-mi50.json). Dư địa tối ưu FA2 trên `gfx906` đã chạm trần VALU/LDS; nút thắt prefill mới là `gemm_prefill` (`837,16 ms`, `61,7%`).

## P9-07

**Tăng số CU xử lý SWA decode cố định**

Phụ thuộc: P9-05

- [ ] Thử tách công việc tính điểm trên nhiều block, giữ nguyên thứ tự cộng V và cây cộng FP32.
- [ ] Đo số block, LDS, VGPR, VALUBusy và tổng chi phí kể cả kernel bổ sung so với 4,75 ms cho 39 layer ở probe 32K.
- [ ] Kiểm vòng SWA, parity từng byte, ISA và tốc độ decode không profiler ở context ngắn và dài.

## P9-08

**Giảm đồng bộ trong Global decode cố định**

Phụ thuộc: P9-05

- [ ] Thử thay số hàng V mỗi tile trong ordered_attention, giữ nguyên số split và thứ tự cộng. Kiểm phần dư cuối tile.
- [ ] So thời gian attention cộng reduce, read_bytes, LDS, VGPR và VALUBusy ở 32K và 128K. Mốc kernel chính lần lượt 11,19 và 37,16 ms/token.
- [ ] Kiểm trace grouped, Wave64, zero spill và A/B khi nạp đủ 32K. Đối chiếu llama.cpp cùng độ sâu, ghi rõ KV, trọng số, số bước và cờ profiler.

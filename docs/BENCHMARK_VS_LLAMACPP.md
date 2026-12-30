# Đối chiếu hiệu năng MI-Kernel với `llama.cpp` trên MI50 (`gfx906`)

Tài liệu tổng hợp đối chiếu trực tiếp giữa **MI-Kernel** (`grouped` W4A8 + Global Q4 KV) và nhánh **`llama.cpp` tối ưu cho `gfx906`** (`mi50-gfx906`, commit `de1146226`, `-fa 1 -ctk q4_0 -ctv q4_0`) trên cùng một GPU **AMD Instinct MI50 32 GiB (60 CU, Wave64, ROCm 7.14, công suất giới hạn 178 W)**.

---

## 0. Kết quả hiện hành (Sau tối ưu P8–P20)

Dữ liệu đo trực tiếp trên cùng MI50: [mi50-vs-llama.json](results/mi50-vs-llama.json) (27/12/2026), [p12-01-gemm-prefill-mi50.json](results/p12-01-gemm-prefill-mi50.json) (28/12/2026) và [mi50-dflash-auto.md](results/mi50-dflash-auto.md) (30/12/2026).

| Phép đo | `llama.cpp` (`Q4_0`) | MI-Kernel (Fixed FP32) | MI-Kernel (`--adaptive-split-k`, target thuần) | So với `llama.cpp` |
|---|---:|---:|---:|---:|
| **Prefill `pp128`** | `330,60 tok/s` | `482,64 tok/s` | **`485,25 tok/s`** | **+46,78%** (`1,47×`) |
| **Prefill `pp512`** | `378,46 tok/s` | `531,04 tok/s` | `529,12` → **`597,12 tok/s`** *(sau P12)* | **+39,8% → +57,8%** |
| **Prefill `pp8192`** | `350,49 tok/s` | `406,45 tok/s` | `405,26` → **`519,81 tok/s`** *(sau P12)* | **+15,6% → +48,3%** |
| **Prefill 32K (`pos=32256, chunk=512`)** | `1.735,42 ms` | — | **`1.270,66 ms`** *(sau P12)* | **nhanh hơn 1,366×** |
| **Decode `tg128` (`d = 0`)** | `34,07 tok/s` | `44,06 tok/s` | **`44,10 tok/s`** | **+29,43%** (`1,29×`) |
| **Decode `tg128` (`d = 8192`)** | `31,67 tok/s` | `32,45 tok/s` | **`41,34 tok/s`** | **+30,55%** (`1,31×`) |
| **Decode + DFlash-2 (tùy chọn)** | *N/A* | — | `95–159 tok/s` *(greedy)* · `48,4 tok/s` *(256K Prob4 + LoRA)* | **~2,0–3,9×** *(theo tải)* |

> **Lưu ý phương pháp:** `llama.cpp` chạy GGUF tổng hợp `Q4_0` (nhóm 32) + KV `q4_0`, còn MI-Kernel chạy trọng số Meta QAT `fractional_q4` thật (nhóm 256) + SWA FP16 + Global Q4. Đây là đối chiếu tốc độ hệ thống thực tế trên cùng kiến trúc 52 lớp, không phải phép so chất lượng đầu ra giữa hai bộ lượng tử.

---

## 1. Lịch sử đối chiếu ban đầu (26/12/2026) & Hành trình xử lý điểm nghẽn

Các bảng bên dưới là mốc baseline ngày **26/12/2026** (commit `63ca5e8`, trước các đợt tối ưu P8–P12), được giữ lại để minh chứng lý do cho từng quyết định thiết kế attention Wave64, FA2 prefill và GEMM XOR-swizzle:

- **Thiết bị**: `AMD Radeon Graphics` (Instinct MI50 32 GiB HBM2, 60 CU, `gfx906:sramecc+:xnack-`, ROCm 7.14).
- **`llama.cpp`**: binary `llama-bench` biên dịch từ nhánh `mi50-gfx906` tại commit `de1146226` (build `12915`, có `gcn_mmv`, `MMVQ 4-row GCN`, Flash-Decoding `fattn-gcn-dec.cu` và HIP Graphs).
  - Chạy với `-lm none -ngl 99 -fa 1` (tránh `mmap` gây tràn swap trên máy 15 GiB RAM).
  - Vì `convert_hf_to_gguf.py` chưa đọc trực tiếp `fractional_q4` nhóm 256 của Meta, phép đo dùng file GGUF tổng hợp `Q4_0` khớp 100% kiến trúc `muse-glimmer` (`52` lớp, `27,85B` tham số, `14,60 GiB` / `15.673.149.440 B`, SWA 2048 theo tỷ lệ `3:1`, `qk_norm`, `attn_gate`, `softcap=20`). Với mô hình dense, kết quả phản ánh đúng tốc độ thực thi và dung lượng VRAM, không dùng đánh giá chất lượng văn bản.
  - Dữ liệu đo gốc lưu tại [llamacpp-q4_0-mi50.json](results/llamacpp-q4_0-mi50.json) (trạng thái tạm dừng trước khi hoàn tất mốc `d=131072`).
- **MI-Kernel (`grouped` W4A8)**: dùng `build-native-hip/muse-run` trên `.local/glimmer-target.mi50` (`14,36 GB` Meta QAT `fractional_q4` gốc, commit `63ca5e8`). Số liệu đối chiếu lấy từ các báo cáo đã kiểm chứng trên cùng MI50:
  - Ngắn hạn (`d=0`): [p3c-prefill-check-mi50.jsonl](results/p3c-prefill-check-mi50.jsonl), [p3c-hip-graph-mi50.json](results/p3c-hip-graph-mi50.json), [p3c-decode-profile-mi50.jsonl](results/p3c-decode-profile-mi50.jsonl), [p4-prefix-graph-q4-mi50.jsonl](results/p4-prefix-graph-q4-mi50.jsonl).
  - Ngữ cảnh dài & VRAM: [p4-context-matrix-mi50.jsonl](results/p4-context-matrix-mi50.jsonl), [p4-recall-8k-mi50.jsonl](results/p4-recall-8k-mi50.jsonl), [p4-vram-matrix-mi50.jsonl](results/p4-vram-matrix-mi50.jsonl), [p4-kv-q4-bench-mi50.jsonl](results/p4-kv-q4-bench-mi50.jsonl).
  - Speculative DFlash-2: [p5-dflash-bench-mi50.json](results/p5-dflash-bench-mi50.json).

---

## 2. Kết quả đối chiếu

### 2.1. Ngắn hạn (`d = 0`)

| Tác vụ | `llama.cpp` `Q4_0` (KV `q4_0`) | `llama.cpp` `Q4_0` (KV `f16`) | MI-Kernel `grouped` (Meta W4A8) | Nhận xét |
|---|---:|---:|---:|---|
| **Decode `tg128` (`d=0`)** | **34,38 tok/s** | **35,11 tok/s** | **29,01–29,88 tok/s** (`q4` graph ON: `29,01`; `fp16` graph ON: `29,33`; profile graph OFF: `29,88`) | `llama.cpp` nhanh hơn **~15–20%** (`1,16–1,20×`) |
| **Prefill `pp128`** | 330,63 tok/s | 330,11 tok/s | **380,91 tok/s** (`chunk=128`) | **MI-Kernel nhanh hơn +15,2%** (`1,15×`) |
| **Prefill `pp256`** | 357,74 tok/s | 356,90 tok/s | **367,26 tok/s** (`chunk=128`) | **MI-Kernel nhanh hơn +2,7%** |
| **Prefill `pp512`** | **376,91 tok/s** | **376,12 tok/s** | *Chưa đo `pp512` riêng* (tại `4.463` tok `chunk=64`: `188,7–191,6 tok/s`) | MI-Kernel giảm mạnh khi prefill chuỗi dài |

### 2.2. Suy giảm theo ngữ cảnh dài (Long-context Decode, KV 4-bit vs FP16)

| Độ sâu ngữ cảnh (`d` / `pos`) | `llama.cpp` `Q4_0` + KV `q4_0` | MI-Kernel `grouped` + KV `q4` | MI-Kernel `grouped` + KV `fp16` | Tỷ lệ (`llama.cpp` / MI-Kernel) |
|---:|---:|---:|---:|---|
| **`d = 0`** | **33,38 tok/s** (`r=2`) | 29,01 tok/s | 29,33 tok/s | **1,15×** |
| **`d = 4.096`** (`pos = 4.463`) | **32,06 tok/s** | 10,55–10,56 tok/s | 10,69–10,72 tok/s | **~3,0×** |
| **`d = 8.192`** (`pos = 8.100`) | **31,53 tok/s** | 8,98 tok/s (`chunk=64`) | 10,21 tok/s (`chunk=64`) | **3,1–3,5×** |
| **`d = 32.768`** | **28,90 tok/s** | *Chưa đo* | *Chưa đo* | — |
| **`d = 65.536`** | **26,07 tok/s** | *Chưa đo* | *Chưa đo* | — |
| **`d = 131.072`** (`pos = 131.000`) | *Tạm dừng trước khi xong* | 7,54 tok/s (`chunk=64`) | 7,40 tok/s (`chunk=64`) | — |

### 2.3. Bộ nhớ VRAM và DFlash-2

- **VRAM**:
  - `llama.cpp` `Q4_0` + KV `q4_0`: `ROCm0 model = 14.225,7 MiB` (+ `721,4 MiB` `token_embd` trên `ROCm_Host`), KV `q4_0` tại `8K` = `57,6 MiB` (`30,17 + 27,44`), tại `128K` = `496,4 MiB` (`468,92 + 27,44`), compute buffer `457–577 MiB`.
  - MI-Kernel `grouped` + KV `q4`: toàn bộ trọng số trên GPU (`13.699 MiB`), tổng VRAM tại `8K` = `14.127 MiB`, tại `128K` = `14.636 MiB`, và hỗ trợ tới **1M token (`18.654 MiB` thực đo)** trên MI50 32 GiB.
- **DFlash-2 tùy chọn (`--assistant`)**: khi sinh mã Python, MI-Kernel + DFlash-2 đạt **`56,53 tok/s`** (`block=16`) và **`54,31 tok/s`** (`block=8`), vượt tốc độ decode đơn lẻ của `llama.cpp` (`34,38–35,11 tok/s`); tiếng Anh đạt `27,98 tok/s` (`block=8`), tiếng Việt đạt `19,93 tok/s`.

---

## 3. Phân tích điểm nghẽn và hướng nghiên cứu tối ưu MI-Kernel

### Ưu tiên 1 · Attention ở ngữ cảnh trung bình/dài (lệch `3,0–3,5×` từ `4K` trở lên)

Đây là nguyên nhân chính khiến tốc độ MI-Kernel rơi từ `29+ tok/s` (`d=0`) xuống `10,55 tok/s` (`pos=4.463`) và `8,98 tok/s` (`pos=8.100`), trong khi `llama.cpp` vẫn giữ `31,53 tok/s` ở `8K` và `26,07 tok/s` ở `64K`:

1. **Thiếu độ song song CU (`occupancy`) ở cả SWA lẫn Global Attention**:
   - Trong [src/attention.hpp](../src/attention.hpp), `segment_size = 2048` (`decode_splits(pos) = pos / 2048 + 1`).
   - Với Global Attention (`kGlobalQ4HeadsPerBlock = 8`), lưới launch là `dim3(32 / 8, 1, splits) = (4, 1, splits)`. Tại `pos = 4096..8191`, chỉ có **12–16 workgroup** chạy trên **60 CU** của MI50 (lãng phí ~75% CU!).
   - Với 39 lớp SWA (`splits = 1`, `kHeadsPerBlock = 4`), khi cửa sổ 2048 đầy (từ `pos >= 2048`), mỗi lớp chỉ launch **8 workgroup** (`32 / 4`) để quét toàn bộ 2048 slot FP16 trên 60 CU! Điều này giải thích tại sao ở `pos = 4.463`, thời gian không chỉ tăng từ 13 lớp global mà còn từ **39 lớp SWA** khi chuyển từ đọc vài token sang đầy 2048 token.
   - Bảng đo độc lập [p4-kv-q4-bench-mi50.jsonl](results/p4-kv-q4-bench-mi50.jsonl) cũng xác nhận `attention_global_q4<8>` tại `8K` chỉ đạt **`3,62 GB/s`** (`1,45 ms`/lớp × 13 ≈ `18,8 ms`) và tại `64K` đạt `13,73 GB/s` (`3,06 ms`/lớp × 13 ≈ `39,7 ms`).
2. **Hướng nghiên cứu đề xuất**:
   - Giảm `segment_size` cho Global (hoặc chọn `splits` động theo `pos` để tổng số workgroup `>= 60` ngay từ `2K–8K`, ví dụ `segment_size = 256` hoặc `512`, kết hợp `HeadsPerBlock = 2` hoặc `4` khi `pos` nhỏ).
   - Bật **split-K cho SWA-2048** khi chiều dài cửa sổ hiệu dụng `>= 512..2048` (39 lớp × 8 block = quá ít workgroup trên 60 CU).
   - Đối chiếu cách `llama.cpp` triển khai Flash-Decoding `gfx906` trong `fattn-gcn-dec.cu` và `fattn-vec.cuh` (đặc biệt cách chia tile KV, vector load `uint4` và tối ưu occupancy 128 VGPR / 2 wave per SIMD).

### Ưu tiên 2 · Decode ngắn hạn (`~15–20%` chậm hơn: `29,0–29,9` vs `34,4–35,1 tok/s`)

Theo [p3c-decode-profile-mi50.jsonl](results/p3c-decode-profile-mi50.jsonl) (`projected_52_op_ms = 30,72 ms`, tổng step `33,47–34,28 ms`):

1. **Kernel norm/residual 1 workgroup (`4,26 ms/tok`)**: `post_attn_us = 40,45 µs` và `post_ffn_us = 41,38–41,89 µs` do `batched_post_norm_res_pre_norm_a8` chạy `dim3(1), dim3(256)` — chỉ dùng **1 CU trên 60 CU** để đọc/ghi `6656` phần tử × 2 × 52 lần (`~4,26 ms/tok`). Tương tự `in_norm` và `final_norm` nếu chỉ dùng 1 block.
2. **Tách `swiglu` + `a8` + `down` (`~1,38 ms/tok` phụ trội)**: `swiglu_us = 11,46 µs` + `a8_us = 15,07 µs` × 52 ≈ `1,38 ms/tok`. Ngoài ra GEMV `gate_up` (`215 µs`) + `down` (`119 µs`) tốn thêm băng thông đọc metadata `fractional_q4` (scale + offset FP16 nhóm 256) và ghi trung gian.
3. **Host/Graph overhead**: khi bật HIP Graph trên 1 step trong `profile_decode`, `gpu_mean_ms` là `34,28 ms` (so với `30,64 ms` tổng từng op đơn lẻ) — vẫn còn ~`2,8–3,6 ms/tok` khoảng trống/launch overhead trên 577 kernel.
4. **Hướng nghiên cứu đề xuất**:
   - Thử giảm `post_norm` / `a8` bằng cách tăng số workgroup hoặc gộp phần norm đầu/cuối với kernel liền kề (ví dụ gộp RMSNorm + A8 vào cuối `o_proj` / `down_proj` hoặc giảm barrier/LDS, hoặc chạy 2–4 wave hợp tác nếu có thể giữ bit-exact).
   - Thử gộp `qkv_norm_rope_kv_write` / `swiglu_a8` để giảm số kernel launch trên mỗi lớp (đang là `~11` launch/lớp).

### Ưu tiên 3 · Prefill chuỗi dài (`380,9` tại `M=128` -> `188,7–191,6 tok/s` tại `4.463` token)

- Tại `M=128`, `Prefill64x64` (`v_dot4_i32_i8`) thắng `llama.cpp` (`380,9` vs `330,6 tok/s`).
- Tuy nhiên khi prefill `4.463` token ở `chunk=64` ([p4-recall-8k-mi50.jsonl](results/p4-recall-8k-mi50.jsonl)), tốc độ giảm xuống `188,7–191,6 tok/s`, trong khi `llama.cpp` prefill `512` đạt `376,9 tok/s` và prefill `65.536` token chỉ mất ~3 phút (`~360+ tok/s`). Cần đo riêng `muse-run` với `--chunk 128` / `--chunk 256` và profile xem phần chậm nằm ở GEMM `chunk=64` hay ở kernel attention prefill (`attention_fp16` / `attention_global_q4` chạy theo từng token `tok = blockIdx.y`).

---

## 4. Các bài đo còn mở và lệnh tái lập

Hai file GGUF tổng hợp tạm (~29,5 GiB) hiện giữ tại `/mnt/skhynix/AI/.tmp-glimmer-bench/` (được tạo bởi script ngoài repo) nếu cần đo tiếp các điểm còn thiếu:

1. **`llama.cpp` chưa đo**:
   - `Q4_0` mốc `d=131072`, `Q4_0` long-context với KV `f16`, và đối chứng `GGML_CUDA_GCN_MMV=0`.
   - Toàn bộ `Q4_K_M` (`muse-glimmer-30b-q4_k_m.gguf`, `14,92 GiB`).
2. **MI-Kernel chưa đo chuẩn hoá cùng cấu hình**:
   - `muse-run --probe-pos` tại `0, 4096, 8192, 32768, 65536` với `--chunk 128` (cùng `chunk` với cấu hình prefill nhanh nhất) để tách ảnh hưởng của `chunk=64` vs `chunk=128`.
   - `muse-run --bench` với `pp512` (`--chunk 128` và `--chunk 256`).

Lệnh tái lập nhanh các điểm ngắn hạn còn thiếu (tốn ~2–3 phút trên MI50):

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
LB=/home/tieubaoca/AI/llama.cpp/build-rocm-7.14-gfx906/bin/llama-bench

# 1. Đối chứng stock-like (tắt gcn_mmv) trên Q4_0
GGML_CUDA_GCN_MMV=0 $LB -m /mnt/skhynix/AI/.tmp-glimmer-bench/muse-glimmer-30b-q4_0.gguf \
  -lm none -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 128,512 -n 128 -r 3 -o json

# 2. Q4_K_M ngắn hạn (MMVQ 4-row GCN)
$LB -m /mnt/skhynix/AI/.tmp-glimmer-bench/muse-glimmer-30b-q4_k_m.gguf \
  -lm none -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 128,256,512 -n 128 -r 3 -o json
~~~

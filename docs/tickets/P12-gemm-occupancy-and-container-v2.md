# P12 · Occupancy GEMM và container v2

[Bảng tiến độ](README.md) · [ADR-0003](../adr/ADR-0003-prerepacked-container-v2.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p12-gemm--64-vgpr-16-wavecu--container-mi50-v2-tier-t3t2-adr-0003)

**Điều kiện kết thúc** — Đưa GEMM prefill qua vách đá 64 VGPR đạt 16 wave/CU (0 spill), phát hành định dạng `.mi50` v2 pre-repacked tương thích lùi v1 và tăng tốc nạp từ NVMe xuống <= 5,2 s.

## P12-01

**Autotune tile GEMM prefill dưới ngưỡng 64 VGPR đạt 16 wave/CU**

Phụ thuộc: P2c-05

- [x] Đánh giá `64x32_2x2` (`512` thread, lưu ý doc cũ ghi nhầm `256`: bác bỏ do chỉ đạt `16,8 TOPS`, chậm ~2×), nhánh `64x64_4x4 <= 64 VGPR` (`p0_u1cg_p1_lb4`, `62 VGPR`, `16 wave/CU`, 0 spill nhưng chậm hơn `4,8–7,4%` do giảm xen kẽ `cg`) và triển khai nhánh thắng `lt4_a0w1_pv` (`64x64_4x4`, `16 KiB` LDS XOR-swizzle `r = row ^ (c << 3)`, `ds_write2st64_b32`, `uint2` W4, hoisted ptrs, split `load_a`/`load_w`, `uint4` `Params`) vào `src/gemm.hpp`.
- [x] Chạy `tools/check-isa.sh` xác nhận 10/10 đơn vị Wave64 và `private_segment_fixed_size == 0` (`gemm_prefill<64,64,4,4,128,true,true,true>`: `84 VGPR`, `16384 B` LDS, 12 wave/CU, 0 spill); `muse-gemm --check-interleaved` khớp từng bit (`interleaved_exact: true`).
- [x] Đo A/B xen kẽ `tools/bench_prefill_ab.py` (`512/256/128/513`, 12 lượt, `tokens_equal=true`), `rocprofv3` PMC và full `8K`/`32K` kèm `tools/mi50_telemetry.py` (`power_mean=169,39 W`, `SCLK p50=1427 MHz`, `ecc_ok=true`).

Bằng chứng: 28/12/2026 · [p12-01-gemm-prefill-mi50.json](../results/p12-01-gemm-prefill-mi50.json). Trung thực về thiết kế: **`64x32_2x2` (`16,8 TOPS`) bị bác bỏ** và **`<= 64 VGPR` / `16 wave/CU` (`62 VGPR`, `841,15 ms`) chậm hơn `84 VGPR` / `12 wave/CU` (`802,25 ms`)**. Kernel thắng `lt4_a0w1_pv` triệt sạch `LDSBankConflict` (`8,18/7,46/7,70 → 0,00`), tăng tỷ lệ `v_dot4` (`49,1% → 65,4%` ISA), giảm `29,3%` VALU ngoài `dot4` trên `gate_up` (`625,76M → 598,18M`) và đẩy `VALUBusy` từ `77,31% → 85,63%` (`MemUnitBusy: 18,65% → 27,07%`). Kết quả A/B xen kẽ so với `d9d85f7`: **`512`: `539,64 → 597,12 tok/s` (`+10,65%`)**, **`256`: `526,55 → 584,84` (`+11,07%`)**, **`128`: `482,94 → 541,80` (`+12,19%`)**, **`513`: `524,54 → 578,89` (`+10,36%`)**. Probe: `c512_p2048` `1.008,14 → 920,80 ms`, `c512_p32768` `1.343,09 → 1.255,74 ms`, `c512_p131072` `2.417,10 → 2.329,90 ms` (`2,035×` vs fixed). Full prefill `--adaptive-split-k`: **`8K` = `519,81 tok/s` (`15.759,7 ms`, `+8,52%` vs FA2)**, **`32K` = `446,71 tok/s` (`73.353,8 ms`, `+7,93%` vs FA2, `1,453×` vs fixed)**. Trace `rocprofv3` `pos=32256, chunk=512`: `gemm_prefill` ×208 **`837,16 → 753,93 ms` (`-9,94%`)**, tổng GPU **`1.357,07 → 1.270,66 ms`** (**`1,366×` nhanh hơn `llama.cpp` `1.735,42 ms`**). Gate: `16/16` ctest, `124` unittest (5 skip), `gpu-smoke`, `verify_gpu_trace` (`last_top1=[51986,51986]`), `--verify-chunking` (`0,000000e+00`), `--adaptive-split-k --test-dflash` PASS (`ring_wrap_2048_exact=true`).

## P12-02

**Chốt ADR-0003 và bộ đọc container .mi50 tương thích v1/v2**

Phụ thuộc: P1-07

- [ ] Hoàn thiện đặc tả header/cờ layout trong `docs/adr/ADR-0003-prerepacked-container-v2.md` dựa trên số đo `bench_load.py --breakdown` (xác nhận chi phí repack vs SHA-256/`open`/`read`) và chuyển trạng thái sang `Đã chấp nhận`.
- [ ] Mở rộng `src/container.hpp` nhận diện cả `.mi50` v1 (row-major) lẫn `.mi50` v2 (pre-repacked `weight_group<128>`, gồm `lm_head` đệm `202.112` hàng và assistant W4).
- [ ] Bổ sung test trong `tests/container.cpp` kiểm tra đọc đúng v1, đọc đúng v2, từ chối sai cờ/revision/checksum và giữ tương thích v1.

## P12-03

**Công cụ đóng gói, kiểm đảo bit .mi50 v2 và bỏ repack khởi động**

Phụ thuộc: P12-02, P10-02

- [ ] Thêm tùy chọn `--format v2` vào `tools/convert.py` và `tools/convert_assistant.py` để ghi sẵn layout `weight_group<128>` (bao gồm `lm_head` 202.112 hàng và `qkv` gộp của assistant).
- [ ] Nâng cấp `tools/audit_artifact.py` đảo ngược hoán vị từ v2 về row-major gốc và đối chiếu từng byte + SHA-256 với Safetensors nguồn Meta.
- [ ] Cập nhật `MuseEngine` và `DFlashDrafter` bỏ qua bước `repack_projection` khi mở file v2, xác nhận `tools/verify_gpu_trace.py` khớp 100% giữa v1 và v2.

## P12-04

**Nạp trọng số pread đa luồng, SHA-256 song song và Direct I/O trên v1/v2**

Phụ thuộc: P1-07

- [x] Thay vòng lặp `std::ifstream` theo từng tensor trong `src/weight_upload.hpp` bằng 1 file descriptor POSIX dùng chung, 4 luồng `pread()` đọc song song vào 4 vùng `hipHostMalloc` `32 MiB` và song song hóa SHA-256 (kiểm chứng trên `v1` trước).
- [x] Bổ sung tùy chọn `--direct-io` (`O_DIRECT` đọc căn block `4096 B` cho mọi tensor kể cả kích thước không chia hết `4096` để tránh `EINVAL`) nhằm giảm trôi `SessionCache` khỏi RAM hệ thống.
- [x] Đo lại qua `tools/bench_load.py --cold --breakdown` trên NVMe và đối chiếu trần đọc vật lý `dd iflag=direct` (mục tiêu cũ `<= 5,2 s` cold / `<= 1,5 s` warm vượt trần phần cứng `/mnt/skhynix` `1,80 GB/s` và PCIe Gen3 `12,4 GB/s`).

Bằng chứng: 27/12/2026 · Triển khai `ScopedFd` + `pread` song song (`4` luồng không SHA, `8` luồng khi `--verify-sha`, LPT khi hash) + OpenSSL `EVP_sha256()` (`libcrypto.so.3`) + `--direct-io` căn offset/len `4096 B`. Kết quả MI50 ([p12-04-load-mi50.json](../results/p12-04-load-mi50.json), không `EINVAL`, GPU readback đạt mọi chế độ): `warm_sha` **`84,96 -> 6,76 s` (12,6×)** với `sha256_ms: 81,67 -> 5,24 s` (`2,74 GB/s`, **15,6×**); `warm_no_sha` **`3,64 -> 2,72 s`** (`open_ms: 6,64 -> 0,02 ms`, `read_ms: 2,70 -> 1,25 s` @ `11,52 GB/s`, `repack_ms=82,26 ms`); `cold_buffered=10,76 s` (`1,50 GB/s`); `cold_direct_io=9,93 s` (`read_ms=8,69 s` @ **`1,65 GB/s`** = 92% trần vật lý). Kiểm chứng `dd if=.local/glimmer-target.mi50 of=/dev/null bs=32M count=64 iflag=direct` đo trần đọc NVMe `/mnt/skhynix` là **`1,80 GB/s`** (sàn đọc `14,36 GB` ≈ `7,98 s` + init/repack ≈ `8,8 s`), còn sàn warm PCIe Gen3 H2D (`12,4 GB/s`) + HIP init (`~0,76 s`) ≈ `2,0 s`. Giữ `ADR-0003` v2 ở trạng thái `Đề xuất` (chỉ còn `82 ms` repack).

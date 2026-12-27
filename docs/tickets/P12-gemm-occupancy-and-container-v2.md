# P12 · Occupancy GEMM và container v2

[Bảng tiến độ](README.md) · [ADR-0003](../adr/ADR-0003-prerepacked-container-v2.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p12-gemm--64-vgpr-16-wavecu--container-mi50-v2-tier-t3t2-adr-0003)

**Điều kiện kết thúc** — Đưa GEMM prefill qua vách đá 64 VGPR đạt 16 wave/CU (0 spill), phát hành định dạng `.mi50` v2 pre-repacked tương thích lùi v1 và tăng tốc nạp từ NVMe xuống <= 5,2 s.

## P12-01

**Autotune tile GEMM prefill dưới ngưỡng 64 VGPR đạt 16 wave/CU**

Phụ thuộc: P2c-05

- [ ] Bổ sung biến thể `gemm_prefill<64, 32, 2, 2>` (`BlockThreads = 256`, `12 KiB` LDS) và cấu hình đơn đệm `8 KiB` vào `src/gemm.hpp` và `tools/tune_prefill.py`.
- [ ] Chạy `tools/check-isa.sh` xác nhận kernel mới dùng `<= 64 VGPR`, `private_segment_fixed_size == 0` (0 spill) và `muse-gemm --check-interleaved` khớp từng bit.
- [ ] Đo A/B prefill `M=128, 256, 512` trên MI50 bằng `tools/bench_prefill_ab.py` kèm `tools/mi50_telemetry.py` (`SCLK`/Power dưới trần `178 W`) và cập nhật bảng chọn trong `src/dispatch_gemm.hpp` nếu thắng rõ rệt.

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

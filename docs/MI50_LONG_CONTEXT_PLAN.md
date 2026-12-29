# Kế hoạch tối ưu ngữ cảnh dài trên MI50 (P15)

T1–T2 · 28/12/2026 · Nền `91d1b8d`, gfx906, grouped W4A8, Global Q4, `--adaptive-split-k`, chunk 512. Số đo và trạng thái từng hạng mục nằm ở [results/mi50-p15.md](results/mi50-p15.md). Giữ nguyên [ADR-0001](adr/ADR-0001-grouped-only-architecture.md): không đổi mã QAT, mặc định lịch cố định vẫn khớp từng bit với trace CPU, mọi thay đổi số học nằm sau `--adaptive-split-k`.

## Chẩn đoán

Trace `rocprofv3` ngày 28/12/2026, một chunk 512 tại vị trí 128K và 32K:

| Chunk 512 (ms) | 32K | 128K |
|---|---:|---:|
| GEMM bốn phép chiếu | 741 | 746 |
| SWA FA2 (39 layer) | 97 | 98 |
| Global FA2 (13 layer) | 349 | 1.382 |
| Khác | ~45 | ~48 |

- Prompt 128K gồm 256 chunk và chi phí Global tăng tuyến tính, nên cộng dồn Global chiếm khoảng 44% và phần không phụ thuộc ngữ cảnh (GEMM, SWA, khác) khoảng 56%. Ở 32K tỷ lệ là khoảng 17% và 83%. Đây là mô hình cộng dồn, lệch 8–17% so với số đo nạp đủ prompt.
- Decode 128K là 30,96 ms/token: GEMV trọng số cố định khoảng 19,7 ms (92% băng thông HBM2), Global attention 13 × 551 µs. Sàn bộ nhớ của Global là 54 µs/layer, nên kernel bị giới hạn tính toán chứ không phải băng thông.
- Kernel `prefill_attention_fa2_s` (Global, 128K): 33 lệnh VALU mỗi key, trong đó chỉ 16 là `v_dot2`. `SQ_INSTS_VALU` 8,14e9 mỗi lần chạy tương ứng 80 ms ở thông lượng phát lệnh, so với 106 ms đo được (VALUBusy 83%). Ablation: QK −25%, tải và giải mã tile Q4 −14%, PV −13%, exp −3,5%, DPP −1,4%.
- SCLK p50 1.711 MHz và công suất 176 W ở pha attention 128K. Dư địa xung nhịp ở pha này tối đa khoảng 5%.
- Verify M=16 ở 128K: `wave_attention_verify` 9,03 ms/layer, FA2 3,96–4,15 ms/layer (microbenchmark `muse-attn --bench-verify`).

## Hạng mục

| Mã | Nội dung | Tier | Cổng |
|---|---|---|---|
| P15-00 | Đo bổ sung: nạp đủ prompt, xung nhịp theo pha, bộ đếm LDS | T1 | Báo cáo |
| P15-01 | Lịch segment cố định bất biến theo batch cho Global Q4 decode và verify | T2 | `muse-attn --check-invariant` bit-exact, `--test-dflash`, KL/PPL/needle |
| P15-02 | Kernel decode Global chuyên dụng, tối ưu TileK và pipeline | T1 | Cùng cổng chất lượng |
| P15-03 | FA2 prefill: giảm lệnh phụ, pipeline tile, QK bằng `sdot4` | T1 | `muse-attn`, KL/PPL/needle |
| P15-04 | GEMM prefill: tile mới và đo xung nhịp theo pha | T1 | `muse-gemm`, A/B ABBA |
| P15-05 | Kernel nhỏ ở decode (norm một CU, SwiGLU) | T1 | Trace parity lịch cố định |
| P15-06 | Sparse attention Global (opt-in, xấp xỉ) | T2/T3 | Chưa bắt đầu, cần needle nhiều độ dài |

## Trạng thái (28/12/2026)

Số đo và lệnh tái lập nằm ở [results/mi50-p15.md](results/mi50-p15.md).

| Mã | Trạng thái | Kết luận |
|---|---|---|
| P15-00 | Xong | Chẩn đoán ở trên, thêm `tools/bench_longctx.py` và `tools/bench_probe_ab.py` |
| P15-01 | Xong, mặc định tắt (`--adaptive-split-k`) | Greedy speculative khớp target ở 128K và 256K, verify dùng được FA2 |
| P15-02 | Xong một phần | `PairUnroll=8` cho decode, khớp từng bit. Decode +0,13% (16K, chưa kết luận) đến +1,5% (256K), 10 cặp ABBA, xem kết quả. Prefetch thanh ghi thua |
| P15-03 | Đã đo, `--qk-int8` đã cài, không nhận | Prefill 128K +3,2%, KL 0,012 và top-1 98,4% trên văn bản thật (opt-in). Prefetch thanh ghi chậm 18–20%, `TileQ=8` không nhanh hơn |
| P15-04 | Đã đo, không đổi | Kernel 64x64 XOR-swizzle đã đạt 21–24 TOPS. Tile 64x128 không hợp layout interleave 64 hàng |
| P15-05 | Đã đo, không đổi | Hai kernel norm 11 µs mỗi cái chiếm khoảng 3% decode, trần lợi ích khoảng 1,6% |
| P15-06 | Đã cài, opt-in thử nghiệm (`--sparse-prefill K`) | Prefill 128K +64% (K=96) đến +70% (K=48), nhưng KL 0,026 và 0,042 trên văn bản thật, K=16 bị bác bỏ (KL 0,096). Bản đầu rò thông tin từ hàng sau (test nhân quả 256/256 hàng đổi), đã sửa thành chọn theo nhóm hàng. K=96 chưa chạy needle và chưa được xác nhận chất lượng. Chưa khuyến nghị bật |

### P15-01 · Lịch segment cố định

Lịch proportional `key_span` làm biên segment và căn cặp key phụ thuộc vị trí hàng trong block, nên hàng nằm ở TileQ khác nhau cho kết quả lệch khoảng 1e-5. Lịch mới (chỉ Global Q4, từ vị trí 16.384): segment chứa `2^k` key sao cho có 128–256 segment hoạt động, grid cố định 256 trong một octave, mỗi hàng che phần đuôi của riêng mình. Khi đó M=1 (TileQ=1) và M=16 (TileQ=4) cho partial giống từng bit. `AttentionSplits::global_seg` đổi ở biên octave nên khóa HIP Graph và vòng chia khối verify tự tách.

### P15-06 · Sparse attention

Chọn top-k khối key theo tóm tắt min/max của K cho layer Global. Chỉ mở nếu P15-01..05 chưa đủ. Ước lượng prefill 128K khoảng 1,2–1,3× và decode 1M khoảng 2×. Rủi ro chất lượng cao, cần needle 8K–256K và KL trước khi bật.

## Cổng nghiệm thu

- Mặc định lịch cố định: `tools/verify_gpu_trace.py` khớp CPU không đổi.
- Mọi thay đổi số học: `--adaptive-split-k`, `eval_attention_quality.py` (KL, PPL, top-1, needle).
- Kernel mới: `./tools/check-isa.sh` (Wave64, không spill) và kiểm VGPR cliff.
- Greedy speculative khớp target từng token (`--test-dflash`, `tools.verify_p14`).
- Số đo dưới 1% cần ít nhất 10 cặp ABBA. Benchmark nạp đủ prompt dùng `tools/bench_longctx.py`.

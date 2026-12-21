# Checklist nghiệm thu

Gắn log đúng cấp kiểm tra. Đối chứng ngoài không phải điều kiện phát hành.

## Khảo sát trước triển khai

- [x] [ROCm 7.14.0-3](ROCM_MI50.md) · Khớp SHA sáu gói AMD. Cross-compile và link HIP, ELF gfx906 Wave64 có dot4 và dot2. Còn thiếu launch và kiểm kết quả trên MI50.
- [x] [Đầu vào](RESEARCH.md) · Header khớp 731 tensor, template trùng, render offline ba mẫu và ghi hash ID. Còn thiếu hash toàn GGUF và chuẩn CPU forward.
- [x] [Mẫu CPU](RESEARCH.md) · Hai ma trận K/V block 0, tám ID. Kiểm giải mã, dot INT32 và hiệu chỉnh min. Chưa nghiệm thu W4A8 toàn model.
- [x] [Layout FFN](RESEARCH.md#layout-ffn) · Mẫu tổng hợp trên CPU, khôi phục 144 B từ 148 B và khớp 53.248 dot nhóm 32. Trên bốn hàng FFN thật, 1.664 nhóm với mã activation tổng hợp khớp cả hiệu chỉnh min ở FP64. Chưa nghiệm thu T08 trên GPU.

<a id="offline"></a>

## Bản thử nghiệm ngoại tuyến · 21/12/2026 · b057362

[Quy trình build và test](BUILD.md). Các kết quả dưới đây chỉ áp dụng cho môi trường host, không thay trạng thái nghiệm thu phần cứng.

| Mức | Kết quả | Giới hạn |
|---|---|---|
| C++ và chỉ mục | GCC 13.3, CMake 3.28.3. CTest qua 3/3 ở Release và ASan/UBSan, 4/4 ở build HIP. CTest kiểm bảng 731 tensor, offset 64 bit, shape, thiếu/thừa, file cắt ngắn, magic, header sai, ring và điều kiện sinh greedy. Bản HIP thêm kiểm đầu vào CLI. | Chưa upload hoặc đo peak. |
| Dữ liệu thật | SHA khớp ba tài sản tokenizer, ba chuỗi ID, mẫu K/V và FFN. Trên tám ID, sai số K và V block 0 lần lượt 0,17171% và 0,39341%. Repack rồi khôi phục bốn hàng Gate/Up/Down khớp byte. | Chưa có logits của 52 block thật. |
| NumPy | 11/11 unittest với MUSE_ASSETS. Kiểm tie, scale hỏng, RoPE, GQA, teacher forcing qua biên chunk, đối chiếu logits. Lịch 52 block chạy với cả hai precision trên trọng số tổng hợp thu nhỏ, projection residual bằng zero. | Không đại diện cho chất lượng model. |
| HIP compiler | Sáu SHA gói AMD 7.14.0-3 khớp. Link libamdhip64.so.7, 14 entry kernel Wave64 của engine trong ELF riêng, dot4 và probe dot2. GEMV gốc 25 VGPR. GEMM 64×64×128 dùng 19456 B LDS, 72 VGPR gốc, 73 VGPR khi repack trong bộ test. Metadata engine báo 0 byte private và 0 spill. | Chưa đo occupancy, GB/s, latency hay throughput. |
| Runtime | Thiếu /dev/kfd. Probe, test HIP và CLI hợp lệ dừng ở hipSetDevice(0) với lỗi no ROCm-capable device is detected. | Chờ MI50 32 GiB. Không có kernel nào đã dispatch trên card. |

**Thí nghiệm block 0 trên CPU** — NumPy 1.26.4, một luồng OpenBLAS, [tám ID](RESEARCH.md#cpu-w4a8). SHA256 của 1.798.370.400 byte đầu là `9bbaab2d65c9cc1e86453e2b16736cf51604cd48dea11fea05e2498428f1e3f6`. Header cùng hai mẫu K/V và FFN trích lại khớp hash trước đó. Đối chiếu W4A8 với activation FP32, giữ KV FP16 trên cả hai đường. Tính trên toàn bộ phần tử của tám hàng. K/V trong bảng sau đã qua bước chuẩn bị cache nên khác phép đo projection phía trên.

| Vị trí | Sai số L2 tương đối | Cosine |
|---|---:|---:|
| Q sau RoPE | 0,32561% | 0,999994699 |
| K sau RoPE và ép half | 0,26142% | 0,999996583 |
| V sau ép half | 0,39499% | 0,999992199 |
| Đầu vào FFN sau RMS | 0,53334% | 0,999985781 |
| SwiGLU trước Down | 1,01246% | 0,999953261 |
| Residual ra khỏi block 0 | 0,40885% | 0,999991730 |

Đây là mẫu chẩn đoán, chưa đánh giá được sai số tích lũy qua 52 block. Khi có đủ GGUF, kiểm lại mẫu và so hai bộ logits cuối trước khi chọn precision.

<a id="layout-host"></a>

## T08 · Layout FFN trên host · 21/12/2026

[Chạy lại](BUILD.md) với hai block đầu, cùng tám ID và KV FP16. Đầu vào FFN và SwiGLU lấy từ lần chạy W4A8. Giữ nguyên mã, dx, tổng và thứ tự reduction khi thay α và β FP32 bằng hệ số đã làm tròn FP16. Đếm từng phần tử Y vượt 1e−4 + 1e−4·|Y gốc|, trên **toàn bộ hàng** của ba phép chiếu. Tỷ lệ này chỉ đo tác động của layout 160 B.

| Block | Gate trên 159.744 | Up trên 159.744 | Down trên 53.248 | Sai khác tuyệt đối lớn nhất |
|---|---:|---:|---:|---:|
| 0 | 75.340 | 119.225 | 24.799 | 0,005813 |
| 1 | 77.674 | 111.032 | 27.005 | 0,009882 |

**Dừng layout 160 B** theo [tiêu chí T08](BENCHMARK.md#layout-ab). Giữ phép kiểm làm tròn và overflow trên CPU. Các biến thể còn lại vẫn cần MI50 để kiểm Y và đo. C++ kiểm mã, dot INT32, correction, cặp hàng, khôi phục byte 144/148 và hệ số 192 B trên ba K tổng hợp cùng bốn hàng FFN thật. CTest Release và ASan/UBSan qua 3/3, build HIP qua 4/4 kiểm tra host, unittest qua 12/12.

Mã máy từ ROCm 7.14.0-3 sau khi dùng chung công thức K04. Cả năm GEMM dùng 19.456 B LDS, metadata báo 0 byte private. Số thanh ghi chỉ để theo dõi khi đổi kernel.

| Biến thể | VGPR GEMV | VGPR GEMM |
|---|---:|---:|
| A gốc 144 B | 21 | 72 |
| B tách 144 B | 24 | 72 |
| C tách 148 B | 25 | 73 |
| D ghép hàng 148 B | 29 | 75 |
| E hệ số FP32 192 B | 23 | 72 |

<a id="trace-host"></a>

## T03, T05, T15, T17–18 · Đối chiếu từng tensor · 21/12/2026

- [Thí nghiệm bốn block](BUILD.md) dùng tám ID, cùng vùng GGUF đã kiểm từng SHA như [mốc trước](#group-host). P1, QG, Q đều qua ba cách chia bản ghi 1, 5+3 và 8. NumPy tính forward một lần cho mỗi đường. Chia bản ghi chỉ kiểm truyền và ghép theo vị trí.
- [C++ trên CPU](../tests/trace.cpp) tính lại K03 từ b và z bằng std::round và _Float16. Với từng tổ hợp, 8 × 4 × (6656 + 19968) / 32 = 26.624 nhóm khớp NumPy về mã INT8, dx và tổng nguyên. Các tensor float còn lại được truyền nguyên trạng để kiểm thứ tự và kích thước. Chưa có kết quả forward độc lập trên GPU.
- [Bộ kiểm tra tổng hợp](../tests/test_trace.py) dùng sáu block mẫu, kiểm dữ liệu cắt ngắn, sai header, sai scale, tổng, mã, residual ở chunk cuối, dữ liệu thừa và tie greedy. Đã chạy cả CLI với dữ liệu phát lại qua pipe. 16/16 unittest Python khi đặt hai biến môi trường trong [hướng dẫn build](BUILD.md). CTest đạt 4/4 Release và ASan/UBSan, 5/5 ở hai thư mục build HIP trên host. Kiểm ISA có 15 kernel engine Wave64, gồm một kernel đọc lại cache chỉ khi trace, 6 probe và 21 test.
- Còn thiếu đối chiếu trên MI50, timing từng block và T03 toàn model. [Cách chạy](BUILD.md#layer-trace).

<a id="arena-host"></a>

## T16 · Vùng nhớ tạm dùng chung · 21/12/2026

[Lệnh dự toán](BUILD.md) dùng layout 144 B, U=512. Các số trong bảng là byte của một lần hipMalloc theo code. Chưa đo peak.

| C | Scratch | Tổng P1 | Tổng QG | Tổng Q |
|---:|---:|---:|---:|---:|
| 8.192 | 120.848.640 | 16.005.286.144 | 15.954.168.064 | 15.906.244.864 |
| 131.072 | 121.340.160 | 17.641.556.224 | 16.823.666.944 | 16.775.743.744 |
| 1.048.576 | 125.010.176 | 29.859.039.488 | 23.315.925.248 | 23.268.002.048 |

Attention, FFN và head chạy nối tiếp trong cùng stream nên dùng chung vùng tạm. Cần giữ thứ tự này khi đổi lịch. Tại C=8192, scratch giảm từ 147.944.192 xuống 120.848.640 byte. Với 16.000.000.000 byte trống giả lập và P1, U giảm từ 512 xuống 256, R=2304, tổng 15.934.654.720 byte.

[Test C++](../tests/host.cpp) kiểm giới hạn và vị trí từng vùng trong ba giai đoạn. [Test CLI](../tests/test_plan.py) kiểm 15 cấu hình ở đúng ngân sách và thiếu một byte, gồm QG cần 96 byte padding tại C=8193, U=511. CTest đạt 4/4 Release, 4/4 ASan/UBSan, 5/5 build HIP trên host. ISA vẫn có 14 kernel engine, 6 probe và 21 test Wave64.

<a id="group-host"></a>

## T03, T11–12, T15, T21 · Nhóm 0–3 và cache · 21/12/2026

Kiểm tra sau khi cập nhật attention và bộ chấm fixture ngày 21/12/2026 đạt 14/14 unittest Python với tài sản thật, 3/3 CTest cho từng bản Release và ASan/UBSan, 4/4 CTest trên host cho cả hai thư mục build HIP. Kiểm ISA xác nhận Wave64 cho 14 kernel engine, 6 kernel probe và 21 kernel test. Chưa chạy kernel trên MI50.

[Thí nghiệm CPU](BUILD.md) chạy cả chuỗi 0–3 bằng NumPy, tám ID như phép đo block 0. Dùng các vùng thật theo offset CSV, ghim [SHA256 từng vùng](../tests/block0.py) từ bản tải dở và HTTP Range của revision đã chọn. Mỗi đường chạy truyền residual của chính nó sang block tiếp. Sai số L2 tương đối của residual được tính trên 8 × 6656 phần tử sau mỗi block.

| Block | W4A8 P1 so với dequant P1 | W4A8 QG so với W4A8 P1 | W4A8 Q so với W4A8 P1 |
|---|---:|---:|---:|
| 0 local | 0,40885% | 0% | 0,47903% |
| 1 local | 0,39242% | 0% | 0,44574% |
| 2 local | 0,49031% | 0% | 0,59495% |
| 3 global | 0,51782% | 0,16083% | 0,60692% |

Cosine ở block 3 tương ứng 0,999986642, 0,999998707 và 0,999981582. QG chỉ thay KV ở block global nên ba hàng đầu khớp P1. Giữ P1 mặc định. Chưa thể suy chất lượng ở context dài hoặc sau 52 block từ mẫu này.

[Giới hạn đọc KV](../src/attention.hpp) dùng chung cho test host và kernel. Kiểm mọi query đến vị trí 8192 với chunk 1, 5, 64, 511, 512 và C nhỏ hơn W. Đối chiếu với vị trí tuyệt đối sau ghi cả chunk. Kiểm phân đoạn global đến vị trí 1.048.575. Scratch partial cho C=8192 giảm từ 8.519.680 xuống 66.560 byte theo công thức 32 × ceil(C/2048) × 520. Chưa đo peak VRAM hoặc tốc độ trên GPU.

[Chấm fixture](../tools/score.py) đã kiểm trên logits tổng hợp, gồm nhãn ở biên hai shard, tie top-5, lỗi NLL và chuỗi ID khác nhau. Không tính hàng cuối thiếu nhãn. Chưa có số đo PPL của Muse.

Còn thiếu xác minh toàn GGUF và hai lượt fixture T03, kiểm từng lớp trên card, xác nhận prefix khi nối lượt, autotuning và dữ liệu holdout. Cần ghi log theo [benchmark](BENCHMARK.md) trước khi chốt lựa chọn.

## Đường chính

- [ ] [T00](tickets/T00-environment.md) · Host + GPU · Tách compile/link khỏi launch. Xác nhận MI50, code object gfx906, cộng đúng 65537 phần tử và ghi ma trận từng stack.
- [ ] [T03](tickets/T03-fixtures.md) · Host + CPU · Hash khớp LFS, tái tạo IDs và fixture, có mẫu zero, biên và ngẫu nhiên. Tái hiện 3 hash ID, kiểm BOS, escape, RoPE và cả hai chuẩn CPU.
- [ ] [T02](tickets/T02-bandwidth.md) · GPU · Checksum khớp CPU, xác nhận dot2/dot4 bằng ISA và CPU, báo GB/s đọc và latency launch.
- [ ] [T04](tickets/T04-q4k.md) · GPU · So giải mã CPU T03 trên block thật, scale 0/63 và nibble 0/15.
- [ ] [T05](tickets/T05-q8.md) · GPU · So byte với reference cùng quy tắc làm tròn và ép half, thử ±max, zero và điểm nửa bước.
- [ ] [T06](tickets/T06-dot.md) · GPU · INT32 khớp và FP32 qua ngưỡng native, gồm số âm và triệt tiêu.
- [ ] [T08](tickets/T08-repack.md) · Host + CPU + GPU · Khôi phục đúng byte Q4_K cho 144/148 B, dot và min khớp T06. Phân loại riêng sai số 160/192 B.
- [ ] [T07](tickets/T07-gemv.md) · GPU · Kiểm toàn bộ shape, biên alignment, so M=1 theo layout, báo sai số, GB/s, ISA, VGPR, spill và ngân sách 52 FFN.
- [ ] [T09](tickets/T09-norm.md) · GPU · Đối chiếu riêng từng đầu ra, zero và vector cực nhỏ với cả hai epsilon.
- [ ] [T16](tickets/T16-runtime.md) · GPU · Ghi vị trí embedding, 52 block, output, KV, byte layout, chi phí nạp và peak RAM/VRAM. File cắt ngắn, sai shape và thiếu bộ nhớ bị từ chối an toàn.
- [ ] [T10](tickets/T10-qkvg.md) · GPU · So Q,K,V,G và slot cache tại 0,2047,2048 cho block 0 và 3. Kiểm scale chỉ áp dụng một lần và RoPE local tại 131071,1048575 bằng mẫu rời.
- [ ] [T11](tickets/T11-local.md) · GPU · Khớp attention CPU ở 2047,2048,2049,4097. Thử R−1,R,R+1,2R, chunk cắt biên và mask chặn slot cũ hoặc tương lai.
- [ ] [T12](tickets/T12-global.md) · GPU · So với softmax toàn dãy ở 1,2049,8193 token và score lớn. So direct và split, báo scratch, số nhóm và latency gồm merge.
- [ ] [T13](tickets/T13-gate.md) · GPU · So gate và output tại G=0,±80 và mẫu thật, đo chi phí fusion.
- [ ] [T14](tickets/T14-ffn.md) · GPU · Đo riêng Gate/Up và Down, kiểm SiLU âm lớn, byte K03 và VGPR so với chạy rời.
- [ ] [T15](tickets/T15-block.md) · GPU · So block 0,3,48,51 và chuỗi 0–3 với fixture, báo ms/block local và global.
- [ ] [T17](tickets/T17-sampling.md) · GPU · So logits, ID tại tie và softcap bão hòa. Đo latency GPU và chi phí trả ID.
- [ ] [T18](tickets/T18-cli.md) · End-to-end · Build và chạy offline thiếu llama.cpp/GGML. Đo tg128 trên ID cố định. Kiểm riêng greedy dừng tự nhiên, hai chuẩn số học, EOS/EOT, BOS, prefix, reset và lỗi biên.
- [ ] [T20](tickets/T20-prefill.md) · End-to-end · T20a đối chiếu layout cho cả GEMV và GEMM FFN. T20b so pp512/2048/8192, cold và warm TTFT, append, tg128 và peak. Kiểm M=1,5,6,16,17,32,33,48,49,64,65,512, biên W và R, phần dư và token cuối.
- [ ] [T21](tickets/T21-long-context.md) · End-to-end · So P1/QG/Q ở 8K,32K,128K về KV, peak, TTFT, tg128, PPL, top-1 và retrieval đầu/giữa/cuối. Báo riêng tiết kiệm và tốc độ. Thử 512K/1M khi đủ tài nguyên.
- [ ] [T22](tickets/T22-tuning.md) · End-to-end · Khóa manifest trước holdout. Kiểm hai phiên, precision từng projection, sai số tổng, TTFT, tg128, peak, P1 và các chế độ được giữ.

## Tùy chọn

- [ ] [T01](tickets/T01-baseline.md) · End-to-end · Có pp512, tg128@0 và tg128@8192 cho P0/P1/Q hoặc lý do ca bị chặn. Xác minh FA với V Q8.
- [ ] [T19](tickets/T19-graph.md) · End-to-end · So trace qua rollover và thay đổi số đoạn. Đo launch overhead và p50/p95 trước và sau capture.
- [ ] [T23](tickets/T23-speculative.md) · End-to-end · Greedy khớp từ draft đầu, khi nhận hết, từ chối đầu/giữa/cuối, qua biên ring, hết capacity và gặp EOG. Báo acceptance, ms/token, tok/s và peak VRAM.
- [ ] [T24](tickets/T24-multimodal.md) · End-to-end · So số token, embedding và logits cho ảnh vuông, chữ nhật và clip ngắn. Báo TTFT và VRAM riêng.
- [ ] [T25](tickets/T25-converter.md) · End-to-end · Cache khớp byte trên GPU và logits với repack lúc load. Từ chối cache hỏng hoặc sai phiên bản. Báo cold TTFT và điểm hòa vốn.
- [ ] [T26](tickets/T26-persistent.md) · End-to-end · Mỗi tile được ghi đúng một lần. Kết quả khớp mốc T22, qua test đuôi, reset và chạy lặp. Báo chi phí trong kernel và giữa các launch riêng.
- [ ] [T27](tickets/T27-prefix.md) · End-to-end · Cache chỉ hit đúng phiên và prefix. KV phục hồi khớp byte, logits và ID qua đối chiếu. Báo TTFT hit/miss, peak VRAM và số lượt hòa vốn.

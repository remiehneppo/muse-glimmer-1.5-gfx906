# Kế hoạch tối ưu decode Muse Glimmer trên MI50

Mốc gốc là `63ca5e8`, engine grouped W4A8, không LoRA hay drafter. Giữ nguyên [ADR-0001](adr/ADR-0001-grouped-only-architecture.md) và trọng số QAT. Đo riêng từng thay đổi trước khi gộp.

## Đợt 8 · Đo 52 layer và tối ưu Attention dài

[Trace từng bước](MI50_LAYER_TRACE.md) và [đối chứng 32K](results/mi50-layers.md) cho thấy chi phí attention chi phối phần tăng theo context. Thử lần lượt prefill Global, decode SWA rồi decode Global theo [P9-06 đến P9-08](tickets/P9-long-context-attention.md#p9-06). Giữ các đợt bên dưới làm mốc lịch sử.

## Đợt 7 · Prefill trên MI50

Ở 512 token, tốc độ prefill tăng từ **511,03 lên 523,39 tok/s** (+2,42%). [Đo A/B](results/mi50-round7-ab.jsonl) dùng hai tiến trình đã nạp model, luân phiên thứ tự chạy trong 10 cặp ở mỗi độ dài, xóa KV trước mỗi prompt. Hai token greedy trùng nhau ở cả 40 cặp. Tốc độ tính theo trung vị thời gian prefill.

| Token | Trước (tok/s) | Sau (tok/s) | Tăng |
|---:|---:|---:|---:|
| 128 | 465,74 | 477,61 | 2,55% |
| 256 | 501,92 | 515,78 | 2,76% |
| 512 | 511,03 | 523,39 | 2,42% |
| 513 | 497,39 | 509,22 | 2,38% |

[GEMM 64×64](results/mi50-round7-gemm-ab.json) đổi thứ tự workgroup để các tile liên tiếp dùng chung trọng số và bỏ một lần đồng bộ LDS ở cuối mỗi nhóm. [Attention](results/mi50-round7-attention-ab.jsonl) ghép cặp các thành phần khi truy cập LDS trên đường 8 lane. Các thay đổi này tập trung vào prefill.

Từ [số đo kernel](results/mi50-round7-kernels.json), tổng thời gian GEMM ước tính cho 52 lớp ở 512 token giảm từ 865,63 xuống 848,74 ms. Phần dot hữu ích đạt khoảng 30,36 TOPS, bằng 60,7% [mốc 49,996 TOPS](results/mi50-hardware-utilization.json) đo riêng cho lệnh dot. Tỷ lệ này chỉ áp dụng cho phép tính dot trong GEMM. Phần thời gian còn lại bao gồm đọc trọng số, giải nén W4, xử lý scale và đồng bộ nên không thể suy ra mức tăng tốc còn lại từ tỷ lệ này.

### Tile cuối có 33–63 hàng

[Lượt A/B bổ sung](results/mi50-round7-tails.jsonl) lấy bản đã tối ưu tile đầy đủ làm đối chứng. Với phần dư trên nửa tile, kernel dùng cùng thứ tự workgroup và bỏ cùng một lần đồng bộ. Grid làm tròn lên để giữ các hàng cuối. Cả 54 cặp đều sinh cùng hai token. Các tỷ lệ ở đây đo trên độ dài khác với bảng trên nên không cộng dồn.

| Token | Số cặp | Trước (tok/s) | Sau (tok/s) | Tăng |
|---:|---:|---:|---:|---:|
| 33 | 8 | 238,29 | 243,52 | 2,20% |
| 48 | 8 | 337,05 | 344,42 | 2,18% |
| 63 | 8 | 425,72 | 434,93 | 2,16% |
| 97 | 6 | 370,04 | 384,36 | 3,87% |
| 127 | 6 | 463,76 | 478,81 | 3,25% |
| 191 | 6 | 486,57 | 502,28 | 3,23% |
| 255 | 6 | 500,08 | 518,46 | 3,67% |
| 511 | 6 | 508,26 | 523,39 | 2,98% |

### Khởi động với NVMe

[Đo khởi động](results/mi50-round7-load.json) dùng target 14.364.768.256 byte, tiến trình mới, chunk 512 và một token đầu ra. Trước mỗi lượt nguội, công cụ yêu cầu Linux bỏ cache riêng tệp target bằng `POSIX_FADV_DONTNEED`. Sau khi hoàn tất sao chép, chạy `python tools/bench_load.py --cold --baseline <binary-cũ>` để đảo thứ tự hai bản qua hai lượt.

| Ổ và loader | Lượt nguội (giây) | Trung vị (giây) |
|---|---|---:|
| SATA ban đầu | 53,61 | 53,61 |
| NVMe với loader cũ | 10,96 và 10,78 | 10,87 |
| NVMe với hai bộ đệm | 9,35 và 9,27 | 9,31 |

Bản mới dùng hai vùng RAM ghim 16 MiB, luân phiên đọc tệp và chuyển dữ liệu sang GPU. Trên cùng NVMe, thời gian giảm 14,4%. Khi dữ liệu đã trong RAM, một lượt đo giảm từ 5,61 xuống 3,82 giây. Đã loại thử nghiệm ép đọc trước bằng WILLNEED vì mất 20,38 và 20,55 giây. So sánh với SATA chỉ có một mẫu ban đầu. Các số đo này không bao gồm nạp assistant.

## Đợt 6 · KV cache nhiều phiên và HTTP

[Thiết kế, cách chạy và số đo](SESSION_CACHE.md) bao gồm chuyển phiên, khôi phục KV, đối chiếu với llama.cpp và phát lại tác vụ coding agent.

## Đợt 5 · Tối ưu prefill cho prompt ngắn, phần dư và ngữ cảnh 8K ngày 27/12/2026

**Trên ba prompt tự nhiên dài 14–16 token, thời gian đến token đầu giảm từ 97,86 xuống 71,95 ms.** Với 8.192 token, thời gian này giảm từ 22,77 xuống 21,31 giây. Bản mới đạt tốc độ trung bình cao hơn llama.cpp ở 26/26 độ dài đã đo. [Kết quả từng lượt và trace](results/mi50-round5.json) gồm cả những độ dài sát biên tile. Đợt này tập trung vào prefill, giữ nguyên trọng số và thứ tự cộng cho decode một token.

| Token | Đợt 4 đo lại (tok/s) | Đợt 5 (tok/s) | Thay đổi | llama.cpp (tok/s) | So với llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 2 | 29,62 | 62,72 | +111,8% | 48,06 | +30,5% |
| 3 | 30,95 | 74,49 | +140,7% | 63,79 | +16,8% |
| 4 | 38,47 | 88,19 | +129,2% | 71,78 | +22,9% |
| 8 | 106,92 | 138,14 | +29,2% | 133,72 | +3,3% |
| 14 | 143,64 | 196,28 | +36,6% | 167,16 | +17,4% |
| 16 | 163,17 | 222,70 | +36,5% | 190,66 | +16,8% |
| 17 | 130,30 | 179,09 | +37,4% | 163,51 | +9,5% |
| 31 | 229,44 | 283,71 | +23,7% | 245,86 | +15,4% |
| 32 | 236,00 | 292,59 | +24,0% | 251,04 | +16,5% |
| 33 | 200,52 | 236,42 | +17,9% | 226,11 | +4,6% |
| 63 | 357,78 | 424,38 | +18,6% | 301,64 | +40,7% |
| 65 | 223,19 | 390,51 | +75,0% | 243,36 | +60,5% |
| 66 | 224,66 | 376,72 | +67,7% | 247,02 | +52,5% |
| 68 | 228,00 | 359,50 | +57,7% | 254,26 | +41,4% |
| 72 | 239,78 | 357,10 | +48,9% | 268,86 | +32,8% |
| 80 | 264,11 | 369,93 | +40,1% | 297,17 | +24,5% |
| 81 | 266,52 | 344,10 | +29,1% | 241,28 | +42,6% |
| 96 | 310,07 | 379,31 | +22,3% | 284,43 | +33,4% |
| 97 | 311,29 | 366,44 | +17,7% | 253,87 | +44,3% |
| 128 | 470,98 | 470,40 | -0,1% | 325,93 | +44,3% |
| 129 | 302,26 | 443,20 | +46,6% | 280,04 | +58,3% |
| 225 | 386,51 | 449,99 | +16,4% | 315,78 | +42,5% |
| 256 | 504,27 | 508,93 | +0,9% | 353,67 | +43,9% |
| 511 | 438,12 | 509,50 | +16,3% | 345,30 | +47,6% |
| 512 | 511,05 | 516,03 | +1,0% | 373,59 | +38,1% |
| 8.192 | 359,71 | 384,43 | +6,9% | 347,83 | +10,5% |

**Đo lặp ở hai mốc sát nhất.** Tách một phiên mới, chạy 10 lượt mỗi bên. Ở 8 token, MI đạt 138,28 so với 135,09 tok/s (+2,4%). Ở 33 token, kết quả tương ứng là 236,46 và 227,78 tok/s (+3,8%). Một lượt llama.cpp ở 8 token chỉ đạt 113,17 tok/s. Nếu dùng trung vị, MI hơn 0,5% ở 8 token (138,21 so với 137,50) và 3,6% ở 33 token (236,43 so với 228,31). Xem 8 token là gần ngang nhau. Các lượt bổ sung này không gộp vào bảng trên.

**Cách đo.** Hai bản chạy lần lượt trên cùng MI50 giới hạn 178 W với `muse-run --serve --capacity 16384 --chunk 512 --kv-mode q4 --adaptive-split-k`, HIP Graph, greedy, không drafter. Mỗi phiên khởi động bằng 128 token, reset trước từng prompt, bỏ thời gian load model. Prompt tổng hợp dùng `[200000] + [101+i%1000 for i in range(n-1)]`. Lấy trung bình tốc độ hai lượt ở mỗi độ dài. Phiên chính chạy 128, 256, 512 rồi đảo thứ tự, tiếp theo là hai lượt 8K và ba prompt tự nhiên. Phiên đo biên tile chạy tăng dần rồi giảm dần. Mỗi prompt tổng hợp sinh một token, riêng 8K sinh 33. Prompt tự nhiên sinh tối đa 128 token, mỗi prompt chạy một lần mỗi bản.

**Decode.** Với ba prompt tự nhiên, tốc độ sinh sau token đầu đạt 43,60–43,62 tok/s. Hai lượt 8K đạt 40,43 và 40,50 tok/s trong 32 bước sau prefill. Cả hai bản dùng tối đa 14.512 MiB VRAM trong phiên chính. Chênh lệch prefill ở 128 token là −0,12% so với bản trước và có thể nằm trong dao động đo.

**Giới hạn so sánh.** llama-bench `de1146226` chạy hai lượt sau warmup, batch 2.048, microbatch 512, Flash Attention, GGUF tổng hợp cùng kiến trúc, trọng số và cả hai loại KV đều Q4_0. MI dùng trọng số Meta QAT thật, SWA FP16 và global Q4. Hai công cụ khác cả đầu vào lẫn cách lấy token. Số liệu đo tốc độ của hai cấu hình, không đánh giá chất lượng văn bản. Những chênh lệch nhỏ cần đo thêm để tách khỏi nhiễu.

### Thay đổi và kiểm chứng

- **[GEMM](../src/gemm.hpp) và [chọn tile](../src/dispatch_gemm.hpp).** Với bốn ma trận đã hoán vị và A8 căn 16 byte, GEMV dùng chung trọng số và scale/offset cho 1–4 hàng, mỗi hàng có bộ tích lũy riêng. Từ 5 hàng dùng tile 8×16, 16×32, 32×64 hoặc 64×64. Tách riêng 17–18 hàng thành 16 hàng và 1–2 hàng. Ở tile thiếu hàng, chặn chỉ số đọc tại hàng cuối và chỉ ghi các hàng thật. Khi có 1–32 hàng dư sau các khối đầy đủ, chạy riêng phần dư bằng GEMV hoặc tile nhỏ. Ví dụ 65 token dùng một tile 64 hàng và một lượt GEMV. Giữ nhánh tổng quát cho dữ liệu lệch căn.
- **[Softmax khi nạp prompt](../src/prefill_attention.hpp).** Một trong hai hệ số luôn bằng 1 với điểm hữu hạn. Chỉ tính một hàm mũ và chỉ đổi tỷ lệ phần tích lũy khi có cực đại mới. Với 8 lane mỗi head tại vị trí 4.096, thời gian mỗi lớp FP16 ở M=512 giảm từ 7,83 xuống 6,38 ms, Q4 ở M=256 với 3 phần từ 8,09 xuống 6,39 ms. Số VGPR giảm từ 81 và 82 xuống 63. Các mốc này dùng trung vị năm lượt HIP event sau warmup.
- **Review Helium High qua Antigravity CLI.** Bản nạp trước trọng số qua ranh giới nhóm cho đầu ra khớp từng bit nhưng tràn thanh ghi, dùng 1.800 byte bộ nhớ tạm mỗi luồng. Gate/up 512 token mất 179,18 ms mỗi lớp so với 9,07 ms ở bản cũ. Giảm unroll vẫn mất 83,22 ms. Không tích hợp hai biến thể này.

**Giới hạn phần cứng ở 512 token.** Trace rocprofv3 ghi nhận attention mất 55,39 ms so với 65,14 ms ở đợt 4. GEMM bốn phép chiếu chiếm 898,05 ms, tương ứng 90,3% thời gian kernel. Tính hai phép toán trên mỗi tích và loại LM head, riêng GEMM đạt 28,69 TOPS, bằng 57,4% [mốc dot4 độc lập](results/mi50-hardware-utilization.json). Tính trên toàn thời gian prefill, cùng lượng công việc này đạt 25,97 TOPS. Tỷ lệ này chỉ phản ánh phần tính tích vô hướng hữu ích. Giải mã INT4, áp dụng scale/offset và di chuyển dữ liệu cũng tiêu tốn thời gian GPU.

**Kiểm tra.** CTest qua 15/15. `muse-gemm --check-interleaved` đối chiếu từng bit và vùng đệm trên bốn phép chiếu, 27 kích thước với địa chỉ gốc, 8 ca chỉ căn 16 byte và 8 ca chỉ căn 4 byte. `muse-attn` qua tám ca so sánh từng bit, gồm điểm bằng nhau, đổi cực đại qua nhiều tile, giá trị hàm mũ về 0 và SWA quấn vòng. `muse-kv-q4`, `muse-norm`, HIP Graph và DFlash block 8/16 ở cả hai lịch đều qua. Hai bản khớp 476 ID sinh ra trong hai phiên sau khi loại warmup. Tiếp tục giữ `--adaptive-split-k` là tùy chọn.

### Chạy lại hai phiên MI

Từ thư mục gốc sau khi build HIP, đoạn sau chạy lại toàn bộ prompt theo đúng thứ tự và ghi JSONL vào một thư mục tạm. Đặt biến môi trường `MUSE_RUN` để dùng binary khác.

```bash
set -eo pipefail
out=$(mktemp -d)
echo "$out"
for suite in cli tile_boundaries; do
    python3 - "$suite" <<'PY' | "${MUSE_RUN:-build-native-hip/muse-run}" --model .local/glimmer-target.mi50 --capacity 16384 --chunk 512 --kv-mode q4 --adaptive-split-k --serve >"$out/$suite.jsonl"
import json, sys
with open("docs/results/mi50-round5.json") as f:
    report = json.load(f)
natural = dict(zip(["python", "vi", "en"], report["natural_inputs"]))
for case in report[sys.argv[1]]:
    n, name = case["length"], case["test"]
    ids = natural[name] if name in natural else [200000] + [101 + i % 1000 for i in range(n - 1)]
    limit = 128 if name in natural else (33 if n == 8192 else 1)
    print(json.dumps(dict(reset=True, ids=ids, max_tokens=limit)))
PY
done
```

## Đợt 4 · Giảm thời gian nạp prompt dài trên MI50 ngày 27/12/2026

**Nạp đủ 8.192 ID mất 22,72 giây, giảm 20,80 giây so với bản đợt 3 đo lại.** Tốc độ prefill tăng 91,5%. Sau khi nạp prompt, 32 bước decode đạt 40,41 tok/s. Hai bản sinh cùng 33 ID, gồm cả token đầu. Mức VRAM đỉnh của cả hai lượt là 14.512 MiB. Xem [các lượt chạy, kiểm tra và trace](results/mi50-round4.json).

| Prompt | Trước (tok/s) | Sau (tok/s) | Tăng | llama.cpp (tok/s) | So với llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 128 | 445,49 | 475,91 | +6,8% | — | — |
| 256 | 464,50 | 506,19 | +9,0% | — | — |
| 512 | 442,82 | 510,93 | +15,4% | 370,71 | +37,8% |
| 4.107 | 229,61 | 391,91 | +70,7% | — | — |
| 8.192 | 188,22 | 360,51 | +91,5% | 348,24 | +3,5% |

Đo bằng `muse-run --serve` trên cùng MI50 32 GiB, giới hạn 178 W. Cả hai bản dùng grouped W4A8, SWA FP16, global Q4, greedy, HIP Graph, `--adaptive-split-k`, capacity 16.384, chunk 512, không drafter. Reset cache trước mỗi prompt. Chuỗi ID là `[200000] + [101 + i % 1000 for i in range(n-1)]`. Sau một lượt khởi động 128 token, lấy trung bình hai lượt cho mỗi prompt ngắn. Hai prompt dài chạy một lượt mỗi bản, 4.107 trong phiên kiểm tra hồi quy và 8.192 sau loạt prompt ngắn. Thời gian chờ tính từ khi nhận prompt đến token đầu tiên, loại thời gian nạp trọng số.

**Phạm vi so sánh.** Đo lại llama.cpp `de1146226` cho prefill 512 và 8.192, một lượt tính thời gian mỗi độ dài sau warmup. llama-bench chạy GGUF Q4_0 tổng hợp cùng kiến trúc, cả hai loại KV ở Q4_0, batch 2.048 và microbatch 512. MI dùng trọng số Meta QAT thật và prompt tổng hợp. Khác biệt về trọng số, KV, cách nạp prompt và lấy token giới hạn kết luận về từng kernel. Khoảng cách ở 8K nhỏ và mới có một lượt mỗi bên, cần đo lặp trước khi khẳng định lợi thế.

### Thay đổi kernel

- **[Prefill attention](../src/prefill_attention.hpp).** Một block xử lý 16 query head dùng chung một KV head. Block nạp hoặc giải mã tám cặp K/V vào LDS một lần. Mỗi head dùng 8 lane khi tích số token và số phần KV đạt 96, dùng 16 lane dưới ngưỡng này. Cộng các thành phần cách nhau 64, 32, … trong thanh ghi rồi dùng hoán vị lane để hoàn thành cây cộng cũ. Vẫn cập nhật softmax theo từng khóa đúng thứ tự. Áp dụng cho nhiều token, cả lịch mặc định và adaptive.
- **[Gộp split-K](../src/attention_kernels.hpp).** Hai wave cùng tìm cực đại rồi mỗi luồng tích lũy một trong 128 thành phần đầu ra theo thứ tự các phần KV. Khi thử riêng 256 phần, thời gian giảm từ 36,3 xuống 25,9 µs.
- **[O projection](../src/dispatch_gemm.hpp).** Review bản Helium High từ Antigravity CLI bằng 16 bộ trọng số luân phiên. Nạp trước một nhóm và dùng DPP đạt 22,71 µs, chậm hơn bản gốc 22,34 µs. Chỉ giữ bước trao đổi giữa hai nhóm 8 lane bằng DPP, đạt 20,57 µs. Các biến thể cho kết quả khớp từng bit.
- **[GEMM prefill](../src/gemm.hpp).** Bỏ bốn phần tử đệm của mỗi hàng LDS trên đường 64×64 đầy đủ. Hai bộ đệm kép chiếm 16 KiB thay vì 17 KiB. Vẫn giữ đệm cho đường tổng quát. Trước thay đổi này, bản đã tối ưu attention đạt 494,49 tok/s ở 512 và 352,52 tok/s ở 8K.

### Decode và kiểm tra

| Vị trí | Trước (tok/s) | Sau (tok/s) | llama.cpp (tok/s) | Sau so với llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 43,57 | 43,69 | 34,29 | +27,4% |
| 4.096 | 41,32 | 41,43 | 32,06 | +29,2% |
| 8.192 | 40,84 | 40,94 | 31,83 | +28,6% |
| 32.768 | 38,33 | 38,45 | 28,90 | +33,1% |
| 65.536 | 35,27 | 35,39 | 26,07 | +35,8% |

Cùng phép đo `bench_decode_at` với đợt 3, capacity 131.072, chunk 512, KV trung tính, ID 200000, hai lượt 128 bước ở mỗi vị trí. Mức tăng 0,23–0,35% giữa hai bản MI rất nhỏ và có thể nằm trong dao động đo. Các mốc decode llama.cpp lấy từ [đợt 3](results/mi50-round3.json).

Đã qua 15/15 CTest. `muse-attn` so sánh từng bit với kernel cũ trong bảy ca FP16/Q4 gồm vòng đệm SWA quấn, tile lẻ, prompt 512 và hai phía ngưỡng 96. So trực tiếp các phần trước khi gộp nếu có split-K. `muse-kv-q4`, `muse-gemm --check-interleaved`, `muse-norm` và HIP Graph đều qua. Trong phiên hồi quy gồm ba prompt tự nhiên và hai chuỗi tổng hợp từ đợt 3, 426/426 ID khớp trước và sau. Kiểm tra này giữ cùng lịch attention, chưa đánh giá chất lượng trên văn bản độc lập. DFlash block 8/16 khớp greedy trên cả hai lịch, gồm rollback qua mốc 2.048. Lịch adaptive vẫn là tùy chọn.

Trace rocprofv3 khi nạp 512 token cho thấy tổng thời gian attention của 52 lớp giảm từ 201,49 xuống 65,14 ms. GEMM trong các lớp chiếm 901,53 ms, tương đương 89,4% thời gian kernel. Khi decode 64K, gộp split-K giảm từ 0,75 xuống 0,59 ms/token. Mốc cũ lấy từ [trace đợt 3](results/mi50-round3-hardware.json).

## Đợt 3 · Tối ưu prefill và decode trên MI50 ngày 27/12/2026

**Decode 64K tăng 5,9%, prefill 512 tăng 12,3% so với bản đợt 2 đo lại.** Cùng một MI50 32 GiB, giới hạn 178 W, grouped W4A8, SWA FP16, global Q4, greedy, HIP Graph, `--adaptive-split-k`, không dùng drafter. Xem [kết quả từng lượt](results/mi50-round3.json) và [số đo phần cứng](results/mi50-round3-hardware.json).

| Phép đo | Trước (tok/s) | Sau (tok/s) | Tăng | llama.cpp (tok/s) | Chênh với llama.cpp |
|---|---:|---:|---:|---:|---:|
| Decode ngắn | 42,81 | 43,52 | +1,7% | 34,29 | +26,9% |
| Decode 4K | 40,36 | 41,10 | +1,8% | 32,06 | +28,2% |
| Decode 8K | 39,76 | 40,64 | +2,2% | 31,83 | +27,7% |
| Decode 32K | 36,66 | 38,15 | +4,1% | 28,90 | +32,0% |
| Decode 64K | 33,15 | 35,11 | +5,9% | 26,07 | +34,7% |
| Prefill 128 | 383,89 | 439,56 | +14,5% | 330,63 | +32,9% |
| Prefill 256 | 404,14 | 457,99 | +13,3% | 357,74 | +28,0% |
| Prefill 512 | 390,23 | 438,10 | +12,3% | 376,91 | +16,2% |

Đo bằng cùng chương trình HIP gọi engine với capacity 131.072 và chunk 512. Mỗi bản chạy hai lượt, tăng rồi giảm theo độ dài. Decode dùng `bench_decode_at` với KV trung tính, ID 200000, một bước khởi động và 128 bước tính giờ ở mỗi vị trí. Prefill đo thời gian thực của `forward_prompt_chunked` sau reset, tính cả LM head ở hàng cuối. Hai lượt đủ để định hướng tối ưu, chưa cho khoảng tin cậy thống kê.

**Giới hạn so sánh.** Dùng lại [mốc decode đợt 2](results/mi50-decode-wave.json) và [mốc prefill llama.cpp](results/llamacpp-q4_0-mi50.json) trên cùng MI50. llama.cpp `de1146226` dùng GGUF Q4_0 tổng hợp cùng kiến trúc, cả hai loại KV là Q4_0 và được nạp qua prefill. MI dùng trọng số Meta QAT thật. Chênh lệch phản ánh hai cấu hình chạy, chưa tách riêng ảnh hưởng của kernel, lượng tử hóa, dữ liệu cache và lấy mẫu. Tùy chọn adaptive vẫn có thể sinh token khác lịch mặc định như ghi nhận ở đợt 2.

### Đo từng thay đổi

- **Global Q4.** Từ 64 phần KV, mỗi wave dùng chung K/V cho hai Q head kề nhau. Khi cực đại không đổi, bỏ phép nhân với 1 trong bước cập nhật softmax. Tại 64K, trace 13 lớp giảm từ 5,54 xuống 4,33 ms/token. Vì cache trung tính dễ giữ nguyên cực đại, kiểm tra thêm bằng `muse-kv-q4` với KV ngẫu nhiên. Ở độ dài 65.536, gồm cả bước gộp 128 phần, p50 giảm từ 445,28 xuống 350,32 µs. Probe ở vị trí 65.536 dùng 256 phần do đã qua ngưỡng.
- **Review Helium High qua Antigravity CLI.** Bản bốn head dùng 296 byte scratch mỗi luồng khi biên dịch với giới hạn ban đầu. Sau khi chỉnh giới hạn thanh ghi, hai head nhanh hơn bốn. Giữ cách chia sẻ K/V, dùng chung vòng lặp cho FP16 và Q4, giữ cách tách mã Q4 cũ. Bản hai head dùng 120 VGPR và 0 byte scratch trong phép đo riêng. Bỏ thử nghiệm đổi layout LM head vì cả ba lượt đo ngắn, 8K và 64K đều chậm hơn bản đối chứng.
- **O projection và A8.** Mỗi hàng O dùng hai nhóm 8 lane và giữ thứ tự cộng FP32. Lượng tử hóa vector attention 4.096 phần tử dùng 16 wave, mỗi lane đọc bốn số một lần. Tại 8K, tổng thời gian O giảm từ 1,64 xuống 1,51 ms/token, A8 từ 0,48 xuống 0,20 ms/token. Kết quả O trong engine thấp hơn mức tăng của microbenchmark.
- **Prefill.** Với tile 64×64 đầy đủ và các hàng A8 căn 16 byte, bỏ kiểm tra biên và mở toàn bộ 16 bước dot4 bên trong. Giữ kiểm tra biên và tải vô hướng khi cần. Tổng thời gian các phép chiếu trong 52 lớp ở prompt 512 giảm từ 1.059 xuống 928 ms trong trace.

### Phần cứng và ưu tiên tiếp theo

Dùng lại [mốc đọc HBM và dot4 đo trực tiếp](results/mi50-hardware-utilization.json) trên cùng GPU. Chia số byte đọc theo FetchSize cho thời gian thực của lượt thứ hai. Thời gian kernel lấy riêng từ rocprofv3.

| Decode | GPU busy | Đọc HBM | So với 770,4 GB/s | VALU busy theo thời gian kernel |
|---|---:|---:|---:|---:|
| Ngắn | 100% | 598 GB/s | 77,7% | 24,7% |
| 8K | 100% | 564 GB/s | 73,3% | 25,7% |
| 64K | 100% | 498 GB/s | 64,6% | 31,9% |

GPU busy chỉ cho biết thời gian GPU bận. Tại 8K, gate/up đạt khoảng 723 GB/s, gần 94% mốc đọc, trong khi O mới đạt 487 GB/s. Ở 64K, global Q4 còn tốn 4,33 ms/token với VALU busy 73% và L2 hit 91%. Nên ưu tiên giảm số phép giải mã K/V và chi phí gộp các phần. Theo dõi cả norm gộp vì trace 8K tăng từ 1,23 lên 1,34 ms/token. Prefill 512 đạt khoảng 22,1 TOPS hữu ích của các phép chiếu, tương đương 44% bài dot4 độc lập. Chỉ số này loại trừ phép toán attention và lượng tử hóa.

### Hồi quy

Trong `--serve`, capacity 16.384, chunk 512, cùng lịch adaptive, hai bản sinh trùng 426/426 ID. Ba prompt Python, tiếng Việt và tiếng Anh từ đợt 2 lần lượt sinh 128, 104 và 128 token. Hai prompt tổng hợp 512 và 4.107 ID sinh 33 token mỗi prompt. Sau khi nạp đủ 4.107 ID, prefill tăng từ 217,32 lên 230,49 tok/s và decode từ 40,01 lên 40,65 tok/s. Đây là kiểm tra hồi quy, chưa đánh giá chất lượng trên tập độc lập.

Bản CLI cuối chạy lại prefill với chunk 512, bỏ lượt khởi động và lấy trung bình hai lượt. Prompt 128, 256 và 512 lần lượt đạt 440,34, 458,76 và 437,46 tok/s. Sau khi nạp đủ 8.192 ID tổng hợp, prefill đạt 187,58 tok/s và 32 bước decode tiếp theo đạt **40,13 tok/s** với K/V do model tạo.

Đã qua 15/15 CTest, `muse-gemm --check-interleaved` (gồm M=64 và địa chỉ A8 lệch 4 byte), `muse-norm`, `muse-attn` và `muse-kv-q4`. So sánh từng bit của max, tổng và vector đầu ra trước gộp giữa kernel một và hai head tại vị trí 4.096, 8.192, 65.536 và 131.071 đều khớp. HIP Graph khớp greedy, top-k, đổi lịch và reset prefix. DFlash block 8/16 qua cả hai lịch, kể cả rollback qua 2.048.

Ở vị trí 1.048.500, cấu hình chunk 64 đạt **12,18 tok/s** trong 8 bước, so với 9,62 ở đợt 2, dùng 18.654 MiB VRAM. Probe này khởi tạo cache trung tính. Chưa có số đo llama.cpp tương ứng hoặc phép đo prefill đầy đủ 1M.

Để đo lại từng vị trí trên CLI, chạy từ thư mục gốc sau khi build HIP và đặt trọng số target ở đường dẫn bên dưới.

```bash
for pos in 0 4096 8192 32768 65536; do
  build-native-hip/muse-run --model .local/glimmer-target.mi50 \
    --capacity 131072 --chunk 512 --kv-mode q4 --adaptive-split-k \
    --ids 200000 --probe-pos "$pos" --max-tokens 128
done
```

## Đợt 2 · Decode trên MI50 ngày 27/12/2026

**Đạt 42,83 tok/s ở ngữ cảnh ngắn và 39,89 tok/s ở 8K** với `--adaptive-split-k`, greedy, không dùng drafter. Tại năm vị trí đo, tốc độ cao hơn 24,9–27,6% so với mốc llama.cpp Q4_0. [Dữ liệu từng lượt](results/mi50-decode-wave.json) gồm thời gian GPU, thời gian thực, kiểm tra số học và kết quả ứng dụng.

| Vị trí | MI gốc | MI đợt 1 | MI đợt 2 | llama.cpp | MI đợt 2 so với llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 0 | 27,89 | 28,10 | **42,83** | 34,29 | +24,9% |
| 4.096 | 10,60 | 25,64 | **40,49** | 32,06 | +26,3% |
| 8.192 | 10,34 | 24,62 | **39,89** | 31,83 | +25,3% |
| 32.768 | 9,66 | 20,40 | **36,75** | 28,90 | +27,2% |
| 65.536 | 8,93 | 16,56 | **33,26** | 26,07 | +27,6% |

Đơn vị tok/s. MI đợt 2 dùng `bench_decode_at`, capacity 131.072, chunk 128, KV trung tính, HIP Graph, token khởi động 200000. Đo 128 bước × 2 lượt mỗi vị trí, theo thứ tự tăng rồi giảm. Mỗi bước gồm cả copy ID về CPU, mỗi lượt có một bước warmup. Bản CLI cuối đo lại tại 0, 8K và 64K cho kết quả 42,89 / 39,73 / 33,28 tok/s. Với **prefill đủ 8.192 ID tổng hợp**, cache chứa K/V do model tính, decode 32 bước đạt **39,46 tok/s** và prefill đạt 163,44 tok/s. Ca này chỉ kiểm tra throughput và đường đọc KV.

Lấy mốc llama.cpp `de1146226` từ [phép đo lại tại 0 và 8K](results/mi50-decode-ab.json) và [báo cáo ngày 26/12 cho 4K, 32K, 64K](results/llamacpp-q4_0-mi50.json). MI đọc Meta QAT fractional Q4 thật, SWA FP16 và global Q4. llama.cpp chạy GGUF tổng hợp cùng kiến trúc, Q4_0 cho trọng số và cả hai loại KV, tạo cache bằng prefill. Đây là mức chênh giữa hai cấu hình trên cùng GPU. Khác biệt về lượng tử hóa, nội dung cache và cách lấy token giới hạn kết luận về hiệu quả riêng của kernel và chất lượng model. Hai cột MI cũ dùng 16 bước tại 4K, 32K và 64K.

Kiểm tra bổ sung với KV trung tính. Tại 8K, global FP16 và chunk 1 đạt 39,38 tok/s trong 16 bước. Tại pos 1.048.500, global Q4 và chunk 64 đạt 9,62 tok/s trong 8 bước, dùng 18654 MiB VRAM. Chưa có mốc llama.cpp tương ứng ở 1M.

### Thay đổi đã kiểm tra

- **Trọng số.** Sau khi xác minh upload, GPU sắp lại các nhóm 256 của 128 hàng liền kề. Mỗi wave đọc 8 hàng tại cùng chỉ số nhóm. DPP cộng dot INT32 trong từng 8 lane. Mỗi hàng vẫn cộng nhóm theo thứ tự cũ trong FP32. Dùng chung trọng số cho mọi M, giữ nguyên file, scale, offset, embedding và LM head. Cần 16 MiB tạm khi nạp. `muse-gemm --check-interleaved` kiểm tra QKVG, O, gate/up và down với M = 1, 2, 3, 8, 15, 17, 65. Đầu ra khớp từng bit với `gemm_ref`, vùng đệm nguyên vẹn.
- **Norm và A8.** 1.024 luồng chia phần tính theo phần tử. Giữ 256 chuỗi cộng bình phương và thứ tự gộp 128, 64, …, 1. Dùng dot4 để cộng 4 mã A8 có dấu cùng lúc. Trong phép đo riêng, kernel gộp giảm từ 26,0 xuống 11,0 µs. `muse-norm` đối chiếu residual, scale, mã và tổng nhóm từng bit với hai kernel tách rời cho cả hai kiểu pre-norm.
- **Attention.** Đã review bản Helium High qua Antigravity CLI, đo các cấu hình rồi gộp mã dùng chung. Mỗi wave phụ trách một Q head và một phần KV. Nhóm 16 lane cho FP16, 8 lane cho Q4. Tách tile đủ và phần dư để tránh kiểm tra biên trong vòng lặp chính. Dùng softmax cơ số 2, đưa max về log tự nhiên trước khi gộp. Tách scale/offset Q4 chung khỏi các phép nhân từng phần tử. Lịch mới bắt đầu chia ở pos 32. Trên cache khác 0, sai số L2 tương đối của đường Wave64 so với CPU dưới 10⁻⁶ với FP16 và 2,19 × 10⁻⁶ ở pos 8.192 với Q4 đã giải mã. Sai số này chưa bao gồm lượng tử hóa cache.
- **Kiểm tra engine.** 15/15 CTest qua. HIP Graph bật/tắt cho cùng kết quả greedy, top-k, qua ngưỡng 2.048 và reset prefix trong bài thử. Bản mặc định dùng GEMV, norm và gộp partial mới, giữ cách tính attention cũ. Một lượt 128 bước tại pos 0 đạt 40,12 tok/s với cấu hình này. Dùng `--adaptive-split-k` khi chấp nhận khả năng thay đổi token do thứ tự phép toán.

### Prefill, độ lệch số và DFlash

Sau một lượt warmup 128 token, trung bình hai lượt mỗi độ dài, capacity 16.384, chunk 512, sinh một token, reset trước mỗi lượt. Đối chiếu với cột `short_kv_q4_0` trong báo cáo llama.cpp. Kết quả thay đổi theo chunk. Khi đặt chunk 128, cùng prompt 512 chỉ đạt khoảng 347 tok/s, thấp hơn llama.cpp.

| Prompt | MI chunk 512 | llama.cpp | Chênh lệch |
|---:|---:|---:|---:|
| 128 | 386,58 | 330,63 | +16,9% |
| 256 | 407,07 | 357,74 | +13,8% |
| 512 | 392,89 | 376,91 | +4,2% |

Dùng ba prompt trong JSON, BOS 200000, greedy tối đa 128 token. Nạp 32 ID đầu từ prompt và phần tiếp do cấu hình mặc định sinh ra. Sau đó đưa cùng từng ID ở vị trí 32–95 vào hai cấu hình rồi so logits sau softcap trên toàn bộ 202.048 ID. KL tính theo hướng mặc định sang Wave64. Cột cuối đo bằng cách cho từng cấu hình tự sinh tiếp từ prompt ban đầu.

| Prompt | Top-1 trùng trên 64 bước | KL trung bình (nat) | Token đầu tiên khác nhau khi tự sinh |
|---|---:|---:|---:|
| Python | 63 | 0,00107 | 81 |
| Tiếng Việt | 59 | 0,01977 | 30 |
| Tiếng Anh | 63 | 0,02608 | 72 |

Khớp top-1 ở 185/192 bước có đầu vào cố định. Đây là kiểm tra sai khác giữa hai cấu hình trên ba mẫu, chưa đủ để kết luận chất lượng tương đương. Với prompt tổng hợp 512, 2.193 và 8.192 ID, Wave64 khớp 33/33 token với kết quả gốc ở các ca đã đo. Không suy rộng từ các chuỗi lặp này sang văn bản tự nhiên.

**DFlash.** Trong phép thử ba prompt trên với attention mặc định, block 8 đạt 19,98–33,79 tok/s và block 16 đạt 15,35–25,02 tok/s. Target chạy độc lập đạt 39,07–39,82 tok/s trong cùng phép thử. Dữ liệu này đo trước khi sửa bước xác minh, ở độ dài dưới 2.048, nơi lịch mặc định không đổi. Không dùng DFlash trong bảng so sánh decode.

Khi kiểm tra từ prompt 2.044 ID, một block 16 có thể bao gồm cả vị trí cần một phần global và vị trí cần hai phần. Chọn số phần bằng vị trí cuối block làm thay đổi thứ tự tính với các hàng trước ngưỡng. Đã sửa xác minh DFlash để mỗi truy vấn dùng lịch decode tương ứng, giữ chung GEMM theo block. Với Wave64, các truy vấn lần lượt dùng lại vùng partial trên cùng stream. `--test-dflash` qua cả hai cấu hình, gồm block 8/16, ép từ chối, chấp nhận và rollback qua mốc 2.048. Đây là biên cửa sổ SWA. Với chunk 128, vòng đệm vật lý có 2.176 slot.

### Bước tiếp theo

Đo thêm chất lượng trên tập văn bản dài có đáp án chuẩn trước khi cân nhắc đổi mặc định. Về tốc độ, phần còn lại có lợi ích rõ nhất là prefill dài và chi phí xác minh bản nháp khi tỷ lệ chấp nhận thấp. Giữ riêng phép đo prefill, decode một token và tốc độ có drafter.

## Đợt 1 · Số đo trước khi thay layout và kernel Wave64

**Khi bật `--adaptive-split-k` ở 8K, decode Q4 tăng 2,38 lần, từ 10,34 lên 24,62 tok/s.** Đây là tùy chọn thử nghiệm vì đã ghi nhận khác biệt token ở prompt 512. Thay đổi chính là chia KV cho cả attention cục bộ lẫn toàn cục. Không đổi mã INT4, scale, offset hay định dạng KV. Các số trong mục này mô tả bản trung gian.

| Vị trí bắt đầu | Bước MI | MI gốc (tok/s) | MI bật tùy chọn (tok/s) | Tăng | llama.cpp Q4_0 (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 128 | 27,89 | 28,10 | 1,01× | 34,29 |
| 512 | 16 | 20,21 | 28,10 | 1,39× | — |
| 2.048 | 16 | 11,09 | 26,21 | 2,36× | — |
| 4.096 | 16 | 10,60 | 25,64 | 2,42× | 32,06* |
| 8.192 | 128 | 10,34 | 24,62 | 2,38× | 31,83 |
| 32.768 | 16 | 9,66 | 20,40 | 2,11× | 28,90* |
| 65.536 | 16 | 8,93 | 16,56 | 1,86× | 26,07* |

MI đo trước và sau bằng cùng hàm `MuseEngine::bench_decode_at`, capacity 131.072, chunk 128, token 200000, greedy, graph bật. Mỗi ca có một bước warmup tại pos rồi tính thời gian từ pos+1 đến pos+steps. KV khởi tạo trung tính, có đọc HBM thật. Ở 8K, thời gian trung bình giảm từ 96,75 xuống 40,61 ms/token. Với global FP16, 16 bước tại 8K tăng từ 10,43 lên 24,18 tok/s.

Các số llama.cpp có dấu * lấy từ [lần đo 26/12](results/llamacpp-q4_0-mi50.json). Hai mốc còn lại đo lại với binary báo build `de1146226`, 128 bước × 2 lượt. Do tốc độ đọc file trên ổ đĩa thấp, dùng bản GGUF tổng hợp trong RAM tạo từ header và bố trí tensor của file benchmark, Q4_0 scale 0,25, mã 8, norm bằng 1 và Q norm 3,87. Thử đổi riêng các mã Q4_0 sang ngẫu nhiên (seed 906), decode ngắn giảm từ 34,36 xuống 33,65 tok/s. Đây là so sánh tốc độ hai cấu hình, chưa thể tách hoàn toàn ảnh hưởng của kernel khỏi dữ liệu và định dạng lượng tử. llama-bench nạp KV qua prefill, dùng Q4_0 cho cả local và global, chọn ID ngẫu nhiên sau mỗi lần đồng bộ. MI dùng trọng số Meta thật và lấy mẫu greedy. Không dùng GGUF tổng hợp để đánh giá chất lượng văn bản.

## Review bản triển khai

- **Tiêu chuẩn mã nguồn.** Không thấy vi phạm ADR-0001. Đã gộp hai bảng ngưỡng thành một hàm trả về `AttentionSplits` và dùng chung kiểu này trong khóa graph. Giữ phép chia 32-bit vì tích lớn nhất là 1.048.576 × 512, có kiểm tra tĩnh khi biên dịch.
- **Đối chiếu yêu cầu.** Đã áp dụng cùng lịch cho `forward_chunk` khi M=1, kể cả lấy mẫu trên host và nhánh dự phòng DFlash. Các chunk nhiều token giữ lịch cũ. Trường `op_local_splits` và `op_global_splits` chỉ mô tả phép đo lẻ tại pos. JSON có thêm vị trí đầu/cuối của các bước tính thời gian. Trạng thái graph được kiểm tra sau vòng lặp và số launch phản ánh bước cuối.

### Kiểm tra kết quả sinh văn bản trong đợt 1

**Giữ lịch cũ làm mặc định.** `--adaptive-split-k` là tùy chọn thử nghiệm cho `muse-run` và `tools/chat.py`. Đổi thứ tự cộng FP32 trong softmax có thể làm thay đổi kết quả sau lượng tử hóa A8. Chỉ bật khi chấp nhận khả năng khác token. Không có kết luận về chất lượng trên văn bản tự nhiên từ các ca thử này.

- So sánh trước và sau với cùng prompt tổng hợp `[200000] + [101 + i % 1000 for i in range(n-1)]`, prefill đủ bằng chunk 128, capacity 16.384, 33 token greedy. Với n=2.193, cả Q4 và FP16 khớp 33/33. Với n=8.192, Q4 khớp 33/33 và tăng từ 10,32 lên 24,39 tok/s cho 32 bước decode. Prefill lần lượt 161,69 và 161,62 tok/s.
- Với n=512, Q4 lệch từ token thứ 4, FP16 từ token thứ 8. Để loại trừ khác biệt do chọn token trước đó, nạp cố định lần lượt các ID 282, 96, 617 sau prefill Q4. Logits khớp hoàn toàn tại các vị trí 511–513. Ở vị trí 514, hai logit của ID 82 và 220 lần lượt là 15,554 và 15,456 ở lịch cũ, 15,393 và 15,554 khi bật tùy chọn. ID đứng đầu đổi từ 82 sang 220, KL(lịch cũ ‖ lịch mới) bằng 0,0188 nat tại bước này.
- 48 ca FP16 trong `muse-attn` có sai số L2 tương đối tối đa 3,34×10⁻⁶ so với CPU. Trong `muse-kv-q4`, kiểm tra ở pos=8192 trên KV đã giải mã đạt 2,12×10⁻⁶ trở xuống, ghi Q4 khớp từng bit. Mức sai số nhỏ của một kernel không bảo đảm chuỗi greedy khớp qua 52 lớp.
- Đã kiểm tra HIP Graph bật/tắt cho greedy, top-k, capture lại qua 2.048 và prefix. DFlash block 8/16 khớp greedy trong ca kiểm thử gồm rollback qua SWA. Đây là các kiểm tra trong cùng cấu hình. DFlash xác minh theo block nhiều token nên không thể suy rộng thành cam kết khớp mọi prompt khi bật tùy chọn.
- Với chunk=1 tại 8K, probe đạt 24,21 tok/s. Ở pos=1.048.500, probe 8 bước, chunk 64 và 512 phần global đạt 2,68 tok/s với 18.654 MiB VRAM. Hai probe dùng KV trung tính.

## Thiết kế chia KV cho attention M=1

- Áp dụng cho decode trên GPU và phép đo tương ứng. Dùng split-K có sẵn cho cả 39 lớp SWA FP16 và 13 lớp global Q4 hoặc FP16. Tại 8K thử 32 phần local, 64 phần global. Tránh chia quá mức khi ngữ cảnh rất ngắn. Giữ khả năng chia tới 512 phần ở 1M. Chọn các ngưỡng ổn định để tránh capture HIP Graph mỗi token.
- Giữ lịch prefill nhiều token. Tính scratch theo giá trị lớn hơn giữa nhu cầu của cả chunk prefill và của một token decode. Kiểm tra cả chunk=1, ring quấn, biên 2048 và 1M. Tránh tràn số trong key_ranges.
- Dùng cùng quy tắc chọn splits khi chạy, lập khóa HIP Graph, báo số launch và profile. Đảm bảo đường greedy và lấy mẫu trên GPU không dùng graph cũ sau khi đổi ngưỡng. Giữ nguyên hành vi prefix và định dạng KV.
- Bổ sung test host cho ngưỡng, vùng nhớ và phủ đủ mỗi vị trí đúng một lần. Build HIP và chạy test. Đo pos=0, 512, 4096, 8192, 32768, 65536 trên cùng MI50. Mục tiêu ít nhất 2× tại 8K, không làm chậm đáng kể ở pos=0.
- Đối chiếu kết quả số với bản cũ trên KV khác 0, cả hai chế độ KV, gồm vùng quấn SWA. Kiểm tra greedy và DFlash. Thay đổi thứ tự cộng có thể ảnh hưởng logits. Ghi nhận sai lệch trước khi kết luận.

## Bằng chứng trước khi sửa

Đo ngày 27/12/2026 trên MI50 60 CU, Wave64, ROCm 7.14, giới hạn công suất 178 W. [Dữ liệu A/B và tổng hợp trace](results/mi50-decode-ab.json) lưu cả thử nghiệm không cải thiện. Các số dưới đây tách throughput đo bình thường khỏi tổng thời gian kernel trong trace.

### Vì sao decode 8K chậm

[Engine gốc](../src/engine.hpp) xử lý 32 Q head, 2 KV head, chiều head 128. Mỗi lớp SWA gộp 4 Q head vào một workgroup, chỉ có 8 workgroup để đọc 2.048 vị trí. Global Q4 gộp 8 Q head, ở pos=8192 có 5 phần KV nên chỉ có 20 workgroup. Mỗi workgroup chỉ chạy trên một CU. Đây là giới hạn số CU có thể nhận việc trong từng lần gọi. Các lớp phụ thuộc nhau nên không thể cộng số workgroup của 39 lớp để lấp đầy GPU.

Trong [FP16](../src/attention_kernels.hpp) và [Q4](../src/kv_q4_kernels.hpp), mỗi wave phụ trách một Q head. Dù nạp 16 khóa cùng lúc vào LDS, wave vẫn tuần tự tính từng score, cộng qua 6 bước shuffle rồi cập nhật max, tổng và vector đầu ra của online softmax. Giữa hai tile có đồng bộ cả block. Chia KV rút ngắn chuỗi phụ thuộc và cho GPU thêm việc chạy đồng thời.

| Trace ở 8K, ms/token | SWA | Global | Gộp các phần | Tổng attention | Tổng mọi kernel |
|---|---:|---:|---:|---:|---:|
| MI gốc, 1/5 phần | 49,53 | 14,74 | 0,06 | 64,33 | 96,72 |
| MI thử nghiệm, 32/64 phần | 3,40 | 3,32 | 0,94 | 7,65 | 40,51 |
| llama.cpp Q4_0 | 1,42 | 1,06 | 0,30 | 2,77 | 32,03 |

Tổng tính trước làm tròn. Dùng `rocprofv3 --kernel-trace -f csv`, lấy 16 bước decode sau warmup, chia theo `decode_step_epilogue` hoặc `softcap_f32`. Với llama.cpp phân lớp theo thứ tự 3 local, 1 global. Trace cho thấy `flash_attn_ext_vec<128,1,...>` chạy 480 workgroup (1×15×32), 128 luồng/block. Trong `ggml/src/ggml-cuda/fattn-vec.cuh`, nhánh HIP này phân nhiều khóa cho các nhóm lane và cập nhật softmax theo tile. `fattn-gcn-dec.cu` yêu cầu K Q8_0 và với D=128 yêu cầu 3 Q head/KV head. Model này có 16 và dùng K Q4_0.

Thử nghiệm cô lập chỉ đổi số phần trong bản build tạm, cùng capacity 131.072 và chunk 128, graph bật, reset trước từng ca. Đo 32 bước ở 8K với KV trung tính, không dùng profiler.

| Phần SWA | Phần global | ms/token | tok/s |
|---:|---:|---:|---:|
| 1 | 5 | 97,28 | 10,28 |
| 32 | 5 | 51,11 | 19,57 |
| 1 | 64 | 85,46 | 11,70 |
| 32 | 64 | 41,12 | 24,32 |
| 1 | 5, lặp lại | 96,52 | 10,36 |

Tắt graph ở cấu hình 32/64 đạt 24,78 tok/s. Tác động nhỏ hơn nhiều so với chia KV. Chênh giữa `projected_52_op_ms` và thời gian toàn bước cũng bao gồm sai số ngoại suy từ hai lớp và chi phí đo từng operation bằng HIP event. Không thể gán toàn bộ chênh này cho CPU hoặc launch.

### Vì sao bản gốc thua ở ngữ cảnh ngắn

Trong trace 32 bước đầu, MI dùng 27,89 ms/token cho các phép chiếu kể cả bước đầu LM head. llama.cpp dùng 24,87 ms cho `gcn_mmv` và `mul_mat_vec_q`. Riêng gate/up tốn 13,65 ms ở MI, trong khi kernel gộp gate/up với GLU ở llama.cpp tốn 11,87 ms. Hai bên gộp phép toán khác nhau nên đây là chi phí theo nhóm kernel.

- [GEMV grouped](../src/dispatch_gemm.hpp) gộp dot theo lane trong từng nhóm 256, rồi áp dụng offset với tổng A8 và scale. Gate/up thực hiện 26 nhóm, down thực hiện 78 nhóm. Trong `mmvq.cu`, `gcn_mmv` Q4_0 xử lý 4 hàng/block, 32 lane/hàng, mỗi lane tích lũy nhiều block Q4_0 rồi mới giảm tổng ngang. Chưa tách được riêng chi phí shuffle khỏi khác biệt lượng tử hóa và bố trí dữ liệu. Thử chỉ unroll vòng nhóm 2 lần làm giảm từ 28,51 xuống 28,25 tok/s, nên loại.
- [Norm gộp](../src/engine_kernels.hpp) chạy 104 lần, mỗi lần 256 luồng xử lý 6.656 phần tử, qua 3 cây reduction trong LDS rồi tính tổng A8 từng nhóm. Trace ghi 3,74 ms/token cho kernel này. Các kernel `rms_norm_f32` và `quantize_q8_1` của llama.cpp cộng lại khoảng 2,35 ms, phạm vi công việc không trùng hoàn toàn.
- `batched_a8_only` lượng tử hóa **đầu ra attention trước o_proj**. Hai stage SwiGLU đã gồm A8 trước down. Trace ghi 0,46 ms và 0,34 ms tương ứng. Gộp SwiGLU đơn thuần khó thu hồi phần lớn chênh lệch.

### Prefill

Đo `muse-run --serve` với KV Q4, capacity 16.384, reset trước mỗi yêu cầu, prompt 512 token, sinh một token. Trung bình hai lượt sau warmup đạt 310,01 / 339,08 / 370,11 / 385,83 tok/s với chunk 64 / 128 / 256 / 512. Cùng chunk 128, ở prompt 8.192 token chỉ còn 161,69 tok/s. Cả độ dài và chunk đều ảnh hưởng. Dữ liệu này chưa tách chi phí từng kernel prefill.

## Cách đo lại

Chạy từ gốc repo sau khi build theo [BUILD.md](BUILD.md). So sánh trên cùng GPU rảnh. Không chạy đồng thời hai phép đo dùng GPU.

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
ctest --test-dir build-native-hip --output-on-failure
build-native-hip/muse-attn
build-native-hip/muse-kv-q4
build-native-hip/muse-gemm --check-interleaved
for pos in 0 4096 8192 32768 65536; do
  build-native-hip/muse-run --model .local/glimmer-target.mi50 --capacity 131072 \
    --chunk 128 --kv-mode q4 --adaptive-split-k --probe-pos "$pos" --max-tokens 128
done
for test in --test-graph --test-dflash; do
  args=(--adaptive-split-k)
  if [ "$test" = --test-dflash ]; then args+=(--assistant .local/glimmer-assistant.mi50); fi
  build-native-hip/muse-run --model .local/glimmer-target.mi50 --capacity 8192 --chunk 128 \
    --ids 200000,40,104,324,10733,159276,1556,198 --max-tokens 24 "${args[@]}" "$test"
done
~~~

CLI `--probe-pos` hiện nhận tối đa 128 bước. Để đo nhiều vị trí trong cùng tiến trình, dùng trực tiếp hàm mà CLI gọi. Có thể biên dịch đoạn sau bằng `hipcc -Isrc --offload-arch=gfx906 -O3 -DNDEBUG -ffp-contract=off -std=gnu++20 bench.hip -o bench` cho bản mới. Để đo mặc định, bỏ đối số `true` cuối của constructor. Bỏ đối số này khi biên dịch ở mốc gốc.

~~~cpp
#include "engine.hpp"
int main() {
    muse::MuseEngine engine(".local/glimmer-target.mi50", 131072, 128, false,
                            muse::KvMode::GlobalQ4, true);
    for (int pos : {0, 4096, 8192, 32768, 65536, 65536, 32768, 8192, 4096, 0}) {
        engine.reset();
        engine.set_hip_graph(true);
        auto p = engine.bench_decode_at(pos, 200000, 128);
        std::cout << pos << ' ' << p.wall_mean_ms << ' ' << p.decode_tok_s << '\n';
    }
}
~~~

Lệnh cho GGUF tổng hợp cùng kiến trúc, thay `GGUF` bằng đường dẫn file Q4_0. Dùng cùng lệnh với `-d 8192 -n 16 -r 1` dưới rocprofv3 để xem trace.

~~~sh
../llama.cpp/build-rocm-7.14-gfx906/bin/llama-bench -m "$GGUF" -lm none -ngl 99 \
  -fa 1 -ctk q4_0 -ctv q4_0 -p 0 -n 128 -d 0,8192 -r 2 -o json
~~~

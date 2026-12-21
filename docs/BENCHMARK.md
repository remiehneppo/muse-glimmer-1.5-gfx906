# Quy trình A/B

## Tái lập

Lưu mỗi lần chạy ở results/Txx/run-id gồm manifest.json, lệnh, log, samples.jsonl và summary.md. Manifest ghi UTC, commit MI-Kernel và SHA đối chứng nếu có, SHA256 GGUF, compiler/flags, kernel Linux, amdgpu, ROCm, GPU, PCIe, ECC, power limit và nhiệt độ. Mỗi dòng mẫu ghi biến thể, seed, shape, context đầu, số token thực, elapsed_ms, peak VRAM, clock, power, temperature, lỗi và fallback. Không gộp phiên khác precision.

## Đo native

Dùng chính core tăng tốc và bộ đo của MI-Kernel với file ID cố định. Mốc đúng là hai chuẩn CPU T03. Đường M=1 KV FP16 T18 đã lượng tử activation, dùng để so lịch chạy. Mốc hiệu năng là bản native tốt nhất đã xác nhận trước từng phép thử. A/B cùng commit nền, stack và layout trừ yếu tố đang thay đổi. Không lấy bản tuần tự làm mốc tuyên bố thắng engine ngoài. Thiếu T01 không chặn đo hoặc phát hành native.

### Quy ước đếm token

- **ppP@D** xử lý P ID mới sau D vị trí đã commit. Đo từ ID trên device đến logits cuối sẵn sàng, gồm KV và LM head trên toàn bộ từ vựng cho vị trí cuối. Khi bỏ @D hiểu là D=0. Tách riêng chi phí tạo prefix.
- **tg128@D** đo 128 lượt forward M=1 trên dãy 128 ID đầu vào cố định sau khi đã điền D vị trí, không tính prefill. Mỗi lượt tính cả LM head, greedy GPU và trả ID về host. Ghi 128/thời gian wall-clock và báo thời gian device riêng. ID được chọn không thay đổi đầu vào của lượt kế tiếp trong phép đo này. Cần D+128 ≤ C. Với C cố định chỉ đủ ở D=C−128 thì ghi đúng depth đó.
- **Sinh thực** lấy ID đầu từ logits cuối của prompt. Để trả N ID cần N−1 lượt decode, dừng ngay khi chọn EOS/EOT hoặc đạt giới hạn. Báo số ID thực, kể cả ID dừng, và lý do dừng. Không ép CLI sinh 128 ID. Đo TTFT từ nhận prompt đến ID đầu, tách thời gian đến nội dung hiển thị nếu có reasoning.

Trace tại M=1,5,6,16,17,512 và phần dư. Ghi ms cho K03 activation, K19 KV, Gate/Up, Down, attention local/global, LM head, copy, thời gian host và khoảng trống. Không cộng hai lần vùng chạy chồng. Lấy timing quyết định khi profiler tắt.

## So sánh đầu cuối

So sánh đầu cuối trên prompt thật, cùng placement và flags. Cố định prompt IDs, seed 42, greedy, một sequence, KV cố định theo cấu hình đang xét (FP16 làm chuẩn) và offload toàn bộ. Warm-up 2 lần, sau đó ít nhất 5 cặp đổi thứ tự AB/BA luân phiên. Dùng ít nhất 20 cặp trong mỗi phiên khi báo p95 giữa các lượt. Phân biệt p95 giữa request với p95 độ trễ của từng bước decode. Báo median, min–max, p95 khi đủ mẫu và throttling. Tính median của tỷ số B/A theo cặp từng phiên, không gộp các depth. Nếu nhiễu cùng cỡ mức tăng, tăng số cặp và chưa kết luận. Nếu clock trôi, ổn định nhiệt và đo lại. Tách cold load khỏi inference.

- HIP event trên cùng stream cho device. Lặp 100 lần với working set lớn hơn L2 cho HBM. GB/s hữu ích = byte payload gốc / giây / 10⁹. Báo cả byte layout thực, copy tính đọc cộng ghi. Không gọi đó là counter HBM.
- Đồng hồ monotonic từ prompt đến token đầu cho TTFT. Đo riêng prefill và 128 bước decode sau khi điền context, không tính prefill vào decode. Reset KV giữa lần chạy. Khi context đầy, dùng prompt C−128 cho 128 bước. Mỗi lượt dùng một sequence.
- Với tối ưu throughput, chỉ bật B cho workload đã qua chất lượng, median tỷ số B/A ≥1,03 trong từng phiên của hai phiên độc lập và không gây lỗi bộ nhớ. Với tối ưu độ trễ, dùng median tỷ số thời gian B/A ≤0,97 trong từng phiên. Áp dụng ngưỡng cho chỉ số chính đã chọn trước, kiểm chỉ số còn lại theo T20/T21. Nếu fusion làm chậm toàn model, tắt fusion. Giữ số liệu âm.

## Ma trận đo

| K | N | Phép |
|---|---|---|
| 6656 | 8704 | QKVG, đo thêm 4096 và 256 riêng |
| 4096 | 6656 | Wo |
| 6656 | 39936 | FFN đôi, đo thêm 19968 riêng |
| 19968 | 6656 | Down |
| 6656 | 202048 | LM Head |

Chỉ mở rộng sau khi xác định nút thắt. Bắt đầu FFN M=1 rồi M=2,4,5,6,8,16,17,32,64,128,256,512. Workgroup 64/128/256, hàng/wave 1/2/4, load 4/8/16 B, unroll 1/2, pipeline 1/2 stage. KV tile 16/32/64, một tile 64 chiếm 32 KiB cho một KV head. Context 2,8,32,64,128,256,512,1024 Ki token. Ghi rõ OOM và ca bỏ qua. Tại T07 tính t_FFN=52·(t_gate+up + t_down) theo phép đo thực, cộng chi phí chuẩn bị activation đúng một lần mỗi input. Báo phần ngân sách còn lại ở 20 và 25 ms. T11–12 ghi số workgroup, g, S, byte partial và thời gian merge.

Mục tiêu thăm dò GEMV 400→650→800 GB/s, decode 40–50 tok/s ở 8K, pp512 từ cache rỗng 400–500 tok/s, thăm dò 600. Ngân sách này dùng để xác định nơi cần tối ưu. Báo baseline đo được kể cả khi thấp hơn mục tiêu. Với pp512, tính thời gian thiết bị từ ID trên GPU tới logits cuối sẵn sàng, bao gồm K03, KV và LM head cho vị trí cuối. Tách warm TTFT tới ID đầu tiên trả về host.

<a id="layout-ab"></a>

## T08 → T07 → T20a · So layout trên cùng FFN

T08 kiểm dữ liệu theo [K06](KERNEL_SPEC.md). T07 đo M=1. T20a đo M=16,64,65,512 cho Gate/Up và Down trên cùng ma trận thật đầy đủ. Dùng mẫu T03 để kiểm số học, không chờ loader đầy đủ. Cố định precision, clock, đầu vào, tile và phép reduction khi có thể. Nếu thay cả ánh xạ lane, báo kết quả của tổ hợp. Đo từng thay đổi theo thứ tự.

| Lượt | Thay đổi | Câu hỏi |
|---|---|---|
| A | Q4_K 144 B nguyên bản | Mốc đúng và thời gian từng shape là bao nhiêu? |
| B | Tách metadata, vẫn 144 B | Lợi ích đến từ đọc payload liên tục bao nhiêu? |
| C | B → 148 B, scale/min dạng byte | Bỏ unpack 6 bit có bù được 4 B tăng thêm? |
| D | Giữ layout tốt nhất, thử ghép cặp hàng rồi Gate/Up | Chia sẻ activation có bù chi phí reduce và thanh ghi? |
| E | So 160/192 B với cùng cách ghép như C | Gộp hệ số đáng bao nhiêu thời gian và sai số? |

- Tách thời gian pack một lần khỏi đường chạy. Báo byte logic, byte thực gồm padding, ms từng shape, VGPR, LDS, spill, wait và số lần nạp lại metadata nếu đo được. So INT32, hiệu chỉnh min và sai số FP32 trên cùng mã. Nếu 160 B tràn hoặc sai số vượt ngưỡng dừng nhánh đó, giữ log. E chỉ thăm dò.
- Đối chiếu ngân sách [pp512](RESEARCH.md#pp512) với tổng thời gian ba phép chiếu FFN nhân 52. Đo thêm toàn FFN tại T14/T20b. Đối với M=1, dùng ngân sách 20/25 ms mỗi token. Không biến tỷ số microbench thành cam kết đầu cuối.
- Chỉ chuyển ứng viên 144/148 B sang T14/T16 khi đúng cả hai đường, có lợi vượt nhiễu trên ít nhất một đường và đáp ứng ngân sách đường còn lại. Khi chưa phân thắng bại, dùng bản gốc. Chọn trên tập tuning theo ngưỡng T20/T21 sau khi đo toàn model, gồm chi phí load, VRAM và 128K. T22 chỉ xác nhận cấu hình đã khóa. Đo A/B bằng hai lượt nạp độc lập.
- Sau khi cố định weight, đổi riêng layout K03, sau đó thử ghép SwiGLU với K03. Cuối cùng so GEMV lặp, chia sẻ weight qua 2/4/8 cột và GEMM ở M=2,4,8,16 trên prompt U+M và append. Chỉ giữ nhánh thắng khi đo lại TTFT. Không quét tích Descartes của mọi cấu hình.

<a id="schedule-ab"></a>

## Lịch lệnh, persistent kernel và prefix cache

Giữ nguyên [precision đã duyệt](adr/0002-q4k-w4a8.md), GGUF, token, layout, kernel attention và quy tắc làm tròn. Chỉ thay một yếu tố mỗi cặp. T07/T20a kiểm byte K03, dot INT32, hiệu chỉnh min và đầu ra Y của phép chiếu trên cùng input T03 trước khi đo kernel. T18/T20b kiểm thêm logits và ID trước khi đo toàn engine. Nếu thay đổi kết quả, khoanh lỗi bằng hai chuẩn CPU. Không đổi precision giữa A và B để bù chi phí.

| Phép đo | Đối chứng và biến thể | Bằng chứng cần lưu |
|---|---|---|
| T07/T20a · Lịch lệnh | Giữ tile, đổi từ tải tuần tự sang nạp trước một bước. Đo Gate/Up và Down tại M=1 ở T07 và M=64,65,512 ở T20a. | Disassembly quanh load, s_waitcnt vmcnt/lgkmcnt và dot4, VGPR, LDS, spill, occupancy nếu có, ms/shape. Đếm lệnh chờ không cho biết số chu kỳ bị chặn. |
| T26 · Persistent FFN | So số workgroup theo tile với grid cố định xử lý nhiều tile. Khi thử giảm launch, so riêng với eager và HIP Graph khả dụng. | Số nhóm, tile/nhóm, đuôi, số launch, thời gian device và khoảng trống host. Kiểm lại tg128@8192 hoặc warm TTFT theo workload qua hai phiên. |
| T27 · Prefix | So cùng chuỗi yêu cầu từ rỗng, nối tiếp, rẽ nhánh có mốc và miss. Thử P=8192/32768 và suffix 0/128/512. Đo cả khi nhánh trước ghi quá R token. | Thời gian tạo mốc, kiểm ID, phục hồi, TTFT hit/miss, số token thực chạy, peak VRAM và độ trễ toàn phiên. Không cộng token tái sử dụng vào pp/s. |

T27 so với prefill mới có cùng ranh giới chunk tại P để kiểm byte KV và logits, sau đó đối chiếu thêm lịch chunk mặc định theo ngưỡng số học. Với hit rỗng kiểm không có forward mới. Đo tổng chi phí cả chuỗi kể cả lần tạo mốc và các lần miss. Số hit hòa vốn ước tính bằng chi phí tạo mốc thêm chia cho phần TTFT tiết kiệm mỗi hit, làm tròn lên nếu cả hai dương. Không bật nếu tổng thời gian phiên không giảm. Chạy lại tiêu chí chất lượng và ổn định T22 cho mọi biến thể được giữ.

## Numerical

So CPU trên cùng activation đã làm tròn trước khi so chất lượng end-to-end. Đảo repack 144/148 B, INT32 và ID fixture yêu cầu khớp tuyệt đối. Với 160/192 B so hệ số đã gộp theo đúng precision và so Y với mốc 144 B. Với float dùng |B−A| ≤ atol + rtol·|A|. Ngưỡng ban đầu (atol,rtol) cho FP32 elementwise (1e−5,1e−5), reduction (1e−4,1e−4), FP16 (2e−3,5e−3). Với dot triệt tiêu báo thêm sai số chia tổng trị tuyệt đối tích. Chặn NaN, Inf và sai biên. Điều tra sai lệch trước khi sửa ngưỡng, lưu lý do.

Tách tuning và holdout theo tài liệu nguồn từ T03, tránh hai đoạn trùng nhau ở hai tập. Ghim hash và ID cho tiếng Việt, Anh, code và truy xuất chuỗi đánh dấu ở đầu/giữa/cuối. Tập nghiệm thu có ≥4096 vị trí dự đoán hợp lệ. Yêu cầu cosine logits trung bình theo vị trí ≥0,999, top-1 agreement ≥99%, PPL(B)/PPL(A)−1 ≤1%, retrieval không giảm ở từng nhóm. Đây là ngưỡng đề xuất cho W4A8 và KV Q8, nghiệm thu từng thay đổi riêng. Báo top-5 overlap và vị trí greedy lệch đầu tiên. Chạy 20 request sau warm-up, theo dõi allocation sống, guard buffer và VRAM sau reset để phát hiện tăng liên tục.

Với chuỗi ID x[0..L−1], so logits sau scale/softcap hàng i với đích x[i+1] ở 0 ≤ i < L−1. Giữ cặp qua biên chunk, không nối hai prompt, loại padding và hàng cuối thiếu đích. Dùng cùng mask đích, yêu cầu đủ hàng LM head khi chấm điểm. Tính NLL bằng logsumexp ổn định, cộng trên mọi vị trí hợp lệ trước khi lấy trung bình. Báo cosine trung bình và phân vị thấp theo vị trí, top-1 theo tổng số vị trí, PPL từ exp(mean NLL). Stream các hàng cần thiết để tránh giữ cả ma trận logits. Kiểm near-tie, EOG và lệch theo depth. Retrieval dùng cùng chuỗi đánh dấu và vị trí, báo số ca đúng/tổng theo từng nhóm. Nếu cả hai cùng thất bại, chưa xác nhận khả năng truy xuất. Khi nghiệm thu decode, báo cả TTFT, pp512, p95, điện năng/token nếu có sensor và peak VRAM. Nếu giảm chỉ số khác, giữ opt-in cho đến khi đánh giá trade-off.

### Tránh dùng cùng sai số làm chuẩn

| So sánh | Cố định | Phát hiện |
|---|---|---|
| CPU mô phỏng ↔ GPU cùng precision | Byte K03, dtype KV, thứ tự nhân scale và mask | Sai unpack, min, dấu, stride, RoPE, ring và reduction |
| CPU dequant FP32 ↔ W4A8 P1 | Cùng GGUF, KV FP16, vị trí, token và mask. Chuẩn dequant giữ activation FP32 | Mất chất lượng do lượng tử activation |
| P1 M=1 ↔ P1 tiled | Cùng K03 và KV | Sai chia chunk, thứ tự đọc ghi và phần dư |
| P1 ↔ QG, QG ↔ Q, P1 ↔ Q | Cùng lịch, chỉ đổi KV | Tách tác động từng loại layer và kiểm tổng |
| Cấu hình phát hành ↔ CPU dequant FP32 | Cùng tập teacher forcing đã ghim | Sai số tích lũy của activation và KV |

T03 chuẩn bị công cụ NumPy theo lớp và fixture ngắn cho phát triển. T22 dùng công cụ này chấm toàn holdout sau khi khóa cấu hình, gồm ít nhất một prompt vượt 2048. Chia W theo hàng, giữ activation của lớp đang tính, attention theo tile và stream LM head. Không chạy lại 52 lớp từ đầu cho từng vị trí. Lưu hash đầu vào, logits chuẩn theo shard hoặc tính và so trong cùng lượt, tách dữ liệu tuning khỏi holdout. Không giữ toàn bộ weights đã giải mã. T18 kiểm fixture ngắn trước khi mở T20b. Áp dụng ngưỡng chất lượng ở T22 trên cả đường kết hợp. Nếu W4A8 lệch dù GPU khớp mô phỏng, khoanh theo projection bằng activation thật, thử W4A16 dot2 có chọn lọc rồi đo lại. Không nới ngưỡng để hợp thức hóa kết quả.

Ở 32K/128K so QG và Q với P1 trên cùng prefix thực và marker, tách khỏi kiểm FP32 ngắn. Ghi trước các vị trí chấm và số mẫu ở từng depth. Nếu chưa có tham chiếu FP32 dài, chỉ kết luận phần thay đổi KV ở depth đó. Chỉ dùng prefix dựng sẵn cho microbench, không dùng để báo chất lượng hoặc TTFT toàn prompt.

## Chiến dịch chính T20 và T21

**Chọn theo thời gian người dùng chờ và bộ nhớ.** Dùng cùng file, engine, placement, prefix, lấy logits cuối và cùng giới hạn context. Tách từng thay đổi. So precision là phép thử riêng có kiểm chất lượng, không gộp với A/B kernel. Kiểm tên cờ qua --help của từng SHA.

| Mã | K và V | Attention | Vai trò |
|---|---|---|---|
| P1 | FP16 | Online native | Chuẩn cùng lịch |
| QG | FP16 local, Q8_0 global | Online native, đọc theo tile | Giảm phần tăng theo C |
| Q | Q8_0 | Online native, đọc theo tile | Đo thêm lợi ích nén local |

T20 kiểm P1 tuần tự và tiled. T21 kiểm P1/QG/Q cả M=1 và tiled. Chỉ dùng M=1 cho đoạn ngắn và decode sau prefix tiled tại depth dài. Giữ nguyên ID, depth, microbatch và thứ tự mask khi so dtype. Tách lỗi K/V bằng fixture CPU nếu cần. Không áp dụng cờ FA hay rotation của engine ngoài.

### T20 · Tối ưu prefill

1. **Tách thời gian.** Cold start từ khởi động đến sẵn sàng gồm mở file, mmap, upload, repack và khởi tạo. Ghi lần đầu, lần có page cache và mọi page fault hoãn sang request đầu. Warm TTFT từ nhận prompt đến token đầu, tách tokenize, prefill đồng bộ, logits và sampler. Đo thêm cold TTFT trực tiếp từ khởi động tới token đầu. Không trừ chi phí bị hoãn. Tái sử dụng weights giữa request, reset KV cho mỗi prompt độc lập.
2. **Đo ngắn rồi dài.** Đo pp512, pp2048, pp8192 từ rỗng và pp512 sau prefix 8192/32768. Đo TTFT thật cho prompt Việt, Anh, code với số token đã ghi. Đo append 128 và 512 khi tái sử dụng prefix hợp lệ, ghi số token dùng lại và thời gian tạo prefix riêng. Không lẫn pp512@8192 với prefill toàn bộ 8704 token. Tăng tới 128K theo ngân sách sau khi có đường cong thời gian.
3. **Tuning.** Trên ứng viên tốt nhất mỗi precision, quét microbatch U 64/128/256/512 ở pp2048 với Umax=512. Chỉ thử 1024 trong lượt riêng có Umax=1024, đo lại U=512 làm đối chứng với cùng R. Xác nhận hai cấu hình tốt nhất ở pp8192 và append. Giữ Umax đủ lớn và R cố định khi quét U thực. So P1/QG/Q tại cùng U trước, sau đó báo thêm kết quả tối ưu riêng. Ghi scratch theo chunk và peak mới mỗi lần. Chỉ quét tile khi trace chỉ ra chi phí GEMM. Dùng M=5/6,16/17,32/33,48/49,64/65 ở microbench và thử prompt U+phần dư phù hợp. Kiểm mask tại 2047/2048/2049, R−1/R/R+1, 2R, chunk cắt biên và token cuối.
4. **Phân rã.** Báo ms cho FFN, QKV/G, Wo, lượng tử activation K03, attention local/global, RoPE, ghi/đọc Q8_0, convert, copy và khoảng trống host. Kiểm số lần quantize lại cùng activation, tỷ lệ tile rỗng, VGPR/spill, LDS và occupancy nếu công cụ cho phép. Thử tái sử dụng activation đã quantize giữa các projection có cùng input, layout, scale, padding và lifetime nếu trace chứng minh trùng. Không dùng lại sau norm hoặc SiLU.
5. **Chọn.** Đề xuất ngưỡng cho prefill là giảm warm TTFT ít nhất 3% theo cặp ở workload đã chọn trong hai phiên, chất lượng đạt và tg128@8192 không giảm quá 3%. Báo riêng pp/s, p95 và cold TTFT. Với repack, tính số request hòa vốn bằng phần tăng thời gian load chia cho thời gian tiết kiệm mỗi request, làm tròn lên khi cả hai dương. Nếu không tiết kiệm mỗi request thì không có điểm hòa vốn từ tốc độ.

### T21 · Q8 theo độ dài

- So P1/QG/Q tại depth 8192, 32768, 131072 bằng tg128 trên ID cố định, cấp dư 128 vị trí. Nếu C là capacity tuyệt đối thì dùng depth C−128 và ghi nhãn. Báo kích thước cache dự toán theo cell thực, cache đo được, peak tổng, scratch chuyển đổi, TTFT, tg128, ms/token và p95. So thêm với cấu hình FP16 native tốt nhất để chọn mặc định.
- Đối chiếu từng ứng viên với P1 và chuẩn chất lượng chung. Đo teacher forcing trên cùng IDs, gồm đoạn gần rollover và ở cuối prefix dài. Đo retrieval theo vị trí, kiểm reset, lặp 20 request và thử prompt có phần dư. So logits sau attention và sau softcap nếu cần khoanh lỗi. Chạy 512K/1M khi đủ tài nguyên, không ngoại suy từ 8K.
- **Tốc độ** chỉ được công nhận khi tg128 tăng ≥3% theo cặp qua hai phiên, warm TTFT không tăng quá 3% và đạt chất lượng. **Tiết kiệm bộ nhớ** được ghi nhận khi peak VRAM thực giảm hoặc mở được context trước đó OOM, chất lượng đạt. Nếu tốc độ giảm thì ghi mức đánh đổi, chỉ dùng tùy chọn tiết kiệm. Nếu P1 OOM, chỉ kết luận chất lượng KV khi có tham chiếu CPU giữ KV FP16, cùng số học projection, prefix, vị trí và mask. CPU mô phỏng Q8 chỉ kiểm triển khai. Khi thiếu mốc FP16, ghi khả năng chạy, peak và chất lượng chưa xác nhận. Không báo speedup hoặc duyệt cấu hình ở depth đó.
- Chọn theo workload trên tập tuning trước T22. So thời gian hoàn tất request thật ở cùng số ID sinh khi có thể, báo riêng lượt dừng sớm. Ước lượng sơ bộ cho N token là TTFT + (N−1)/tg, kiểm bằng đồng hồ thực vì tốc độ thay đổi theo depth. Tách request đầu, request lặp và lượt hội thoại nối tiếp.

<a id="release"></a>

## T22 · Xác nhận độc lập

1. Kết thúc tuning sau T20b/T21. Lưu manifest khóa commit, stack, workload, mốc so, layout từng vai trò, precision từng projection, KV theo depth, tham số dispatch, tập ID và ngưỡng đã định. So layout gốc và ứng viên với cùng activation/KV. Kiểm đường quay lại P1. Đăng ký riêng từng ứng viên tốc độ và tiết kiệm bộ nhớ.
2. Mở holdout cho gói đã khóa. Đo hai phiên độc lập cùng cấu hình, báo cả hai. So P1 với chuẩn dequant FP32, mỗi chế độ được giữ với P1 và với chuẩn dequant trên tập ngắn. KV Q8 phải đạt cả kiểm riêng và kiểm kết hợp. Với depth dài, ghi phạm vi tham chiếu thực tế.
3. Nếu P1 không đạt, dừng phát hành. Nếu chế độ tùy chọn không đạt, loại chế độ đó, giữ P1 đã qua kiểm. Không xếp hạng hay điều chỉnh theo holdout. Sau khi thay đổi theo kết quả đã xem, quay lại tuning và dùng tập xác nhận độc lập chưa mở cho lần nghiệm thu mới. T25–T27 tuân theo cùng quy tắc khi đưa vào bản phát hành.

## Kiểm chứng độc lập tại T18 và T22

1. Build từ checkout sạch, tắt mạng, chỉ cấp toolchain, HIP, thư viện hệ thống, dữ liệu đã ghim và phụ thuộc frontend/fixture riêng. Không mount checkout hay cài gói llama.cpp, GGML, Furnace, hipBLAS hoặc rocBLAS cho core. Không tải phụ thuộc trong bước configure.
2. Lưu compile commands, link map, danh sách source và dependency động trực tiếp/gián tiếp. Kiểm cả mã vendored và thư viện tĩnh. Kiểm tiến trình con, file mở và thư viện nạp lúc chạy để phát hiện gọi engine ngoài qua CLI hoặc plugin.
3. Tạo lại fixture CPU độc lập. Chạy core từ IDs khi thiếu frontend, sau đó CLI text với tokenizer offline. So cùng ID, logits và dừng. Thử sai model, hash, card, capacity, lỗi HIP và reset. T22 lặp lại từ gói phân phối ở thư mục mới với prefill tiled P1 và mọi chế độ QG/Q đã chọn. T21 vẫn phải ghi kết quả kể cả khi cả hai bị loại.
4. Gate thất bại nếu đường bắt buộc cần bất kỳ thành phần nào của engine đối chứng. Chỉ kiểm binary động không đủ chứng minh độc lập.

## Phụ lục T01 · Chỉ dành cho binary ngoài

- **U** là [llama.cpp 6a72ead8](https://github.com/ggml-org/llama.cpp/tree/6a72ead8115d17ffe8d37bd32d49cd1135548f96). **F0/F1** là [Furnace 6546e4ab](https://github.com/sixvolts/llamacpp-gfx906-furnace/tree/6546e4ab6cf7008c043344dcbae5a47a4f4be74e) với GGML_CUDA_REPACK=0/1, bỏ các override theo dtype và GGML_CUDA_NO_KQ_NC, process mới mỗi lần. Xác nhận dispatch, số byte repack và fusion thực tế. So U với F để định vị hiệu năng, F0 với F1 để đo cả gói thay đổi do repack. Chỉ quy cho một tối ưu khi cùng SHA nền và chỉ đổi một yếu tố.
- Khi so stack, cố định engine và flags tương đương. Khi so engine, cố định stack. A là cấu hình tốt nhất đã qua kiểm đúng, B là biến thể trên cùng nền. Nếu có U, báo khoảng cách riêng. Không thay baseline sau khi xem holdout.
- [Loader U](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/llama-model.cpp#L1985-L1987) mặc định đặt input ở CPU. Phân biệt offload 52 block + output + KV với toàn bộ weights trên GPU. Thử override token_embd.weight bằng -ot với tên buffer GPU thực tế nếu hỗ trợ, kiểm placement và copy. Báo kết quả mặc định và toàn GPU tách riêng. Thiếu log placement thì chưa đạt mục tiêu residency.

### Đo ngoài

Ví dụ cho U từ checkout sạch, mỗi stack dùng build dir riêng. Chốt FA sau thử on/off, kiểm lại --help cho fork. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/tools/llama-bench/README.md) dùng depth 0 mặc định.

```sh
cmake -S . -B build-mi50 -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DGGML_HIP_GRAPHS=OFF
cmake --build build-mi50 --target llama-bench llama-cli test-backend-ops
build-mi50/bin/llama-bench -m "$MODEL" -ngl 99 -ctk f16 -ctv f16 -fa off -ub 512 -p 512 -n 128 -d 0,8192 -r 5 -o jsonl
```


| Mã | -fa | -ctk | -ctv | Vai trò |
|---|---|---|---|---|
| P0 | off | f16 | f16 | Chi phí FA so với đường thường |
| P1 | on | f16 | f16 | Đối chứng trực tiếp của Q8 |
| Q | on | q8_0 | q8_0 | Ứng viên chính, K và V toàn bộ layer |

Chạy P0/P1/Q ở U, F0, F1 cho pp512 và tg128@8192 khi cần so sánh ngoài. Không dùng Q với FA off. Nếu FA không khả dụng, ghi BLOCKED cho Q trên stack đó, tiếp tục tối ưu prefill FP16. Nếu chỉ Q gây lệch, thử K-only và V-only cùng FA, thêm q8_0-f16 và f16-q8_0 vào GGML_CUDA_FA_QUANTS nếu cần và chạy lại P1/Q cùng build. Xác minh kernel thực để phân biệt hiệu ứng dtype với fallback.

Ví dụ khảo sát P1 và Q sau khi xác nhận HIP và placement. Chạy từ checkout U, thay binary khi thử F0/F1. Cố định -b 2048, không khóa RAM. Không dùng kết quả vòng lặp này thay cho các cặp AB/BA.

```sh
for kv in f16 q8_0; do
  build-mi50/bin/llama-bench -m "$MODEL" -ngl 99 -fa on -ctk "$kv" -ctv "$kv" \
    -b 2048 -ub 512 -p 512 -n 128 -d 0,8192 -r 5 -o jsonl
done
```

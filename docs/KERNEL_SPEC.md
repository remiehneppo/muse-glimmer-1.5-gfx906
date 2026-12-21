# Hợp đồng K01–K21

Dùng [graph và công thức chuẩn](RESEARCH.md) cùng [ngưỡng nghiệm thu](BENCHMARK.md). Core HIP tự thực hiện K01–K19 trừ repack K06 tùy chọn. K20–21 ngoài bản text. Xem [kế hoạch](IMPLEMENTATION_PLAN.md). Mỗi mục dưới liên kết ticket có phụ thuộc và tiêu chí test. Mặc định prototype nhận con trỏ device, kích thước, stride byte và HIP stream do host sở hữu. X[M,K], W[N,K], Y[M,N] liên tục theo chiều cuối. W là Q4_K, residual và output chuẩn FP32, KV FP16 hoặc Q8_0, INT8 theo nhóm chỉ là input tạm. Không ghi đè residual còn sống. Dùng load 16 B khi căn chỉnh và đủ dữ liệu, nếu không dùng load hẹp. Shape ngoài phạm vi bị từ chối trước khi ghi theo [kiến trúc](ARCHITECTURE.md).

## Quy tắc chung

- Các phép đọc weight ở K02, K04–K08, K12–K15 và K17 dùng layout Q4_K đã ghim bằng phép toán native. Block 256 có hai half d,dmin, 12 B metadata và 128 B nibble. Với j<4 lấy scale và min từ 6 bit thấp của byte j và j+4. Với j≥4 dùng nibble thấp/cao của byte j+4 làm 4 bit thấp, ghép 2 bit cao từ byte j−4 và j tương ứng. Cặp nhóm chẵn/lẻ dùng nibble thấp/cao của cùng 32 byte.
- Chỉ ở T01, đối chiếu hai quy tắc của engine ngoài theo [vecdotq.cuh](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/vecdotq.cuh#L516-L567). Gọi q là nibble 0..15, a là mã INT8 có dấu, dx là scale Q8 đã lưu, sx là tổng đã lưu. Đóng góp nhóm = d·scale·dx·dot(q,a) − dmin·min·S. MMVQ tính S = dx·sum(a) bằng dot với byte 1. Đường MMQ DS4 dùng S = sx. Chênh lệch do half(d_raw·sum(a)) có thể khác half(d_raw)·sum(a). Ví dụ d_raw=0,1 và sum=3 cho 0,300048828125 và 0,2999267578125. So theo đúng đường và thứ tự tích lũy FP32. Đối chiếu riêng với FP32 dequant để đánh giá mất mát do activation.
- K10, K11, K18 theo Flash-Decoding. Mỗi tile trả m=max(score), l=Σexp(score−m), o=Σexp(score−m)V. Gộp theo M=max(m), nhân cả l,o từng phần với exp(m−M) rồi cộng và chia o/l. Bỏ tile mask hết. Không cấp phát ma trận C×C.
- K17 bắt đầu với 64 hàng × 64 token, BK=128. Nếu còn nghẽn, thử BM,BN=32/64/128, BK=32/64/128/256. Chia tile theo nhóm 32, giữ metadata block gốc khi BK<256. K18 dùng cùng tile KV như decode và mask causal. Loại cấu hình vượt LDS trước compile.
- SGPR giữ stride và địa chỉ chung, VGPR giữ accumulator, LDS chỉ chia sẻ tile hoặc reduction liên wave. So với phiên bản không fuse trước khi chọn. K20–21 điều phối kernel đã có, chưa cần ISA riêng.

## Đặc tả và test theo phép toán

### Kiểm kê môi trường

Áp dụng [ma trận HIP, thư viện và backend](ROCM_MI50.md). Bằng chứng compiler chưa thay thế được dispatch trên MI50.

**Kiểm chứng** — Tách compile/link khỏi launch. Xác nhận MI50, code object gfx906, cộng đúng 65537 phần tử và ghi ma trận từng stack. [T00](tickets/T00-environment.md)

### K01 HBM và ISA

Đọc tuần tự buffer 1 GiB bằng vector 16 B, checksum từng nhóm. Đo riêng copy, launch rỗng, chuỗi dot2 và dot4 độc lập. Kiểm tra llvm-objdump.

**Kiểm chứng** — Checksum khớp CPU, xác nhận instruction thực, báo GB/s đọc và latency launch. [T02](tickets/T02-bandwidth.md)

### K02 Giải mã Q4_K

144 B → 256 FP32. Tách d,dmin, tám cặp scale/min và nibble theo layout trên đĩa. Mỗi wave đọc một block, giữ trong VGPR.

**Kiểm chứng** — So giải mã CPU T03 trên block thật, scale 0/63 và nibble 0/15. [T04](tickets/T04-q4k.md)

### K03 Lượng tử activation

Mỗi nhóm 32 số FP32 hữu hạn có d_raw=max(abs(x))/127. Với max bằng 0 trả toàn zero. Ngược lại q=clamp(roundf(x/d_raw),−127,127), tie xa 0. Lưu 32 mã INT8, dx=half(d_raw) và sum(q) INT16 chính xác (trị tuyệt đối ≤4064), tổng 36 B. Với nhóm khác zero, báo lỗi nếu d_raw hoặc dx không hữu hạn hay ≤0. Dùng half round-to-nearest-even, kiểm subnormal, overflow và hai nửa Wave64 có max khác nhau. Layout nội bộ này khác Q8_1 chứa tổng đã nhân scale.

**Kiểm chứng** — So byte với reference cùng quy tắc làm tròn và ép half, thử ±max, zero và điểm nửa bước. [T05](tickets/T05-q8.md)

### K04 Dot W4A8

GEMV và GEMM cùng dùng S=float(dx)·sum(q_activation) trong công thức trên. Không đọc tổng INT16 như half. Một wave xử lý 256 cặp, mỗi lane unpack bốn nibble bằng mask và shift. Dùng v_dot4_i32_i8. Tám lane cho một nhóm 32, reduce INT32 rồi áp dụng hiệu chỉnh min đúng một lần. Mỗi nhóm dùng dx riêng. Không cộng số nguyên qua biên nhóm.

**Kiểm chứng** — INT32 khớp và FP32 qua ngưỡng native, gồm số âm và triệt tiêu. [T06](tickets/T06-dot.md)

### K05 GEMV Wave64

W[N,K] × x[K] → y[N]. Chia hàng cho wave, duyệt K/256 block, DPP reduction và tích lũy FP32. Thử 1,2,4 hàng/wave. Kiểm cả các lane 15/16 và 31/32 khi gộp kết quả, không giả định DPP nội hàng đã reduce đủ Wave64. Thử biến thể [reduce cuối hàng](RESEARCH.md) sau khi có mốc đúng.

**Kiểm chứng** — Kiểm toàn bộ shape, biên alignment, báo sai số, GB/s, spill và ngân sách 52 FFN. [T07](tickets/T07-gemv.md)

### K06 Repack

Kiểm padding [theo K](RESEARCH.md). Thử tách plane metadata 16 B và payload 128 B theo block, xen kẽ hàng Gate/Up. Thử mở rộng scale 6 bit riêng. Dùng vector load căn 16 B.

**Kiểm chứng** — Đảo layout khớp byte, so kết quả GEMV/GEMM, peak VRAM và thời gian load. [T08](tickets/T08-repack.md)

### K07 Embedding và norm

Gather hàng 3744 B, giải mã rồi RMS không scale. Với residual dùng một nhóm 256 thread cho 6656 phần tử, reduce FP32 qua LDS, post norm rồi cộng và pre norm.

**Kiểm chứng** — Đối chiếu riêng từng đầu ra, zero và vector cực nhỏ với cả hai epsilon. [T09](tickets/T09-norm.md)

### K08 và K09 Chuẩn bị attention

Q,K,V,G dùng bốn con trỏ riêng, cùng input 6656, tổng đầu ra 8704. Một wave/head xử lý hai phần tử/lane. Norm Q/K, local xoay cặp kề theo bảng sin/cos FP32 dùng chung. Global bỏ RoPE. Ghi K,V trực tiếp theo [ring và mask](ARCHITECTURE.md).

**Kiểm chứng** — So Q,K,V,G và slot cache tại 0,2047,2048 cho block 0 và 3. Kiểm scale chỉ áp dụng một lần và RoPE local tại 131071,1048575 bằng mẫu rời. [T10](tickets/T10-qkvg.md)

### K10 Local GQA

Dùng chung phép tích lũy FP32 với K11. Ghi trước chunk, đọc tối đa hai dải theo R, chỉ xét 2048 key hợp lệ gần nhất mỗi query. Mốc đầu FP16 trực tiếp không chia đoạn. Đo thêm g=2,S=4 và g=4,S=8 khi đã có merge, tính cả chi phí merge.

**Kiểm chứng** — Khớp attention CPU ở 2047,2048,2049,4097. Thử R−1,R,R+1,2R, chunk cắt biên và mask chặn slot cũ hoặc tương lai. [T11](tickets/T11-local.md)

### K11 Global GQA

Dùng cùng attention trên vùng liên tục từ đầu đến query. Với M=1 đo trực tiếp và chia S đoạn không rỗng. So đoạn 2048 với cách chia theo số nhóm của K10. Chỉ ghi partial m,l,o FP32 và merge khi S>1. Giữ causal mask, bỏ tile rỗng và tái sử dụng scratch giữa các layer.

**Kiểm chứng** — So với softmax toàn dãy ở 1,2049,8193 token và score lớn. So direct và split, báo scratch, số nhóm và latency gồm merge. [T12](tickets/T12-global.md)

### K12 Attention output

Ghép 32×128, nhân sigmoid(G) bằng expf và reciprocal (v_exp_f32 là exp2, cần hệ số log2(e)) trước GEMV 4096 → 6656. Thử fuse vào bước chuẩn bị Q8.

**Kiểm chứng** — So gate và output tại G=0,±80 và mẫu thật, đo chi phí fusion. [T13](tickets/T13-gate.md)

### K13 và K14 SwiGLU

Cùng x[6656] tính hai hàng tương ứng Gate/Up, SiLU(g)·u → z[19968]. Quantize theo nhóm 32 rồi GEMV Down → 6656.

**Kiểm chứng** — Đo riêng Gate/Up và Down, kiểm tra SiLU ở giá trị âm lớn và báo VGPR so với chạy rời. [T14](tickets/T14-ffn.md)

### K15 và K16 LM Head

RMS cuối, GEMV 6656 → 202048, scale rồi tanh. Reduce argmax theo wave rồi toàn GPU, ưu tiên ID nhỏ khi hòa. Bản đầu chỉ sinh greedy. Cho phép lấy logits để kiểm thử.

**Kiểm chứng** — So logits, ID tại tie và softcap bão hòa. Đo latency GPU và chi phí trả ID. [T17](tickets/T17-sampling.md)

### K17 và K18 Prefill

GEMM tiled Q4_K×INT8 theo K03 với dot4 và hiệu chỉnh min, tích lũy FP32. Chỉ mở đường dot2 FP16 khi cần kiểm chất lượng theo T18. K18 dùng cùng phép tích lũy với K10/K11, song song theo query. K09 ghi trước M vị trí theo [R](ARCHITECTURE.md). Giới hạn đọc riêng từng query, kể cả khi M cắt qua biên R. T20 chốt FP16 trước khi T21 đo QG và Q.

**Kiểm chứng** — T20a kiểm K17 trên FFN. T20b so pp512/2048/8192, cold và warm TTFT, append, tg128 và peak. Kiểm M=1,5,6,16,17,32,33,48,49,64,65,512, biên W và R, phần dư và token cuối. [T20](tickets/T20-prefill.md)

### K19 KV dài

Cache Q8_0 gồm các block 34 B, một scale FP16 và 32 mã INT8, không có tổng. Dùng cùng quy tắc max, roundf và zero của K03. Lưu K sau norm và RoPE local, V sau projection. Đọc giá trị float(scale)·code, không xoay Hadamard. So CPU trên chính dữ liệu đã lượng tử, rồi so P1/QG/Q theo [benchmark](BENCHMARK.md). Kiểm stride 34 B, biên nhóm 31/32 và ring. Không dùng load căn 16 B cho mọi block. Thử QG trước Q. Không yêu cầu kernel FA của công cụ ngoài.

**Kiểm chứng** — So P1/QG/Q ở 8K,32K,128K về KV, peak, TTFT, tg128, PPL, top-1 và retrieval đầu/giữa/cuối. Báo riêng tiết kiệm và tốc độ. Thử 512K/1M khi đủ tài nguyên. [T21](tickets/T21-long-context.md)

### K20 Xác minh nhiều token

Thử prompt lookup 4 rồi 8 token với greedy. Target xác minh causal theo batch, commit KV prefix đúng, loại suffix bị từ chối kể cả ring. Forward token sửa đúng một lần trước khi commit KV của nó. Thử DFlash theo T23. Đo riêng batch nhiều sequence.

**Kiểm chứng** — Greedy khớp khi nhận hết, từ chối đầu/giữa, qua biên ring và gặp EOG. Báo acceptance, ms/token, tok/s và peak VRAM. [T23](tickets/T23-speculative.md)

### K21 Vision

Nếu mở rộng, dùng projector 1.5 độc lập và đối chiếu Transformers. Đối chiếu patch, thứ tự merge, projector và chèn embedding đúng vị trí ảnh/video.

**Kiểm chứng** — So số token, embedding và logits cho ảnh vuông, chữ nhật và clip ngắn. Báo TTFT và VRAM riêng. [T24](tickets/T24-multimodal.md)

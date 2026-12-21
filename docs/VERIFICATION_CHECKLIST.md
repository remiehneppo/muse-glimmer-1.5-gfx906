# Checklist nghiệm thu

Gắn log đúng cấp kiểm tra. Đối chứng ngoài không phải điều kiện phát hành.

## Khảo sát trước triển khai

- [x] [ROCm 7.14.0-3](ROCM_MI50.md) · Khớp SHA sáu gói AMD. Cross-compile và link HIP, ELF gfx906 Wave64 có dot4 và dot2. Còn thiếu launch và kiểm kết quả trên MI50.
- [x] [Đầu vào](RESEARCH.md) · Header khớp 731 tensor, template trùng, render offline ba mẫu và ghi hash ID. Còn thiếu hash toàn GGUF và chuẩn CPU forward.
- [x] [Mẫu CPU](RESEARCH.md) · Hai ma trận K/V block 0, tám ID. Kiểm giải mã, dot INT32 và hiệu chỉnh min. Chưa nghiệm thu W4A8 toàn model.
- [x] [Layout FFN](RESEARCH.md#layout-ffn) · Mẫu tổng hợp trên CPU, khôi phục 144 B từ 148 B và khớp 53.248 dot nhóm 32. Trên bốn hàng FFN thật, 1.664 nhóm với mã activation tổng hợp khớp cả hiệu chỉnh min ở FP64. Chưa nghiệm thu T08 trên GPU.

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

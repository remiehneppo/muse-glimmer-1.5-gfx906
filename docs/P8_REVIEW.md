# Phản biện kế hoạch P8 trên MI50

Ngày 27/12/2026 · T1 · [Số đo P8-01 và P8-02](results/p8-mi50.md) · [Đo P8-03](results/p8-03-mi50.md)

## P8-01 · Hai wave cho O

**Giữ một wave.** Đọc liền 8 hàng chưa đủ để bù chi phí gộp qua LDS. Cách chia chẵn/lẻ trong kế hoạch thay đổi thứ tự cộng FP32. Ngay cả bản thử nhanh nhất theo cách này cũng chỉ đạt khoảng 614 GB/s trong microbenchmark, thấp hơn 674 GB/s của bản gốc chạy cùng dữ liệu.

Thử tách hai nửa liên tiếp và chuyển 8 giá trị cuối qua LDS để cộng đúng thứ tự. Đầu ra khớp, nhưng thời gian trong trace tăng từ 26,69 lên 33,69 µs. Số đo GB/s phải ghi rõ có tính metadata hay không. Không dùng 494 GB/s của một phiên khác làm đối chứng.

**Xem xét lại** khi có cách đọc liên tiếp mà không phải chuyển từng giá trị qua LDS. So cùng phiên với kernel hiện tại, kiểm M=1..4 và đo cả bước decode. Bất kỳ thay đổi thứ tự cộng nào vẫn phải qua nhánh adaptive và kiểm chất lượng.

## P8-02 · Đệm LM head

**Chấp nhận repack trong VRAM.** Ghi đệm 64 hàng ở cả codes và metadata sau xác minh upload. Không để hàng đệm tham gia chọn token, sampling hay thay đổi stride logits. DFlash-2 dùng chung LM head, vì vậy cũng phải cập nhật chỉ mục W4A16.

DPP cho dot chưa giải quyết hết phân kỳ. Vòng tuần tự chọn 1 trong 16 hàng cho mức sử dụng VALU khoảng 95,36%. Gộp song song trong wave rồi so hai ứng viên đạt 99,54%, giảm 0,288 ms ở stage 1. Tăng tốc toàn bước đo được 0,68% tại vị trí 0.

**Còn mở** việc nhận diện trực tiếp tệp đã repack. P12 cần kiểm tra phiên bản, layout, kích thước và đảo bit trước khi cho phép bỏ qua repack. Repack hai lần làm sai ánh xạ hàng. Không dùng phần đọc v2 chưa có làm điều kiện kỹ thuật để hoãn thử nghiệm kernel P8-03 trên v1.

## P8-03 · Attention và A8

**Chỉ gộp khi decode có 4 split và LoRA tắt.** Khi bật LoRA, phép chiếu A của adapter cần vector FP32 sau gate. Trace cũng cần đầu ra này. Đường prefill và verify tiếp tục dùng kernel riêng. Mỗi nửa Wave64 của kernel mới xử lý một head, giữ thứ tự cộng theo split. Số split là một phần của khóa HIP Graph hiện có.

Một block 1.024 luồng chỉ sử dụng một CU. Bản gộp với vòng lặp động mất 27,85 µs ở 64 split, trong khi hai kernel cũ mất 11,12 µs. Chuyên biệt 4 split giảm thời gian microbenchmark từ 7,49 xuống 6,73 µs. Ở 8 split, chênh lệch nhỏ hơn, chưa có A/B toàn model để mở rộng dispatch.

**Xem xét lại** ở từng mốc split sau khi đo với KV thật. Báo tổng thời gian reduce và A8 vì profiler gộp cả hai vào trường split-K khi dùng chung kernel.

## P8-03 · SwiGLU và post-norm

**Giữ SwiGLU hai bước.** Thử giữ 20 giá trị mỗi luồng trong một block 1.024 luồng, với FP32 sigmoid như cũ và nhóm tổng INT8 qua LDS. Bỏ trung gian HBM nhưng giảm từ 78 block xuống một block. Đo được 35,09 µs so với 6,46 µs. Số byte không còn đọc hoặc ghi ở địa chỉ global chưa phải số byte HBM thực sự tiết kiệm nếu dữ liệu còn trong cache.

Thử riêng bước A8 với một wave cho 256 phần tử, bốn giá trị mỗi lane và `sdot4`. Microbenchmark có lợi nhẹ nhưng trace trong model cho thấy bước này tăng từ 3,27 lên 3,60 µs. Đã loại bản thử. Bài kiểm `muse-swiglu` nay đối chiếu luôn hai kernel mà engine thực sự gọi.

**Giữ post-norm 1.024 luồng theo lịch cố định.** Bản thử 256 luồng giữ 26 phần tử mỗi luồng và bỏ mảng bình phương LDS mất 12,92 µs so với 10,95 µs. Bản thử shuffle 1.024 luồng giảm còn khoảng 10,2 µs trong một lượt riêng nhưng thay đổi thứ tự cộng. Chưa có bằng chứng KL, PPL, top-1 và needle recall. Chưa đưa vào runtime.

Các microbenchmark trên dùng dữ liệu tổng hợp cố định, 20 lượt làm nóng và 500 lần gọi giữa hai HIP event, biên dịch `-O3 -ffp-contract=off --offload-arch=gfx906`. Đây là số đo sàng lọc. Mã các bản thử bị loại không nằm trong engine.

**Xem xét lại** nếu có thể giữ song song nhiều CU và chỉ đọc một lần mà vẫn áp dụng cùng scale A8 cho cả token. Với post-norm cần đối chiếu residual, scale, mã và tổng từng nhóm. Kiểm riêng parity DFlash-2 vì verify và decode có thể đi hai đường khác nhau.

## P8-03 · Token trả về host

**Một ô pinned dùng chung trong vòng đời engine.** Kernel cuối ghi ID tiếp theo vào bộ nhớ thiết bị và ô host được ánh xạ. CPU chỉ đọc sau khi stream hoàn tất. Cách này bỏ lệnh sao chép riêng, giữ kiểm tra EOS, EOT, giới hạn token và callback sau từng bước.

Hai lần replay nối tiếp có thể khiến bước thứ hai ghi KV, tăng vị trí thiết bị hoặc tiến RNG trước khi host quyết định dừng. Với SWA, ghi đè vòng đệm có thể cần khôi phục dữ liệu. Bốn ô chứa ID không tự giải quyết việc hoàn tác trạng thái.

**Xem xét lại** khi có phép đo riêng thời gian chờ host và kiểm chứng hủy stream, EOS, RNG, quay vòng SWA, đổi lịch split, tái dùng prefix. Đổi sang chạy gối đầu cần cơ chế dừng trên GPU hoặc hoàn tác đầy đủ.

## Tiêu chí nghiệm thu

Để tăng từ 43,5 lên 47,5 token/s cần giảm khoảng 1,94 ms/token. Để đạt 49,5 cần giảm khoảng 2,79 ms/token. Phần phụ trợ 2,07 ms/token trong kế hoạch bao gồm cả công việc vẫn phải thực hiện. Không coi toàn bộ 2,07 ms là thời gian có thể loại bỏ. Cần đo thời gian toàn bước sau từng thay đổi và giữ mở mục tiêu nếu chưa đạt.

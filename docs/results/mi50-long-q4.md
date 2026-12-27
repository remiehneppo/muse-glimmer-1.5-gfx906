# MI50 · Chi phí prefill và decode khi ngữ cảnh dài

27/12/2026 · T1 · MI50 gfx906 Wave64, 60 CU, giới hạn 178 W. Model Meta QAT thật, grouped W4A8, Global Q4, SWA FP16, greedy, HIP Graph, lịch cố định. Tắt adapter và drafter. Capacity 131.584. [Log A/B và token đầu ra](mi50-long-q4.json).

- A dùng kernel tại `701721e`. Để đo nối chunk, thêm cùng mã probe của B trước khi thay kernel.
- B là `e64a9cc`. Với chunk 512, mỗi lane giải mã một cặp K và V liền nhau trong prefill Q4. Khi decode Q4, mỗi block xử lý một head với bốn Wave64, mỗi lane giải mã bốn thành phần V. Không đổi nhóm lượng tử, số split hay thứ tự cộng FP32. FP16 tiếp tục dùng tám wave khi decode.
- C mở rộng cách nạp cặp K/V cho chunk từ 128 token khi có ít nhất 16 split Global Q4. Không thay đường chạy chunk 512 của B. Phần thay đổi sau review xóa trạng thái prefix trước khi ghi đè KV tổng hợp.

## Nạp toàn bộ prompt

Prompt gồm ID 200000 rồi `200 + i % 193` với i từ 0. Chạy `--serve --warmup --capacity 131584 --chunk 512` với `reset=true` cho từng độ dài. Kiểm số token thực sự nạp. Đo prefill theo TTFT và 64 bước decode sau token đầu. Mỗi binary chạy một lượt mỗi độ dài. Đây là chuỗi ID tổng hợp đi qua toàn bộ model, chưa đánh giá khả năng hiểu tài liệu dài.

| Token | Prefill A | Prefill B | Thay đổi | Decode A | Decode B | Thay đổi |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 525.60 | 521.32 | -0.81% | 40.80 | 40.60 | -0.49% |
| 8192 | 408.99 | 409.46 | +0.11% | 32.48 | 33.27 | +2.43% |
| 32768 | 303.94 | 310.43 | +2.14% | 25.10 | 26.03 | +3.71% |

## Nối 512 token vào KV trung tính

Dùng [lệnh probe](../BUILD.md#đo-riêng-chi-phí-nối-thêm-một-chunk-vào-ngữ-cảnh-dài). Tốc độ prefill là trung bình hai lượt cùng vị trí sau warmup, gồm forward và đồng bộ, chưa lấy mẫu. Decode dùng một lượt 32 bước trên tiến trình riêng. Mọi tốc độ trong báo cáo tính bằng token/s.

| Độ sâu | Prefill A | Prefill B | Thay đổi | Decode A | Decode B | Thay đổi |
|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 245.36 | 254.56 | +3.75% | 25.61 | 26.44 | +3.24% |
| 65536 | 168.16 | 175.78 | +4.53% | 20.21 | 21.62 | +6.98% |
| 131072 | 102.97 | 108.38 | +5.26% | 14.16 | 15.65 | +10.52% |

## Nối 128 token theo mặc định CLI

Cùng phương pháp với `--chunk 128`. Chỉ đo prefill vì kernel decode giống B.

| Độ sâu | A | C | Thay đổi |
|---:|---:|---:|---:|
| 32768 | 203.18 | 225.54 | +11.01% |
| 65536 | 140.60 | 161.21 | +14.66% |
| 131072 | 86.83 | 102.66 | +18.22% |

## Phản biện và giới hạn

- Dùng riêng tốc độ trung bình toàn prompt dễ che mức giảm ở cuối ngữ cảnh. Kết quả nối chunk phản ánh chi phí tại một độ sâu cụ thể. KV trung tính có thể ít lần cập nhật cực đại hơn KV thật nên cần đọc hai bảng cùng nhau.
- Việc dùng chung metadata giảm tải khi giải mã Q4, nhưng mỗi truy vấn Global vẫn phải đọc toàn bộ lịch sử. Lợi ích đo được chưa loại bỏ độ phức tạp bậc hai của prefill và tuyến tính của decode.
- Chênh lệch nhỏ cần đo lặp. Không chạy benchmark GPU khác đồng thời, có biên dịch và kiểm thử CPU trong một số lượt. Chưa đối chiếu trực tiếp lại llama.cpp cùng độ sâu. Các số fixed này không phải số adaptive và chưa đạt mục tiêu P9-02 hay P9-03.

## Kiểm tra

So từng byte với đường Wave64 tham chiếu trong `muse-attn`, gồm decode ở vị trí 131.072 với 65 split, chunk 512 kết thúc tại 32K và hai chunk 128/129 bắt đầu tại 32K. Với các prompt nạp đầy đủ, cả 65 ID đầu ra khớp giữa A và B. Phép đo 32K giảm TTFT từ 107,81 xuống 105,56 giây. Ở 512 token, hai chỉ số giảm dưới 1% trong một lượt. Chưa đủ số mẫu để kết luận có hồi quy.

Ở 32K, decode cố định 26,03 token/s vẫn dưới [mốc lịch sử llama.cpp 28,90](../BENCHMARK_VS_LLAMACPP.md). Cần đo lại cùng quy trình trước khi kết luận về lợi thế ở ngữ cảnh dài.

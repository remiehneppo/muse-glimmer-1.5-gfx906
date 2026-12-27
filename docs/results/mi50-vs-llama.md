# MI50 · Đối chiếu trực tiếp với llama.cpp ngày 27/12/2026

T1 · MI50 32 GiB, 60 CU, gfx906 Wave64, giới hạn 178 W. Muse `50c7621` dùng trọng số Meta QAT thật, grouped W4A8, SWA FP16 và Global Q4. llama-bench `de1146226` dùng GGUF tổng hợp cùng kiến trúc, Q4_0 cho trọng số và cả hai loại KV, Flash Attention, batch 2.048, microbatch 512. Cả hai chạy lần lượt trên cùng GPU. Không bật LoRA hay assistant.

## Kết quả trung bình (token/s)

| Phép đo | llama.cpp | Muse cố định | So với llama.cpp | Muse adaptive | So với llama.cpp |
|---|---:|---:|---:|---:|---:|
| pp128 | 330.60 | 482.64 | +45.99% | 485.25 | +46.78% |
| pp512 | 378.46 | 531.04 | +40.32% | 529.12 | +39.81% |
| pp8192 | 350.49 | 406.45 | +15.96% | 405.26 | +15.63% |
| tg128_d0 | 34.07 | 44.06 | +29.33% | 44.10 | +29.43% |
| tg128_d8192 | 31.67 | 32.45 | +2.46% | 41.34 | +30.55% |

## Phương pháp

Hai lần đo mỗi trường hợp sau warmup. Dùng trung bình tốc độ, xem [từng lượt](mi50-vs-llama.json). Muse chạy qua JSONL với chunk 512 và capacity 16.384, reset cache mỗi lượt. Prompt bắt đầu bằng ID 200000 rồi lặp 193 ID từ 200. Prefill tính theo thời gian tới token đầu. Decode lấy 128 bước sau token đầu với greedy. Mốc ngắn dùng một ID mồi ở Muse và độ sâu 0 của llama-bench. Mốc 8K nạp đủ 8.192 token ở cả hai. llama-bench dùng ID riêng. Đây là phép so tốc độ hai cấu hình. Khác biệt lượng tử, dữ liệu và cách chọn token không cho phép suy ra chất lượng tương đương hay kết luận mọi kernel đều nhanh hơn.

## Phản biện và quyết định

- Chỉ đo adaptive sẽ bỏ qua vấn đề của lịch mặc định. Ở 8K, binary cũ `9b01168` đạt 11,62 token/s trong một lượt chạy lại với cùng chunk 512. Lượt trước bị ngắt trước khi trả kết quả 8K, log không ghi nguyên nhân. Bản thử đầu tiên tính song song điểm attention nhưng vẫn đọc V bằng hai wave, đạt 31,15 và 31,09 token/s.
- Bản cuối giao mỗi block 512 luồng một head và một phân vùng tối đa 2.048 khóa. Tám wave tính điểm và cực đại tích lũy, rồi cùng nạp V vào LDS theo nhóm 64 hàng FP16 hoặc 16 hàng Q4. Hai wave cập nhật 128 thành phần theo thứ tự khóa ban đầu. Giữ cây cộng FP32 của tích vô hướng. Phép tính song song cực đại không đổi thứ tự cộng. Không bật adaptive mặc định.
- Sau review, giữ chunk mặc định 128 cho CLI native và cấu hình Python. Gateway CLI vốn dùng 512. Khi nối 512 token vào prefix 1.800 token, chunk 512 chọn hai split ngay từ đầu còn chunk 128 chỉ chọn một split cho nhóm đầu. Vì vậy công cụ đo truyền rõ `--chunk 512`. Không suy kết quả prefill này sang chunk 128 hay 256.
- Hai lượt decode 8K lịch cố định trả đúng cùng 129 ID như binary cũ với cùng chunk. `muse-attn` so từng byte với kernel cũ ở cả FP16 và Q4, gồm phân vùng đủ 2.048 khóa, đuôi lẻ và SWA quấn vòng. ISA Wave64, không spill. Kernel FP16 dùng 41 VGPR, Q4 dùng 45 VGPR.
- Khoảng cách 2,46% của lịch cố định tại 8K còn nhỏ và chỉ đo hai lượt. Chưa đo đối đầu ở 4K, 32K, 64K hay 1M trong đợt này. Không dùng số đo KV tổng hợp của `--probe-pos` để thay thế.

## Tái lập

```sh
unset HSA_OVERRIDE_GFX_VERSION
cmake --build build-native-hip -j 10
.venv/bin/python -m tools.bench_vs_llama --gguf "$GGUF" --runs 2
```

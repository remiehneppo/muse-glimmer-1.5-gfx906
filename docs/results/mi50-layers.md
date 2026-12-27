# MI50 · Phân tích từng layer trên gfx906

T1 · 27/12/2026 · Muse `58bc374`, Meta QAT grouped W4A8, KV Global Q4, SWA FP16. MI50 60 CU, Wave64, 178 W. Không đổi kernel hay mặc định trong lần đo này.

[Dữ liệu 3.384 dòng](mi50-layers.csv) · [Đối chứng Split-K](mi50-split-ab.jsonl) · [Kiểm tra trước với prompt đầy đủ](mi50-long-q4.md)

## Chi phí tăng theo ngữ cảnh

Tổng thời gian kernel GPU, đơn vị ms. Prefill là một chunk 128 token ở vị trí đã ghi, decode là một token. Dùng KV trung tính, lịch cố định. Các cột attention chỉ tính kernel chính. Cột khác gồm embedding, norm, ghi KV, A8, SwiGLU, reduction, đầu ra và lấy mẫu nếu có.

| Pha | Vị trí | SWA ×39 | Global ×13 | QKVG + O | Gate/up + down | Khác | Tổng |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill | 2048 | 85.89 | 26.24 | 46.18 | 186.35 | 15.78 | 360.43 |
| Prefill | 32768 | 85.74 | 232.30 | 45.85 | 185.25 | 16.70 | 565.84 |
| Prefill | 131072 | 85.95 | 903.23 | 46.24 | 185.83 | 18.62 | 1239.86 |
| Decode | 2048 | 4.84 | 1.63 | 3.73 | 15.28 | 2.94 | 28.43 |
| Decode | 32768 | 4.75 | 11.19 | 3.70 | 15.03 | 2.97 | 37.64 |
| Decode | 131072 | 4.74 | 37.16 | 3.72 | 15.17 | 3.01 | 63.80 |

Ở 128K, Global chiếm 72,9% prefill và 58,2% decode. Riêng kernel này giải thích 99,5% phần tăng thời gian prefill và 99,3% phần tăng decode từ 32K lên 128K. Tại 32K, tổng mỗi layer Global nằm trong khoảng 22,61–22,76 ms cho prefill và 1,242–1,277 ms cho decode. Layer SWA tương ứng 6,87–7,01 ms và 0,509–0,588 ms. Layer 0 có thêm input norm. Chi phí lặp lại ở cả 13 layer Global.

## Tài nguyên theo bước ở 32K

Tổng thời gian của bước trên tất cả layer có bước đó. VALU và bộ nhớ là trung bình số học bộ đếm từng dispatch. GB/s đọc là số byte đọc từ bộ nhớ ngoài chia cho thời gian kernel từ lượt trace riêng. Cột LDS, VGPR và block lấy giá trị lớn nhất mỗi nhóm.

| Pha | Bước | ms | VALU % | MemUnit % | GB/s đọc | Block | VGPR | LDS byte |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pp | embed | 0.026 | 7.7 | 37.4 | 26.8 | 128 | 12 | 512 |
| pp | input_norm | 0.067 | 13.0 | 38.2 | 129.3 | 128 | 24 | 1024 |
| pp | qkvg | 28.067 | 62.8 | 16.6 | 60.0 | 272 | 84 | 16384 |
| pp | kv_write | 0.754 | 33.4 | 27.7 | 163.1 | 4608 | 32 | 0 |
| pp | local | 85.744 | 50.7 | 18.5 | 3.0 | 256 | 64 | 8192 |
| pp | a8 | 0.491 | 24.2 | 21.9 | 222.3 | 128 | 24 | 512 |
| pp | out | 17.785 | 42.5 | 16.7 | 44.5 | 208 | 84 | 16384 |
| pp | pre_ffn | 2.219 | 21.8 | 40.9 | 161.5 | 128 | 56 | 28160 |
| pp | gate_up | 109.243 | 74.6 | 18.4 | 73.0 | 1248 | 84 | 16384 |
| pp | swiglu | 8.866 | 43.5 | 42.3 | 179.1 | 128 | 24 | 1024 |
| pp | down | 76.005 | 56.0 | 14.9 | 53.1 | 208 | 84 | 16384 |
| pp | res_norm | 2.228 | 22.7 | 40.2 | 161.9 | 128 | 56 | 28160 |
| pp | global | 232.302 | 89.0 | 9.2 | 2.5 | 2176 | 64 | 8192 |
| pp | reduce | 0.959 | 51.5 | 46.3 | 519.6 | 4096 | 64 | 0 |
| pp | final_norm | 0.041 | 0.1 | 18.0 | 1.4 | 1 | 24 | 1024 |
| pp | lm_head | 1.042 | 29.8 | 98.5 | 665.9 | 12628 | 24 | 0 |
| pp | softcap | 0.004 | 8.2 | 11.4 | 215.1 | 790 | 8 | 0 |
| tg | embed | 0.021 | 0.1 | 16.9 | 0.2 | 1 | 12 | 512 |
| tg | input_norm | 0.038 | 0.1 | 19.4 | 1.5 | 1 | 24 | 1024 |
| tg | qkvg | 2.323 | 27.1 | 72.5 | 669.4 | 544 | 24 | 0 |
| tg | kv_write | 0.186 | 0.5 | 2.3 | 6.1 | 36 | 32 | 0 |
| tg | local | 4.747 | 19.8 | 29.0 | 17.6 | 32 | 88 | 49664 |
| tg | a8 | 0.200 | 0.3 | 5.4 | 4.6 | 1 | 24 | 512 |
| tg | out | 1.375 | 23.5 | 73.6 | 533.8 | 1664 | 28 | 0 |
| tg | pre_ffn | 0.579 | 0.5 | 21.1 | 10.1 | 1 | 56 | 28160 |
| tg | gate_up | 9.837 | 30.8 | 95.8 | 725.3 | 2496 | 24 | 0 |
| tg | swiglu1 | 0.178 | 7.3 | 3.7 | 47.1 | 78 | 20 | 512 |
| tg | swiglu | 0.148 | 3.4 | 3.8 | 28.7 | 78 | 16 | 512 |
| tg | down | 5.198 | 28.5 | 64.9 | 686.1 | 416 | 24 | 0 |
| tg | res_norm | 0.576 | 0.5 | 21.1 | 10.1 | 1 | 56 | 28160 |
| tg | global | 11.188 | 44.1 | 34.6 | 12.4 | 544 | 68 | 20992 |
| tg | reduce | 0.082 | 2.5 | 4.2 | 47.9 | 32 | 64 | 0 |
| tg | lm_head | 0.929 | 33.6 | 98.4 | 747.0 | 12628 | 24 | 512 |
| tg | greedy | 0.026 | 0.1 | 15.6 | 3.9 | 1 | 32 | 2048 |
| tg | advance | 0.003 | 0.0 | 0.6 | 0.2 | 1 | 4 | 0 |

## Phản biện và thứ tự tối ưu

1. **Decode SWA thiếu block.** 32 Q head × 1 split chỉ phủ tối đa 32/60 CU cùng lúc. Một block dùng 49.664 byte LDS trong 65.536 byte/CU, nên mỗi CU chứa tối đa một block. 88 VGPR cũng giới hạn ở 8 wave/CU. VALU chỉ bận 19,8% dù tỷ lệ lane hoạt động trong lệnh vector đạt 99,7%. Giảm VGPR riêng lẻ không giải quyết được lưới quá nhỏ. Thử tách phần tính điểm song song khỏi chuỗi cộng V, kiểm tra chi phí ghi tạm và kernel bổ sung.
2. **Decode Global có đủ block nhưng phần cập nhật V tuần tự.** Ở 32K có 544 block, 68 VGPR, 20.992 byte LDS/block. Tối đa ba block bốn wave/CU theo LDS và VGPR. Trong `ordered_attention` chỉ hai wave cập nhật V theo đúng thứ tự, mỗi tám khóa có hai hàng rào đồng bộ. VALU bận 44,1%, đọc ngoài khoảng 12,4 GB/s. Ở 128K đọc khoảng 42,2 MB/layer, gần kích thước K+V Q4 hữu ích 41,94 MB. Nhận định trước rằng cần ưu tiên giảm đọc HBM ở decode Global không được số đo ủng hộ. Đo thử tăng số hàng V mỗi tile và giảm số lần đồng bộ, giữ nguyên cây cộng. Chưa có bộ đếm riêng định lượng thời gian chờ từng hàng rào.
3. **Prefill Global chịu áp lực tính toán.** Ở 128K VALU bận 92,2%, MemUnit 9,4%. Cần giảm số lệnh mỗi cặp query/key. Thử dùng lại phần giải mã K/V cho nhiều query hơn, theo dõi số lệnh VALU, VGPR và thời gian. TileQ lớn có thể tăng áp lực thanh ghi. Biến thể đổi thứ tự tích lũy phải qua kiểm định riêng.
4. **FFN decode đã tận dụng tốt đường đọc bộ nhớ.** Gate/up ở 32K đạt khoảng 725 GB/s, MemUnit bận 95,8%. Down đạt 686 GB/s với 832 wave. Tối ưu down có thể giúp mọi độ sâu, nhưng không giải thích tốc độ giảm theo context. Tăng xung hay đổi giới hạn công suất chưa có cơ sở từ kết quả này.

## Đối chứng thay đổi lịch decode

Cùng binary, `--probe-pos`, 128 bước, không profiler, KV trung tính. Mỗi cấu hình một lượt. Cờ `--adaptive-split-k` đổi cả cách chia công việc lẫn kernel attention. Phép thử xác định tác động chung, chưa cô lập từng thay đổi.

| Vị trí | Split SWA/Global cố định → adaptive | ms/token | token/s |
|---|---|---|---|
| 32K | 1/17 → 32/128 | 38,02 → 25,43 | 26,30 → 39,33 |
| 128K | 1/65 → 32/256 | 64,13 → 31,02 | 15,59 → 32,24 |

Giữ adaptive ở chế độ tùy chọn. Cần kiểm KL, PPL, top-1 và needle recall trên tập giữ riêng trước khi xem xét thay đổi mặc định. Phép đo này không thay thế kiểm định chất lượng hay benchmark nạp đủ 128K.

## Tái lập và cách đọc

Từ thư mục gốc, chạy `tools/profile-layers.sh /tmp/muse-profile-new` với đường dẫn mới. Công cụ chạy tuần tự 18 tiến trình. Để tổng hợp lại từ dữ liệu đã thu, chạy `.venv/bin/python -m tools.profile_layers /tmp/muse-profile-new > /tmp/layers.csv`. Phiên đo gốc truyền `--max-tokens 3`, CLI nâng lên 4. Script truyền thẳng 4.

- Lượt trace lấy hiệu timestamp GPU. Hai lượt bộ đếm riêng lấy SQ, TCC và chỉ số sử dụng. Nối theo Dispatch_Id, kiểm tên kernel qua ba lượt và thứ tự 52 layer. Bỏ loader, probe đơn lẻ và warmup. Lấy trung bình hai forward prefill và bốn bước graph decode. Tổng kernel bỏ qua khoảng trống giữa các dispatch, không dùng để suy ngược tốc độ đầu cuối.
- Trong CSV, pp là prefill, tg là decode. Layer −1 cho embedding, 0–51 cho các block, 52 cho phần cuối. Tên bước mô tả kernel đã fusion. Ví dụ res_norm thường bao gồm chuẩn hóa đầu vào layer kế tiếp. Không thể tách thời gian các phép toán trong cùng kernel bằng trace này.
- us tính bằng micro giây. read_bytes dùng công thức FETCH_SIZE của ROCm cho gfx906 trên cả EA và EA1. blocks là số workgroup, waves là SQ_WAVES_sum, valu_inst là SQ_INSTS_VALU. vgpr, sgpr, lds và scratch là metadata của kernel. Scratch bằng 0 ở mọi dòng. Mức cư trú suy từ tài nguyên chỉ là giới hạn trên.
- valu_busy, active_lanes, mem_busy lần lượt là VALUBusy, VALUUtilization và MemUnitBusy tính theo %. MemUnitBusy bao gồm thời gian chờ và hoạt động cache, không phải phần trăm băng thông HBM. Các chỉ số không cộng thành 100%. Chưa đo trực tiếp số chu kỳ chờ LDS hoặc tỷ lệ cư trú thực tế từng CU.

## Đối chiếu trực tiếp trace 32K

[Chi tiết và cấu hình](mi50-trace-32k.json). Hai tiến trình nối tiếp cùng MI50 với `rocprofv3 --kernel-trace`. llama-bench de1146226 chạy GGUF tổng hợp Q4_0, K/V Q4_0 cả hai loại layer, `-lm none -ngl 99 -fa 1 -b 2048 -ub 512 -r 1 -p 0 -n 16 -d 32768`. Muse adaptive chạy trọng số thật và cùng cách nạp prompt như [lần đo lịch cố định](mi50-long-q4.md), 65 ID đầu ra. Các ID prompt khác nhau giữa hai engine. llama.cpp xử lý token ngẫu nhiên, Muse chọn greedy.

Bảng tính bằng ms GPU. Prefill lấy 2.048 token cuối của prompt chia cho bốn microbatch 512. Decode trung bình 16 bước llama.cpp và 64 bước Muse adaptive. Mỗi bước xác nhận 52 dispatch attention theo thứ tự ba SWA rồi một Global. Tổng gồm cả các bước ngoài attention. Hai cách fusion khác nhau nên ưu tiên đọc tổng theo nhóm.

| Pha | Engine | SWA | Global | Gộp | Tổng kernel |
|---|---|---:|---:|---:|---:|
| Prefill 512 cuối | llama.cpp | 87,25 | 312,21 | 10,47 | 1.735,42 |
| Prefill 512 cuối | Muse | 224,92 | 975,06 | 3,42 | 2.130,14 |
| Decode | llama.cpp | 1,42 | 3,55 | 0,31 | 34,50 |
| Decode | Muse adaptive | 0,77 | 2,39 | 0,48 | 25,77 |
| Decode, KV trung tính | Muse cố định | 4,75 | 11,19 | 0,08 | 37,64 |

- Prefill cuối prompt của Muse mất thêm 394,72 ms/chunk (+22,7%). Global riêng lẻ thêm 662,85 ms. Các bước khác bù lại một phần. Tổng llama.cpp gồm 2,56 ms giải mã Q4 riêng trước attention. Thay đổi Split-K adaptive chỉ áp dụng cho decode ở đây. Nên ưu tiên giảm số lệnh FP32 cho prefill Global và đo lại ở cuối prompt.
- Decode cố định chậm ở cả SWA và Global. Tổng attention kể cả gộp khoảng 16,02 ms so với 5,27 ms của llama.cpp. Phần còn lại khoảng 21,62 so với 29,22 ms. Dòng cố định dùng probe, do đó mức chênh chỉ mang tính định hướng.
- Khi nạp đủ prompt, Muse adaptive đạt 310,06 token/s prefill toàn prompt, 37,98 token/s decode, khớp 65 ID của lượt cố định trước. llama-bench báo 25,94 token/s dưới profiler trong 16 bước. Con số này gồm chi phí ngoài kernel, không thay mốc lịch sử 28,90 token/s. Không suy ra tỷ lệ thắng chung do độ dài, chuẩn số học, trọng số, cách lấy mẫu và chi phí profiler khác nhau. Một prompt lặp không đủ để duyệt thay đổi mặc định.

# MI50 · Chi phí inference theo 52 layer ở hai lịch attention

T1 · 28/12/2026 · Binary từ `4e85962`, MI50 gfx906 60 CU, Wave64, grouped W4A8, Global Q4, SWA FP16. Không dùng adapter. Giữ nguyên mặc định và trọng số.

[CSV từng layer](mi50-layers-ab.csv) · [Decode không profiler](mi50-decode-ab.jsonl) · [DFlash](mi50-dflash-ab.jsonl) · [Bộ đếm fixed ở bản trước](mi50-layers.md)

## Đường thực thi

Gateway chuyển prompt thành ID, gửi JSONL tới `muse-run --serve`. Khi bật cache, phần prefix hợp lệ đã khôi phục KV được bỏ qua. Các probe bên dưới chạy trực tiếp trên engine, không tính HTTP, tokenizer, nạp model hay khôi phục cache.

1. [Engine](../../src/engine.hpp) nạp embedding, RMSNorm và tạo A8 theo token. Prefill dùng GEMM cho nhiều token. Decode greedy dùng GEMV cho một token và phát lại HIP Graph khi khóa graph phù hợp.
2. Mỗi block chiếu Q/K/V/gate, chuẩn hóa Q/K, ghi KV, chạy attention rồi gộp các split nếu cần. Các lớp 3, 7, …, 51 đọc toàn bộ lịch sử Global Q4. 39 lớp còn lại đọc cửa sổ 2.048 token từ ring FP16. [Lịch split](../../src/attention.hpp) của decode adaptive tại 32K là 32/128, tại 128K là 32/256. Prefill adaptive dùng FA2.
3. A8 → chiếu O → norm và residual → gate/up → SwiGLU và A8 → down → residual và norm. Hidden 6.656, FFN 19.968. Target dùng dot4 INT8 với mã Q4, scale và offset gốc. Cuối chuỗi, LM head tính logits cho token cuối, decode greedy gộp chọn cực đại rồi cập nhật vị trí.
4. DFlash-2 tùy chọn dùng assistant W4A16/BF16 dự thảo một khối. Target xác minh nhiều token, nhận đoạn khớp và phục hồi KV khi cần. Phép đo từng layer dưới đây dành cho target độc lập.

## Tốc độ và tài nguyên

Mỗi ô ghi **fixed → adaptive**. Decode đo 128 bước liên tiếp sau vị trí chỉ định, một lượt mỗi cấu hình, không profiler. Prefill là tổng thời gian kernel của một chunk 128 token ở cuối prefix tổng hợp. Cả hai dùng KV trung tính, capacity 131.584. Đây là chi phí tại độ sâu đã chọn, không suy ra TTFT toàn prompt.

| Vị trí | Decode token/s | Wall ms/token | GPU p95 ms/token | Prefill ms/chunk |
|---|---:|---:|---:|---:|
| 2K | 35,24 → 42,65 | 28,38 → 23,45 | 28,42 → 23,47 | 331,07 → 265,60 |
| 32K | 26,44 → 39,35 | 37,82 → 25,41 | 37,87 → 25,45 | 538,94 → 350,02 |
| 128K | 15,61 → 32,14 | 64,04 → 31,12 | 64,14 → 31,19 | 1.215,42 → 615,42 |

Engine báo đỉnh 14.646/32.752 MiB ở cả sáu probe do cấp phát theo capacity. Payload trọng số khoảng 13,38 GiB. K+V Global Q4 tăng 13 × 320 byte/token, khoảng 520 MiB tại 128K. Ring SWA cố định 39 × (2.048 + 128) × 2 × 512 byte cho K và V, khoảng 82,9 MiB. Không dùng chênh lệch VRAM giữa các probe để suy ra dung lượng KV theo vị trí.

Lượt lặp adaptive 32K đạt 39,41 token/s. Đọc sysfs card0 mỗi 100 ms trong khoảng 2,8 đến 0,4 giây trước khi tiến trình kết thúc, 24 mẫu. GPU busy trung bình 99,5%, nhiệt độ temp1 41–43 °C, power1_input trung bình 176,8 W (164–187 W), cap 178 W. Đây là mẫu gần cuối tiến trình, không đồng bộ với từng kernel. Không thay xung hay giới hạn điện.

## Phân bổ thời gian GPU

Trung bình 2 chunk hoặc 8 bước decode sau warmup. Đơn vị ms. Attention gồm cả reduce. Tổng gồm cả các bước ngoài bảng như embedding, ghi KV, A8, norm, SwiGLU và LM head.

| Pha adaptive | Vị trí | QKVG + O | Gate/up | Down | SWA ×39 | Global ×13 | Tổng |
|---|---|---:|---:|---:|---:|---:|---:|
| Prefill | 2K | 42,03 | 92,85 | 63,95 | 40,81 | 10,38 | 265,60 |
| Prefill | 32K | 41,59 | 92,74 | 64,07 | 40,75 | 95,26 | 350,02 |
| Prefill | 128K | 41,73 | 93,25 | 64,39 | 40,99 | 359,37 | 615,42 |
| Decode | 2K | 3,79 | 9,97 | 5,46 | 0,96 | 0,42 | 23,56 |
| Decode | 32K | 3,77 | 9,93 | 5,32 | 0,95 | 2,32 | 25,28 |
| Decode | 128K | 3,76 | 9,93 | 5,28 | 0,93 | 7,97 | 30,85 |

Trung vị thời gian **toàn block** theo nhóm. Mỗi ô ghi fixed → adaptive.

| Vị trí | Prefill SWA ms | Prefill Global ms | Decode SWA µs | Decode Global µs |
|---|---:|---:|---:|---:|
| 2K | 6,394 → 5,136 | 6,244 → 4,916 | 524 → 432 | 532 → 440 |
| 32K | 6,393 → 5,135 | 22,225 → 11,450 | 521 → 428 | 1.269 → 583 |
| 128K | 6,407 → 5,169 | 74,221 → 31,785 | 522 → 427 | 3.268 → 1.019 |

Ở 32K adaptive, decode các block Global nằm trong 577–589 µs. SWA nằm trong 424–469 µs, layer 0 tính cả input norm. Chưa có căn cứ tách kernel riêng theo số thứ tự layer.

| Attention 32K | Block/grid fixed → adaptive | VGPR/thread | LDS byte/block |
|---|---:|---:|---:|
| Decode SWA | 32 → 512 | 88 → 68 | 49.664 → 0 |
| Decode Global | 544 → 2.048 | 68 → 120 | 20.992 → 0 |
| Prefill SWA | 256 → 64 | 64 → 64 | 8.192 → 32.768 |
| Prefill Global | 2.176 → 1.088 | 64 → 64 | 8.192 → 32.768 |

SWA fixed chỉ có 32 block cho 60 CU. Adaptive tăng song song, giảm tổng attention SWA từ 4,77 xuống 0,95 ms/token dù thêm 39 lần reduce. Global adaptive dùng 120 VGPR, trần theo thanh ghi là 8 wave/CU. FA2 dùng 32 KiB LDS/block, tối đa hai block/CU theo LDS. Các trần này chưa đo occupancy thực tế.

## Ưu tiên tối ưu

1. **Decode 2K–32K**. Gate/up và down chiếm 60,3% tại 32K. Nếu giảm 10% thời gian hai phép chiếu, tiết kiệm 1,53 ms/token, tăng khoảng 6,4% thông lượng GPU khi các phần khác giữ nguyên. [Bộ đếm fixed cũ](mi50-layers.md) cho thấy gate/up đã đọc khoảng 725 GB/s. Đo lại HBM trước khi sửa GEMV. Với nhiều phiên, ưu tiên P11 gom các hàng dùng chung trọng số, đo cả p95 và thời gian chờ. Với một phiên greedy, thử DFlash.
2. **Prefill dài**. Tại 32K, bốn GEMM chiếm 56,7%. Tại 128K, Global chiếm 58,4%. Thử tái sử dụng K/V giữa query ở 13 layer Global, theo dõi lệnh VALU, LDS và spill. Giảm 10% riêng Global tại 128K tiết kiệm khoảng 36 ms/chunk. Đo lại chunk 512 của gateway trước khi triển khai.
3. **Decode dài**. Global tăng 5,65 ms khi chuyển 32K → 128K adaptive, gần bằng toàn bộ mức tăng. Thử giảm số giá trị sống đồng thời của wave Q4 để xuống ≤84 VGPR và so cả chi phí reduce. Với fixed, ưu tiên P9-08 giữ thứ tự cộng V. Không đổi mặc định nếu chưa kiểm KL, PPL, top-1 và needle trên holdout.
4. **Kiểm chứng**. Dùng A/B xen kẽ với prompt nạp đủ, kiểm trace 52 layer, vòng SWA và biên split, Wave64 và zero spill. Các mức tiết kiệm giả định trên là dự toán.

## DFlash greedy với prompt ngắn

Cùng binary, adaptive split, capacity 8.192, chunk 512, tối đa 128 token. Mỗi dòng một lượt. Cả sáu chuỗi DFlash khớp greedy target tương ứng.

| Prompt | Token sinh | Target token/s | Block 16 | Block 8 | Adaptive | Nhận draft adaptive | Đỉnh adaptive MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 98 | 44,17 | 80,85 | 89,65 | 86,78 | 40% | 16.256 |
| B | 128 | 44,12 | 29,29 | 40,46 | 48,37 | 27% | 16.264 |

Ở A, verify chiếm 882,55/1.117,72 ms decode adaptive. Ở B có 48 bước bypass, block 16 cố định chậm hơn target. Ưu tiên đo thời gian verify trên mỗi token được nhận và giữ cơ chế bypass. Hai prompt chưa đủ để chọn một block cố định cho mọi yêu cầu.

## Tái lập

Chạy từ gốc repo. CSV có 12 cấu hình × 54 dòng, layer −1 và 52 là đầu vào và đầu ra. Các cột thời gian dùng µs. `total_us` gồm cả các bước phụ. Sắp theo Dispatch_Id vì rocprofv3 có thể xuất dòng đảo thứ tự. Tool kiểm tên kernel cho từng bước.

```bash
unset HSA_OVERRIDE_GFX_VERSION
run=$(mktemp -d)
tools/compare-layers.sh "$run/ab"
.venv/bin/python -m tools.compare_layers "$run/ab" > "$run/replay.csv"
cmp "$run/ab/layers.csv" "$run/replay.csv"
for ids in 200000,40,104,324,10733,159276,1556,198 200000,135407,45404,2830,12077,7399,2469,25794,30309,26; do
  build-native-hip/muse-run --model .local/glimmer-target.mi50 \
    --assistant .local/glimmer-assistant.mi50 --capacity 8192 --chunk 512 \
    --max-tokens 128 --adaptive-split-k --draft-block adaptive --ids "$ids" --bench-dflash
done
```

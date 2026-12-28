# MI50 · Một coding agent với context dài

T1 · 28/12/2026 · Nền `4e85962`, gfx906 Wave64 60 CU, cap 178 W. Các thử nghiệm hiệu năng dùng grouped W4A8, Global Q4, `--adaptive-split-k`, không adapter hay drafter. Giữ đường fixed và thứ tự cộng. [Dữ liệu](mi50-single-agent.json).

## Phần nào nhanh hơn

| Phép đo | Trước | Sau | Thay đổi |
|---|---:|---:|---:|
| Mã nguồn 32K nạp đủ, prefill token/s | 449,08 | 450,32 | +0,28% |
| Cùng prompt, decode token/s | 38,64 | 38,97 | +0,85% |
| Vị trí 128K, prefill ms/chunk 512 | 2.323,42 | 2.288,75 | −1,49% |
| Vị trí 128K, decode token/s | 32,23 | 32,71 | +1,47% |
| Vị trí 128K, kernel Global decode layer 3 µs | 618,78 | 576,75 | −6,79% |

32K đo một lượt A và B bằng JSONL `--serve`, capacity 33.792, chunk 512. Dùng tokenizer Meta cho mã nguồn tại commit nền, ghép `engine.hpp`, `muse_run.hip.cpp`, `wave_attention.hpp`, `prefill_attention.hpp` bằng xuống dòng. Cắt đầu vào cho vừa 32.768 ID kể cả câu hỏi review ở cuối. Cả 128 ID sinh greedy đều trùng, VRAM 14.580 MiB. Chênh lệch nhỏ, cần thêm prompt và lượt lặp để ước lượng độ ổn định.

128K là probe KV trung tính, capacity 131.584. Mỗi pha chạy A/B/B/A, mỗi tiến trình đo 128 bước decode hoặc hai chunk sau warmup. Không profiler. B là bản thay hai kernel trước khi thêm kiểm tra đối chiếu và xử lý sửa cuối prompt. Các lượt đo này không bao gồm chi phí HTTP, tokenization hay nạp trọng số. Chạy lại với hai binary riêng bằng các lệnh sau.

```bash
unset HSA_OVERRIDE_GFX_VERSION
for mode in tg pp; do
  for binary in "$before" "$after" "$after" "$before"; do
    opts=()
    if [[ $mode == pp ]]; then opts+=(--probe-prefill); fi
    "$binary" --model .local/glimmer-target.mi50 --adaptive-split-k \
      --capacity 131584 --chunk 512 --probe-pos 131072 --max-tokens 128 "${opts[@]}"
  done
done
```

## Tận dụng đường chuyển byte của gfx906

Trong [WaveQ4](../../src/wave_attention.hpp), mỗi word có 8 mã 4 bit. Lọc các nibble chẵn bằng `word & 0x0f0f0f0f`, các nibble lẻ bằng `(word >> 4) & 0x0f0f0f0f`. Chọn byte bằng `v_cvt_f32_ubyte0..3` khi chuyển sang FP32. Vẫn duyệt chiều 0..15 theo thứ tự cũ, không lượng tử lại Q, K hay V. Hai Q head dùng chung kết quả. Chỉ dùng cho nhánh hai head, vì thử trên một head tại 2K làm tăng độ trễ.

Đếm tĩnh ISA kernel Q4 hai head cho thấy `v_bfe_u32` giảm từ 73 xuống 1. Có 24 lệnh chuyển cho mỗi vị trí byte. VGPR từ 120 lên 123, cùng trần 8 wave/CU. [muse-kv-q4](../../src/kv_q4.hip.cpp) kiểm từng byte của m, l, o trước reduce so với một head ở các biên split đến 1M.

## Prefill FA2

[Kernel](../../src/prefill_attention.hpp) mở tám vòng xử lý cặp khóa ở tile Q4 đủ 64 khóa để giảm cập nhật địa chỉ LDS và nhánh vòng lặp. Mỗi cặp vẫn cập nhật peak, sum và V theo thứ tự cũ. Tile có mask, SWA và verify ngắn giữ nguyên. Thử bố trí LDS nhóm 4 phần tử, đổi phép max và mở vòng giải mã K/V riêng không cho mức cải thiện đáng giữ. Mở 8 cặp cho kết quả gần 16/32 cặp với thân vòng lặp ngắn hơn.

`muse-attn --bench-verify` đo cả attention và reduce trên dữ liệu ngẫu nhiên, so từng byte đầu ra với vòng lặp cũ trong cùng binary. Đơn vị µs, p50 của 40 lượt.

| Vị trí | M | Cũ | Mới |
|---:|---:|---:|---:|
| 32.768 | 129 | 8.091,18 | 7.903,82 |
| 32.256 | 512 | 30.979,84 | 30.185,20 |
| 131.072 | 512 | 123.365,36 | 120.175,38 |

Cả hai dùng 63 VGPR, 32 KiB LDS, không spill. Kết quả này chỉ so hai cách thực thi adaptive. Chưa dùng làm căn cứ chuyển mặc định từ fixed sang adaptive.

## Sửa phần cuối prompt

Với cùng workspace và phiên target liên tục, gọi N là số ID đã ghi KV, C là chunk. Thử giữ P = floor((N−1)/C) × C. Chỉ áp dụng nếu P > 0, prompt mới dài hơn P, P ID đầu trùng, cùng PrefixKey và mọi chunk trước P đều đủ C token. Như vậy phần giữ lại đi qua cùng lịch prefill như chạy lạnh.

Ring có 2.048 + C slot hoặc chứa toàn bộ capacity. Do N−P ≤ C, 2.048 khóa trước P vẫn còn trong ring khi quay lại P. KV Global đọc theo vị trí tuyệt đối. Hủy logits cuối, trạng thái lấy mẫu và graph cũ, rồi ghi đè từ P. Không sao chép KV, không cấp phát thêm VRAM. Chỉ bật trên `--serve` không assistant và tắt cả hai tầng cache. Reset, đổi phiên, khác key hoặc lịch không hợp lệ sẽ đi theo xử lý cũ.

Đo bằng `.venv/bin/python -m tools.bench_tail --prefix 8192`. Phép đo dùng cùng một tiến trình, so prompt sửa cuối với chính prompt đó sau reset. Độ trễ đầu tiên tính từ engine. Bỏ qua prefill lại chỉ hữu ích với sửa đổi trong đoạn cuối đủ điều kiện. Nếu agent thay system prompt, đổi phần đầu file hay thường phân nhánh xa, nên giữ cache nhiều phiên.

Trên MI50, sửa câu hỏi sau 8.192 ID mã nguồn còn 12 ID cần prefill. TTFT giảm từ 15.832,08 xuống 97,77 ms (161,93× trong trường hợp này), khớp toàn bộ 32 token greedy. Không suy rộng tỷ lệ này cho prompt nạp lần đầu hoặc tốc độ decode.

## Kiểm tra sai số

- Fixed với 10 ID fixture VI, 51 tệp dump gồm logits và metadata trước/sau giống nhau từng byte. `tools.verify_gpu_trace` đối chiếu CPU SWA BF16 với GPU SWA FP16 vẫn cho top-1 8/9, cosine 0,99324 và cùng top-1 cuối 51986. Chênh lệch CPU/GPU có sẵn ở bản nền.
- `muse-run --test-dflash` qua kiểm tra greedy, vòng SWA và chuyển block. `muse-kv-q4` chạy đủ 40 cấu hình. ISA 10/10 nhóm Wave64, zero spill.

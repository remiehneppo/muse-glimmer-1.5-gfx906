# Trace từng layer trên MI50

Dùng hướng dẫn này khi tốc độ giảm theo độ dài prompt hoặc sau khi thay kernel. [Báo cáo gốc](results/mi50-layers.md) và [CSV](results/mi50-layers.csv) cho phép phân tích ngay mà không cần GPU. Mốc đo là `58bc374`, công cụ ở `c4fdc38`.

[So sánh fixed và adaptive trên 52 layer](results/mi50-layers-ab.md) · [CSV](results/mi50-layers-ab.csv) · [Script đo hai lịch](../tools/compare-layers.sh).

## 1. Chọn đúng phép đo

| Câu hỏi | Phép đo |
|---|---|
| Layer nào chậm và dùng tài nguyên gì? | Trace kernel và hai lượt bộ đếm bên dưới. `--profile-decode` đo riêng layer 0 và 3 rồi ngoại suy, không đủ để phát hiện layer bất thường. |
| Đổi kernel có làm sai kết quả? | [Trace số học grouped](BUILD.md#kiểm-tra-thành-phần-cpu--trace-grouped) với `tools.verify_gpu_trace`, kiểm tra attention và kiểm định P9-04 cho adaptive. |
| Người dùng có nhận kết quả nhanh hơn? | Đo lại không profiler với prompt nạp đủ, cùng ID, chunk, số bước, cờ và trạng thái cache. So TTFT, prefill, decode p50/p95 và ID đầu ra. |

## 2. Thu dữ liệu

Từ thư mục gốc, dùng MI50 rảnh, không chạy song song hai benchmark. Giữ cùng VBIOS, giới hạn điện và phiên bản ROCm giữa A và B. Lưu commit, diff nếu có, tham số và trạng thái thiết bị bên cạnh mỗi lần đo.

```bash
unset HSA_OVERRIDE_GFX_VERSION
cmake --build build-native-hip -j
rocprofv3-avail list --pmc
run=$(mktemp -d)
git rev-parse HEAD > "$run/commit"
rocm-smi > "$run/gpu.txt"
tools/profile-layers.sh "$run/fixed" .local/glimmer-target.mi50
.venv/bin/python -m tools.profile_layers "$run/fixed" > "$run/replay.csv"
cmp "$run/fixed/layers.csv" "$run/replay.csv"
```

[Script](../tools/profile-layers.sh) tạo thư mục mới, chạy 3 vị trí × 2 pha × 3 lượt. `32768pptrace/log`, `32768pppmc/log` và `32768ppALU/log` là ví dụ cho prefill 32K. Tìm CSV gốc bên trong thư mục tên máy. Nếu lệnh dừng, xem log của lượt cuối rồi chạy lại trong thư mục mới để tránh ghép nhầm CSV.

- `pp` gọi `--probe-prefill` tại pos với chunk 128. Hai forward sau warmup dùng cùng vị trí. `tg` đo bốn bước sau warmup từ pos+1 đến pos+4. Prefix dùng KV trung tính. 128K ở đây là vị trí bắt đầu, không phải thời gian nạp toàn prompt.
- `trace` lấy thời gian mỗi dispatch. `pmc` đo wave, số lệnh VALU và yêu cầu đọc TCC. `ALU` đo VALUBusy, VALUUtilization và MemUnitBusy. Dùng thời gian từ trace vì thu counter có thể làm thay đổi lịch chạy.
- [Bộ tổng hợp](../tools/profile_layers.py) tìm các lần embedding cuối, ghép theo Dispatch_Id giữa ba lượt, kiểm tên kernel rồi gán bước theo thứ tự. Mỗi forward cố định có 538 dispatch prefill hoặc 590 dispatch decode. Kết quả có 3.384 dòng sau khi lấy trung bình. Nếu đổi fusion, graph, split, LoRA, assistant hoặc adaptive, kiểm tra lại trace thô và cập nhật `stages()` cùng [test](../tests/test_profile_layers.py). Các GEMV trùng tên được nhận diện theo vị trí nên phải kiểm cả thứ tự projection.

## 3. Lần theo đường đi của một token

Trong [engine.hpp](../src/engine.hpp), prefill đi qua `forward_chunk`. Decode đi qua `run_decode_device_step`, khi tạo graph hoặc chạy trực tiếp dùng `enqueue_decode_step`. Graph replay lặp lại các kernel đã ghi. Xem [lịch split](../src/attention.hpp) trước khi so hai độ sâu.

| Thứ tự trong CSV | Công việc và vị trí cần kiểm tra |
|---|---|
| −1 · embed → 0 · input_norm | Tra embedding, RMSNorm và chuẩn bị A8. |
| qkvg → kv_write | Chiếu Q/K/V/gate, chuẩn hóa Q/K, RoPE cho SWA, ghi KV. Kiểm vòng SWA và layout Global Q4. |
| attention → reduce | `attend` chọn [prefill_attention hoặc ordered_attention](../src/prefill_attention.hpp) hay [wave_attention](../src/wave_attention.hpp) cho adaptive nhiều split. Gộp partial khi có nhiều split. |
| a8 → out → pre_ffn | Lượng tử hóa đầu ra attention sau gate, chiếu O, norm và cộng residual, chuẩn bị FFN. |
| gate_up → swiglu1 nếu có → swiglu → down → res_norm | FFN và residual. Norm đầu layer kế tiếp thường đã gộp trong res_norm nên phải kiểm cả layer trước. |
| 52 · đầu ra | Prefill chạy final_norm, lm_head, softcap. Decode greedy chạy lm_head, greedy, advance. −1 và 52 là nhãn ngoài 52 block. |

Layer 3, 7, …, 51 là Global, các layer còn lại là SWA. Chỉ so các layer cùng loại, cùng pha và cùng vị trí. Trace không tách được các phép toán đã gộp trong một kernel.

## 4. Tìm bước gây chậm

Ví dụ dưới đây in toàn bộ bước của layer 3, sau đó xếp hạng phần tăng thời gian từ 32K lên 128K. Thay đường dẫn bằng CSV vừa đo, đổi `tg` sang `pp` hoặc chọn layer khác ở hai đối số cuối.

```bash
.venv/bin/python - docs/results/mi50-layers.csv tg 3 <<'PY'
import csv, sys
from collections import defaultdict
path, mode, layer = sys.argv[1:]
totals = defaultdict(float)
with open(path) as stream:
    for r in csv.DictReader(stream):
        if r["mode"] != mode:
            continue
        pos, us = int(r["pos"]), float(r["us"])
        totals[pos, r["kind"], r["stage"]] += us
        if pos == 32768 and r["layer"] == layer:
            print(r["stage"], us, "us", r["blocks"], "blocks",
                  r["valu_busy"], "% VALU", r["mem_busy"], "% MemUnit")
for key in sorted({(k, s) for _, k, s in totals},
                  key=lambda x: totals[(32768,) + x] - totals[(131072,) + x])[:5]:
    print(*key, round((totals[(131072,) + key] - totals[(32768,) + key]) / 1000, 3), "ms")
PY
```

Kết quả mẫu đứng đầu là Global Attention, thêm 25,973 ms/token decode hoặc khoảng 671 ms/chunk prefill. Để so A/B cùng vị trí, chạy truy vấn trên hai CSV và so tổng theo cùng khóa mode, pos, kind, layer, stage. Nếu một layer lệch riêng lẻ, kiểm tra từng lần lặp trong trace gốc, biên cửa sổ, kích thước grid, lần capture graph và kernel trước đó trước khi sửa toàn bộ model.

## 5. Khoanh vùng thành phần và kiểm chứng

| Dấu hiệu | Giả thuyết cần thử |
|---|---|
| VALU thấp, active_lanes cao, ít block | Lưới thiếu việc. SWA decode có 32 block trên 60 CU. Đối chiếu blocks, waves, vgpr, sgpr và lds. Tỷ lệ lane hoạt động không đo số CU đang bận. |
| Nhiều block, VALU và GB/s đều thấp | Kiểm chuỗi phụ thuộc, vòng lặp, barrier và LDS. Thay riêng kích thước tile V, đo lại cả thời gian reduce. Các counter này chưa chứng minh số chu kỳ chờ. |
| VALU cao, MemUnit thấp | So valu_inst trên cùng số query/key hữu ích và số lần giải mã. Theo dõi VGPR, LDS và spill khi tăng TileQ. |
| MemUnit cao | Tính GB/s đọc bằng read_bytes / us / 1000. Đối chiếu dung lượng hữu ích và kernel cùng kiểu truy cập. MemUnitBusy gồm cả chờ và cache. |
| Tổng GPU ổn định, thời gian đầu cuối tăng | So tổng us với khoảng từ dispatch đầu đến cuối cùng bước. Kiểm khoảng trống, graph recapture và sao chép bằng `rocprofv3 --kernel-trace --hip-trace --memory-copy-trace` ở lượt riêng. Đối chiếu CLI, `--serve` rồi gateway để tách thời gian xếp hàng, token hóa và truyền dữ liệu. |

Thay một yếu tố mỗi lần, chạy xen kẽ A/B và lưu phân bố thay vì chỉ lấy lượt nhanh nhất. Với 32K, báo cả prefill toàn prompt và chi phí 2.048 token cuối chia bốn chunk 512. Để làm phép đo này, trace riêng `--serve --warmup --capacity 131584 --chunk 512` với [prompt và reset đã ghi](results/mi50-long-q4.md), tìm bốn forward cuối trước decode theo embedding, xác nhận mỗi forward có 52 kernel attention. Đừng đưa trace serve vào parser probe. Khi so llama.cpp, ghi rõ loại trọng số, KV, batch, số bước và profiler như [đối chứng 32K](results/mi50-layers.md#đối-chiếu-trực-tiếp-trace-32k).

# P20 · Auto trên MI50 sau khi giới hạn số lượt thử

T3 · 30/12/2026 · [CSV từng lượt](mi50-dflash-auto.csv) · [Chẩn đoán ban đầu](mi50-dflash-diagnosis.md) · [ADR-0004](../adr/ADR-0004-dflash-sampling.md)

Auto mới tăng 14,68% tốc độ decode so với Auto cũ trên 18 cặp prompt ngắn. So với target trên cùng snapshot, Auto chậm hơn 4,4% ở 8K và nhanh hơn 43,4% ở 256K. CLI và gateway trực tiếp giữ mặc định `--spec-draft-sampling off`. Riêng launcher 256K đã chọn probabilistic block 4 sau phép đo này. Để thử với assistant đã nạp và sampling Top-K từ 2 đến 64, dùng `--spec-draft-sampling auto --draft-block adaptive`.

## Thay đổi

- [Scheduler](../../src/speculative_scheduler.hpp) tính chi phí mỗi token bằng tỷ số hai trung bình trượt, một cho thời gian và một cho số token phát trong vòng. Bốn lượt đầu có trọng số bằng nhau, sau đó cập nhật với hệ số 0,25. Cách tính này giảm ảnh hưởng của từng vòng bị từ chối sớm. Giữ sáu khoảng context và cách ly hiệu chỉnh khi trace hoặc profile.
- Với sampling Auto, đo bước đơn rồi thử probabilistic 4 bốn vòng. Nếu thiếu lợi ích 5% so với bước đơn, thử thêm ba vòng Sample-and-Match 4. Nếu cả hai đều chậm, nghỉ 16 bước rồi thử lại từ 4. Chỉ xét cỡ lớn hơn khi số token phát trung bình đạt 70% cỡ hiện tại. Yêu cầu còn ít nhất 24 token để thử 8 và 128 để thử 16. Đây là ngưỡng thử nghiệm cho MI50. Chính sách greedy thuần và các block cố định giữ nguyên.
- [Sampling trên GPU](../../src/sampling_kernels.hpp) áp dụng softcap trong lượt đọc logits của Top-K, bỏ một lượt ghi rồi đọc lại toàn bộ logits. Chi phí softcap chuyển từ `verify_ms` sang `target_sample_ms`, nên so tổng thời gian decode. [Phép kiểm HIP](../../tests/spec_sampling.hip.cpp) so từng điểm và ID ứng viên với hai kernel riêng, gồm đồng điểm và dữ liệu không hữu hạn.
- [Gateway](../../tools/serve_backend.py) xóa số liệu DFlash của lượt trước khi chạy target. Dashboard ưu tiên `tokens_per_cycle` và hiển thị số token phát qua verify, số bước đơn cùng lý do fallback. `verified_emitted + standalone_tokens = generated_tokens - 1` khi có đầu ra. Hai trường này loại token đầu tiên. `calibration_ms` tính các lần đo đầu tiên của từng phương án sau mỗi lần khởi tạo lại, bao gồm cả công việc sinh token. Đây chỉ là một phần thời gian thăm dò.

## Đối chứng trước và sau trên prompt ngắn

[Worker JSONL](../../tools/bench_dflash_auto.py) chạy một vòng ABBA, với A là `b426670`, B là bản mới. Mỗi worker chạy lần lượt ba prompt ngắn của [bài chẩn đoán](mi50-dflash-diagnosis.md), mỗi prompt dùng seed 906–908, prefix rỗng, chưa bật LoRA, lịch fixed. Mỗi cặp dùng cùng seed và prompt. Dòng `abba` trong CSV đo Auto, hai cột tốc độ là trung vị token/s. Cột cuối là trung bình nhân tỷ số từng cặp, không phải thương hai trung vị.

| Prompt | Auto cũ | Auto mới | Tỷ số ghép cặp |
|---|---:|---:|---:|
| 10 ID | 40,56 | 39,67 | 1,051× |
| Python | 51,09 | 55,40 | 1,136× |
| Tiếng Việt ATEM | 43,98 | 51,52 | 1,264× |

Trên 18 cặp, tốc độ decode tăng 14,68% theo trung bình nhân so với Auto cũ. Tổng TTFT và decode giảm từ 26,05 xuống 23,15 giây (11,15%). Trung vị `calibration_ms` giảm từ 401 xuống 80 ms. Trung vị của các giá trị p95 decode từng request tăng từ 38,36 lên 39,95 ms. Riêng 10 ID, seed 908 giảm từ khoảng 46,45 xuống 39,63 token/s, còn seed 907 tăng từ 40,56 lên 51,24. Auto thay đổi lịch và có thể thay đổi chuỗi sinh. Đây là ba prompt, chưa đủ để đổi mặc định toàn hệ thống.

## Đo riêng hai tối ưu GPU

Giữ Sample-and-Match với block 4, T=1 và chạy cùng quy trình ABBA. Mỗi thử nghiệm có 18 cặp, toàn bộ digest của chuỗi ID khớp trong từng cặp.

- Nhóm `epilogue` so bản nền với bản mới, tốc độ decode tăng 0,08% theo trung bình nhân. Giữ phần gộp softcap để bỏ một lần gọi kernel. Chưa có bằng chứng về lợi ích đáng kể cho tốc độ.
- Nhóm `graph` so bản mới với bản thử nghiệm lưu HIP Graph cho verify theo cỡ block trong từng request, dùng vị trí KV trên GPU. Tốc độ tăng 0,50%. Mức tăng nhỏ trên tập đo này nên chưa đưa bản thử nghiệm vào runtime. Các lệnh bên dưới chỉ tái lập các cấu hình có trong repository.

## Lượt nối tiếp trong worker

Nhóm `serve` trong CSV dùng một worker mỗi binary với `--serve`, LoRA mrfakename 0,75, adaptive Split-K, 1.024 MiB cache VRAM, chunk 512, capacity 262.144. Nạp 8K ID P17 rồi nối 39 ID và sinh 128 token. Tiếp tục tới 32K, lặp lại. Tất cả lượt dùng T=1, K=64, P=0,95, seed 906. So theo thứ tự cũ rồi mới, một lần mỗi binary. Không dùng kết quả này để ước lượng độ dao động.

| Prefix | Auto cũ (token/s) | Auto mới (token/s) | Hiệu chỉnh cũ / mới (ms) | Bypass cũ / mới |
|---|---:|---:|---:|---:|
| 8K | 34,95 | 39,39 | 1.121 / 405 | 96 / 48 |
| 32K | 34,74 | 44,84 | 1.364 / 329 | 80 / 32 |

## Khôi phục cùng snapshot từ 8K đến 256K

[Benchmark HIP](../../tools/bench_dflash_context.hip.cpp) nạp tăng dần các prefix thật từ P17. Với mỗi mốc, lưu một snapshot vào HBM2, khôi phục trước từng cấu hình, yêu cầu prefill lại 0 ID và kiểm tra vị trí KV assistant. Chạy lần lượt target, Sample-and-Match 4, probabilistic 4 và Auto adaptive. Cùng sampler, seed và LoRA như trên. Capacity 262.656 chừa chỗ cho 128 token đầu ra sau đúng 262.144 ID. Target chạy trong tiến trình đã nạp assistant. Tốc độ tính trên 127 bước decode sau token đầu, không tính lưu và khôi phục cache.

| Prefix | Target | Sample-and-Match 4 | Probabilistic 4 | Auto | Auto / target |
|---|---:|---:|---:|---:|---:|
| 8K | 40,10 | 33,46 | 38,59 | 38,33 | 0,96× |
| 32K | 38,32 | 28,81 | 32,94 | 40,04 | 1,05× |
| 88K | 35,74 | 38,70 | 44,78 | 43,18 | 1,21× |
| 128K | 32,69 | 62,09 | 58,64 | 54,01 | 1,65× |
| 256K | 27,41 | 34,11 | 48,40 | 39,30 | 1,43× |

Sample-and-Match khớp 640/640 ID target. Auto và probabilistic sinh chuỗi khác ở cả năm mốc. Các kết quả này đo tốc độ, chưa kiểm định phân phối đầu ra hay độ đúng nội dung. Từng mốc có một mẫu, khác cả độ dài và nội dung ở cuối prompt. Không suy ra cứ tăng context thì lợi ích tăng. Cỡ 4 cố định có thể thắng Auto khi một phương án vốn đã tốt.

Chi phí prefill cộng dồn của 5 phần là 1.264,53 giây. CSV lặp lại `suffix_prefill_ms` cho bốn chế độ dùng cùng snapshot, chỉ cộng một lần mỗi prefix. Với cache 256K đã sẵn sàng, Auto tiết kiệm khoảng 1,40 giây so với target ở riêng phần decode 128 token. Lợi ích này rất nhỏ nếu phải nạp lại toàn bộ prompt mỗi lần. Tập trên kiểm tra khôi phục L1 trong cùng tiến trình, chưa bao phủ đổi phiên qua L2, gateway HTTP, ảnh hoặc nhiều agent đồng thời.

## Cách tái lập

Lưu binary nền từ revision `b426670` trước khi build. SHA-256 bản nền dùng trong phép đo là `7c82d0b07dbdc51bced7058618489af92b7ae0f597f0f281a311c46b14df1c29`. Tạo prompt bằng [tools.p17_prompt](../../tools/p17_prompt.py). Xác nhận GPU rảnh, power cap 178 W. Chạy từ thư mục gốc.

```bash
unset HSA_OVERRIDE_GFX_VERSION
cmake --build build-native-hip --target muse-run bench-dflash-context spec-sampling-test -j4
.venv/bin/python -m tools.bench_dflash_auto .local/dflash-study/base
.venv/bin/python -m tools.bench_dflash_auto .local/dflash-study/base --mode greedy
M=$(.venv/bin/python tools/model_dir.py)
.venv/bin/python -m tools.p17_prompt --tokenizer "$M/target/tokenizer.json"
.venv/bin/python -m tools.bench_dflash_auto .local/dflash-study/base --prompt .local/p17/prompt.json
.venv/bin/python -c 'import json; print(",".join(map(str,json.load(open(".local/p17/prompt.json")))))' > .local/p17/prompt.ids
build-native-hip/bench-dflash-context "$M" .local/p17/prompt.ids 8192 32768 90112 131072 262144
```

Lệnh `--prompt` lặp theo thứ tự ABBA để đo thêm hai cặp phiên. Chạy `bench-dflash-context` với ít mốc hơn nếu chỉ cần kiểm tra nhanh. Khi thay các mốc, lịch chia đoạn prefill và số đo hiệu chỉnh giữa các lượt có thể thay đổi.

# DFlash-2 trên MI50 · Khi nào một vòng verify đáng chi phí?

T0 · Phân tích ngày 30/12/2026 trên `b426670` · [Số đo từng lượt](mi50-dflash-diagnosis.csv) · [ADR-0004](../adr/ADR-0004-dflash-sampling.md)

**Với preset 256K và request mặc định, engine chỉ dùng target để sinh token.** Khi bật sampling DFlash-2, hiệu quả phụ thuộc số token thực phát sau mỗi lần target xác minh cả block. Trên ba prompt ngắn, block 4 là điểm khởi đầu hợp lý để đo Sample-and-Match. Chưa đủ bằng chứng để chuyển mặc định hoặc áp dụng cho phiên 256K.

## Kiểm tra đường chạy trước khi đo tốc độ

Ở thời điểm đo, [launcher](../../tools/serve.sh) nạp assistant và chọn `temperature=1`, Top-K 64, Top-P 0,95, `--spec-draft-sampling off`. [Gateway](../../tools/server.py#L729-L739) nhận giá trị ghi đè từ request. [Coordinator](../../src/session_coordinator.hpp#L589-L616) kiểm tra [điều kiện sử dụng](../../src/spec_sampling.hpp#L24-L48) trước khi gọi scheduler.

| Tình huống | Tín hiệu cần đọc |
|---|---|
| Nhiệt độ dương, K=64, sampling draft tắt | `spec_fallback_reason=off`, nguồn target, 0 vòng. Trên prompt 10 ID, seed 906, nạp assistant làm VRAM báo cáo tăng từ 15.566 lên 17.298 MiB. |
| Greedy thật, nhiệt độ 0 hoặc K=1 | `spec_sampling_mode=off` vẫn có thể đi cùng `dflash_cycles>0`. |
| Nhiệt độ dương, K từ 2 tới 64 | `greedy` là Sample-and-Match với target vẫn lấy mẫu. `probabilistic` dùng phân phối Q và hiệu chỉnh khi từ chối. `auto` chọn theo chi phí. |
| Ảnh, thiếu assistant, chunk nhỏ, K ngoài miền sampling hoặc KV assistant lệch vị trí | Xem lần lượt `vision`, `no_assistant`, `chunk`, `top_k`, `unaligned` khi có thống kê. |

Đọc `muse_spec_sampling_info` và `muse_dflash_cycles` trên [metrics](../../tools/serve_backend.py#L573-L605) của lượt cuối, hoặc đối chiếu theo request trong JSONL. `dflash=true` cho biết đã vào luồng speculative. Kiểm tra thêm số vòng và `draft_source` để biết đã thực sự verify. [Thống kê](../../src/session_coordinator.hpp#L336-L356) đặt `spec_speedup` là null, cần chạy target đối chứng.

## Một vòng xử lý

1. [Prefill](../../src/engine.hpp#L2095-L2145) ghi hidden state sau các lớp 0, 12, 24, 36, 48, tương ứng đầu vào lớp 1, 13, 25, 37, 49 của [checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/config.json). [Assistant](../../src/dflash.hpp#L253-L292) chiếu các trạng thái này vào vòng KV BF16 2.048 vị trí. Khi serve, engine có thể bỏ phần đã hết hạn nếu checkpoint cho phép. Target sinh token neo đầu tiên.
2. [Scheduler](../../src/speculative_scheduler.hpp#L317-L410) chọn chạy đơn hoặc block B. [Drafter](../../src/dflash.hpp#L560-L679) chạy 5 lớp W4A16/BF16 trên token neo và B−1 mask, dùng chung embedding và LM-head với target. [Selector](../../src/dflash_kernels.hpp#L660-L757) chấm lại 16 ứng viên mỗi vị trí theo token trước.
3. [Verify](../../src/engine.hpp#L2282-L2376) ghép ID trên GPU, chạy cả B hàng qua 52 lớp target grouped W4A8, Global Q4. Attention giữ phân hoạch của decode, kể cả khi block cắt qua biên đổi lịch. Greedy thật dùng argmax hợp nhất. Khi sampling, GPU tính phân phối target theo hàng và [xác định prefix](../../src/spec_sampling.hpp#L98-L147). Host lấy kết quả nhỏ sau đồng bộ stream.
4. [Vòng sinh](../../src/speculative_scheduler.hpp#L506-L561) phát prefix được nhận và token sửa đầu tiên hoặc token thưởng, giới hạn theo EOS, callback và ngân sách. [Commit](../../src/engine.hpp#L2377-L2415) cập nhật RNG, khôi phục slot SWA nếu cần và chỉ ghi phần KV hợp lệ vào assistant. Từ chối sớm vẫn trả chi phí tính cả block.

## Dữ liệu ngắn trên MI50

Trung vị token/s decode của ba seed 906–908, nhiệt độ 1, K=64, P=0,95. Từng cột là một prompt. Mỗi cấu hình dùng một worker riêng, reset prefix từng lượt, không trace hay profile. Tốc độ tính sau token đầu, chưa tính TTFT. Cỡ block là mức yêu cầu, scheduler có thể giảm ở đuôi.

| Cấu hình | 10 ID tiếng Việt | ATEM Python | ATEM tiếng Việt |
|---|---:|---:|---:|
| Target đơn | 43,35 | 42,19 | 42,12 |
| Assistant đã nạp, sampling draft tắt | 43,28 | 42,09 | 42,06 |
| Sample-and-Match 4 | 41,03 | 60,10 | 53,12 |
| Sample-and-Match 8 | 29,42 | 49,96 | 38,15 |
| Sample-and-Match 16 | 22,28 | 38,38 | 27,83 |
| Probabilistic 4 | 43,11 | 65,57 | 57,77 |
| Probabilistic 8 | 26,94 | 79,50 | 40,35 |
| Probabilistic 16 | 25,26 | 38,91 | 37,37 |
| Auto adaptive | 40,53 | 51,08 | 43,98 |

Trên Python, Sample-and-Match 4 giảm tổng TTFT và decode từ khoảng 1,86 xuống 1,45 giây dù TTFT tăng khoảng 28 ms. P95 decode do engine báo tăng từ 23,74 lên 39,99 ms. [Cách tính](../../src/speculative_scheduler.hpp#L551-L556) chia thời gian vòng cho số token phát, nên cần đo thêm khoảng cách sự kiện SSE để đánh giá độ mượt.

Ở nhiệt độ 0, trung vị target là 44,15 / 42,94 / 42,89 token/s theo cùng thứ tự cột. Adaptive đạt 37,12 / 48,00 / 50,21 và block 4 đạt 44,04 / 57,80 / 59,84. Đổi nhiệt độ thay đổi hành vi sinh. So sánh trong cùng chế độ. Probabilistic và Auto có thể đi theo chuỗi khác dù cùng seed, nên các con số chỉ dùng để sàng lọc.

## Vì sao có lần chậm hơn?

Gọi C là chi phí một vòng verify, gồm cả draft và commit, t là thời gian target đơn sinh một token, E là số token thực phát từ các vòng verify chia cho số vòng. Điều kiện gần đúng là **E > C/t**. Khi có bước đơn riêng hoặc prefill dài, so thêm tổng thời gian thực tế. Số token đã nhận càng xa đầu block càng ít giá trị nếu vị trí trước đó thường bị từ chối.

[Profile HIP](../../src/engine.hpp#L2357-L2376) trên prompt 10 ID, seed 906, Sample-and-Match. Đơn vị ms/vòng. C là tổng các pha đo được chia số vòng, có cả commit phần đuôi của decode, không bao gồm prefill hoặc toàn bộ chi phí host. Dùng t = 721,86 / 31 = 23,29 ms từ target cùng seed.

| B yêu cầu | Vòng ở 4/8/16 | Forward + head + selector của assistant | Verify target | Lấy mẫu target | Commit + rollback | C | C/t | E |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 20/0/0 | 7,26 | 29,32 | 0,86 | 1,11 | 38,54 | 1,66 | 1,45 |
| 8 | 1/19/0 | 10,42 | 41,73 | 1,05 | 1,06 | 54,26 | 2,33 | 1,45 |
| 16 | 1/3/15 | 12,82 | 56,29 | 1,66 | 1,02 | 71,78 | 3,08 | 1,53 |

- **Block 4** có 9 draft nhận trên 60 đề xuất, phát 29 token qua 20 vòng và 2 bước đơn ở đuôi. `tokens_per_cycle` là 29/20. `dflash_mean_tokens_per_cycle` là 31/20 vì [tính cả bước đơn](../../src/engine.hpp#L2481-L2491). Verify chiếm 76% tổng pha, khoảng 71% thời gian decode có profile. Muốn hòa vốn với E=1,45, C phải xuống khoảng 33,8 ms. Loại toàn bộ 0,26 ms selector và 0,004 ms rollback vẫn thiếu hơn 4 ms.
- **Python cùng seed** đạt E=2,82 ở block 4, vượt ngưỡng 1,69. Probabilistic 8 dao động 53,44–98,65 token/s qua ba seed. Tỷ lệ chấp nhận của Sample-and-Match phụ thuộc xác suất target rút trúng lựa chọn cao nhất của assistant. Với probabilistic, xác suất nhận tại một vị trí là tổng min(P,Q) trên các token. Hai cách này có thể cho kết quả khác nhau ngay cả khi dùng chung trọng số.
- **Context dài** làm verify đắt hơn. Trong [probe P14](mi50-p14.md#prompt-lookup-và-dflash-2-tại-vị-trí-dài), cùng 11 vòng và 52 draft nhận, [verify](mi50-p14-speculation.jsonl) tăng từ 1.303 ms ở 128K lên 2.031 ms ở 256K. Hệ số tăng tốc decode giảm từ 1,32× xuống 1,08×. Đây là KV tổng hợp với đuôi 2.048 ID thật và đầu ra lặp. P14 đã loại một đường FA2 nhanh hơn vì sai ID tại 256K. Cần giữ lịch cộng FP32 của [decode](../../src/engine.hpp#L856-L887) khi tối ưu.

### Hai chính sách thích ứng

[Adaptive](../../src/speculative_scheduler.hpp#L18-L92) khởi đầu ở 16, dùng trung bình trượt tỷ lệ nhận, cần ít nhất hai vòng trước chuyển cỡ và có thể bỏ qua 8 bước ở cỡ 4. [Auto](../../src/speculative_scheduler.hpp#L143-L253) khi sampling đo ms/token, thử cả hai selector ở các cỡ cho phép theo sáu khoảng context, dùng ngưỡng chuyển 5%. Sau hai lần chậm, nó nghỉ 16 bước rồi xóa ước lượng các phương án draft của khoảng đó và đổi thứ tự thử. Lịch sử có thể truyền giữa các prompt khác hẳn nhau khi sampler giống nhau. Trace và profile cô lập bộ hiệu chỉnh, đồng thời có thể thay đổi cách chạy HIP Graph.

Ở ba lượt Python Auto, 377–429 ms được ghi là hiệu chỉnh và có 16–32 bước bypass trong 63 bước decode. Thời gian này đã sinh token, không được trừ toàn bộ như chi phí thừa. [Bước đơn khi có assistant](../../src/engine.hpp#L2213-L2251) vẫn gọi `forward_chunk` để thu tap và cập nhật KV. Vì vậy giá target mà Auto học có thể cao hơn target riêng chạy graph decode. Auto cũng đồng bộ sau commit để đo thời gian.

## Các engine khác xử lý DFlash-2 ra sao

[Meta, Muse Glimmer 1.5](https://dev.meta.ai/docs/muse-glimmer/spec-decode) dùng 16 vị trí gồm một token neo và 15 token đề xuất. Vì thế vLLM và llama.cpp đặt 15, SGLang đặt 16. Trong thử nghiệm của Meta, block ngắn hơn chậm hơn, nhiệt độ 0 có lợi nhất, nhiệt độ 1 giảm tỷ lệ chấp nhận và riêng vLLM với NVFP4 chạy chậm hơn khi bật assistant. Đây là bằng chứng về sự phụ thuộc vào backend và chế độ lấy mẫu. Các ví dụ vLLM/SGLang dùng BF16, llama.cpp dùng GGUF. Không thể lấy kết quả đó làm ngưỡng cho MI50 với target W4A8 và assistant W4A16/BF16.

| Engine | Cách triển khai | Điều đáng thử trên MI50 |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/common/speculative.cpp#L1724-L1849) | Draft cả block một lượt, sau đó duyệt các ứng viên phụ thuộc token trước. Nếu đặt `p_min`, có thể dừng trước vị trí có xác suất lớn nhất thấp hơn ngưỡng. Ở chế độ xác suất, truyền Q cho verifier. | Dùng ngưỡng này làm đối chứng đơn giản để cắt đuôi trước verify. Đã trả đủ chi phí draft nên chỉ có lợi nếu target thực sự chạy ít hàng hơn. |
| [vLLM DFlash2](https://github.com/vllm-project/vllm/blob/0389dcf6aa53a359538b4a282632cda9d862079f/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py#L20-L113) | Kernel Triton duyệt ứng viên trên GPU, lưu điểm của hàng thực tế đã dùng. [Nhánh adaptive](https://github.com/vllm-project/vllm/blob/0389dcf6aa53a359538b4a282632cda9d862079f/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py#L210-L264) có thể dùng điểm đó để dự báo khả năng chấp nhận. | Giữ Q thật cho rejection sampling. Đo giá trị dự báo của điểm selector theo vị trí trước khi đầu tư tối ưu kernel. |
| [SGLang](https://github.com/sgl-project/sglang/blob/6af44a321b9abc1199461f1805ef71d3927eb194/python/sglang/srt/speculative/dflash_worker_v2.py#L1122-L1194) | Tùy chọn dùng bộ lập lịch verify với [xác suất chấp nhận có điều kiện](https://github.com/sgl-project/sglang/blob/6af44a321b9abc1199461f1805ef71d3927eb194/python/sglang/srt/speculative/online_acceptance_estimator.py#L1-L23) theo vị trí và max Q, hiệu chỉnh bằng kết quả xác minh. [Chế độ compact](https://github.com/sgl-project/sglang/blob/6af44a321b9abc1199461f1805ef71d3927eb194/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L322-L365) tránh lập kế hoạch khi rút ngắn vẫn chạy cùng cỡ graph. | Chỉ chọn giữa các kích thước có chi phí khác nhau đã đo được. Với sampling, không dùng xác suất của chính token vừa rút để quyết định giữ token ấy vì có thể gây lệch phân phối. |

### Thử tách độ dài draft và verify trên MI50

Bản dựng tạm chỉ thay đối số thứ ba của [draft_block_async](../../src/engine.hpp#L2299) từ `cur_block` thành 16. Giữ nguyên số hàng target, cách chọn prefix và giảm cỡ ở đuôi. Thử nghiệm này kiểm tra lợi ích của việc cho assistant nhìn đầy đủ block hai chiều, chưa triển khai bộ dự đoán động.

| Draft / verify tối đa | 10 ID | Python | Tiếng Việt |
|---|---:|---:|---:|
| 4 / 4 | 41,03 | 60,10 | 53,12 |
| 16 / 4 | 35,45 | 54,29 | 43,56 |
| 8 / 8 | 29,42 | 49,96 | 38,15 |
| 16 / 8 | 27,97 | 49,46 | 36,10 |

Cùng Sample-and-Match, nhiệt độ 1, đơn vị token/s. Trên Python, 16/4 nâng trung vị E từ 2,44 lên 2,52 nhưng chi phí draft tăng nhiều hơn phần tiết kiệm được. 16/8 chỉ chênh khoảng 1% so với 8/8 trên Python, chưa đủ để kết luận khác biệt ổn định. Cả 24 lượt thử, gồm 6 lượt greedy thật, khớp ID target. Không đưa thay đổi vào runtime.

## Phiên nối tiếp có LoRA

Nạp 8.192 ID thật đầu của P17, sinh một token. Gửi 8.231 ID đầu của P17 trong cùng phiên, chỉ forward thêm 39 ID và sinh 128 token. Dùng `--capacity 262144 --chunk 512 --adaptive-split-k --warmup --adapter mrfakename --adapter-strength .75 --kv-cache-vram-mib 512 --kv-cache-checkpoint-tokens 32768 --kv-cache-min-tokens 512`. Nhiệt độ 1, K=64, P=0,95, seed 906. Đây là completion trên mã và tài liệu, khác prompt ATEM. Capacity 256K không đồng nghĩa đã chạy ngữ cảnh dài 256K.

| Chế độ | Vòng verify | E | Token/s | TTFT + decode lượt nối (ms) | ID so với target |
|---|---:|---:|---:|---:|---|
| Target | 0 | — | 40,01 | 3.349,64 | Mốc |
| Sample-and-Match 4 | 86 | 1,45 | 32,75 | 4.059,71 | Trùng 128 ID |
| Probabilistic 4 | 62 | 2,05 | 46,09 | 2.937,81 | Khác |
| Auto adaptive | 16 | 1,88 | 34,85 | 3.825,80 | Khác |

Profile riêng cho Sample-and-Match 4 khớp cùng 128 ID, 32,74 token/s. Mỗi vòng mất khoảng 44,42 ms, gồm 34,39 ms verify target, 8,11 ms cho assistant tạo đề xuất, 0,86 ms lấy mẫu target, 1,06 ms commit và 0,014 ms rollback. Verify chiếm 76,2% thời gian decode. Điểm hòa vốn tăng lên 1,78 token/vòng, cao hơn 1,45 thực đo.

Auto ghi nhận 96 bước bypass và 1.125 ms hiệu chỉnh. Chỉ 30/127 token sau token đầu đến từ vòng verify. Dùng `dflash_mean_tokens_per_cycle` sẽ ra 7,94 thay vì 1,88 và dẫn tới kết luận sai. Lượt nạp 8K ban đầu mất 15,87 giây với target, 16,15 giây với probabilistic. Cộng cả hai lượt, mức giảm thời gian của probabilistic chỉ còn khoảng 0,7%.

**Đổi nhiệt độ trong cùng phiên.** Khi sampling draft tắt, gửi prompt Python ở nhiệt độ 1, sinh 6 ID, sau đó nối 6 ID này và chuyển sang nhiệt độ 0. Engine tái sử dụng 169 ID nhưng báo `unaligned` và không verify. Lượt đầu đã reset assistant khi đi đường target. Gửi lại với `reset=true` chạy được 5 vòng nhưng phải prefill cả 170 ID. TTFT tăng từ 23,45 lên 399,31 ms. Với mỗi lịch, digest khớp target chạy cùng lịch. Ngay cả target đơn cũng sinh hai chuỗi khác nhau giữa nối và reset khi [chia chunk khác nhau](../SESSION_CACHE.md). Vì vậy không nên tự động xóa prefix chỉ để bật DFlash.

## Thứ tự thử nghiệm tiếp theo

1. **Chọn theo chi phí và ngân sách đầu ra.** Giữ mặc định theo [P20](mi50-p20.md). Nếu yêu cầu giữ nguyên chuỗi của target ở T=1, thử `--spec-draft-sampling greedy --draft-block 4` trên workload cụ thể. Nếu chấp nhận thay đổi chuỗi theo seed, đối chứng `probabilistic` 4 và 8 trên nhiều seed và kiểm định phân phối. Khi chỉ phục vụ sampling với draft tắt, `--no-assistant` của launcher giải phóng VRAM nhưng sẽ mất khả năng chạy DFlash cho lượt greedy.
2. **Giảm thăm dò tốn kém.** Đo chi phí mỗi cỡ theo context và số token còn lại, đối chiếu cả target thuần và bước bypass. Ước lượng số token kỳ vọng bằng 1 cộng tổng xác suất chấp nhận liên tiếp đến từng vị trí. Chọn phương án có ms/token thấp nhất kèm biên an toàn, kể cả chạy đơn. Chỉ thử cắt verify động khi dự báo có thể bù chi phí draft và đồng bộ. Đánh giá trên các chuỗi lượt xen kẽ để phát hiện Auto mang quyết định không phù hợp từ prompt trước.
3. **Tối ưu verify trước.** Tách thời gian projection, attention, LM-head và overhead host cho M=4/8 tại 8K, 32K và 88K thật. So việc tái sử dụng K/V giữa các query và capture graph verify với đường hiện tại. Phần draft đã có [HIP Graph](../../src/dflash.hpp#L327-L375). Chưa có số đo phân rã đủ để quy chậm cho một kernel cụ thể. Giữ nguyên W4A8 target, W4A16 assistant, lịch cộng của decode, kiểm parity, Wave64 và không spill trước khi chấp nhận.
4. **Đo đường phục vụ.** Tắt trace và profile khi đo throughput. Ghép cặp ABBA theo seed và phiên, báo TTFT, thời gian hoàn tất, số token phát, khoảng cách SSE p95, fallback và cache hit. Tách cold prefill khỏi lượt nối tiếp. Dùng [ngưỡng P20](mi50-p20.md#cổng-còn-mở) để quyết định có thay mặc định.

## Tái lập

MI50 gfx906, 178 W, batch một, `unset HSA_OVERRIDE_GFX_VERSION`, `build-native-hip/muse-run --serve`, chunk 512. [CSV](mi50-dflash-diagnosis.csv) lưu SHA-256 của JSON danh sách ID đầu ra theo `json.dumps`. Cột `arm` là cấu hình yêu cầu, `spec_sampling_mode` là chế độ sampling thực tế. Các ô trống là trường không có hoặc không đo.

- `runs` gồm 126 lượt thường và 12 lượt profile. Capacity 4.096, lịch fixed, không LoRA hay cache phiên. Worker chạy tuần tự theo từng cấu hình, không dùng warmup riêng. Lần lượt đo [short.ids](short.ids) với 32 token, rồi hai prompt 64 token. Dùng [MetaAtemTemplate](../../tools/atem.py#L685) với một message user, reasoning low và ngày 2026-12-30, tokenizer không thêm special token. Nội dung là “Write a Python function that merges overlapping intervals. Include tests.” (164 ID) và “Vì sao bầu trời có màu xanh? Giải thích cho học sinh lớp 5.” (169 ID). Seed 906, 907, 908 cho mỗi prompt, riêng profile dùng 906. Với greedy thật, ba seed lặp cùng chuỗi. Tất cả 54 lượt không profile của cấu hình `greedy` ở hai nhiệt độ khớp digest target theo từng ca.
- `split` dùng bản dựng riêng mô tả ở trên, cùng prompt và lịch fixed, seed 906–908 cho T=1 và 906 cho T=0. Không thay đổi checkpoint hay kernel.
- `context` và `contextprofile` dùng [prompt P17](../../tools/p17_prompt.py) với LoRA và lịch adaptive. Đo một lượt mỗi chế độ, không có HTTP, không mô phỏng đồng thời nhiều phiên. Một số lượt chạy cùng kiểm tra CPU. Các đo đạc mới là thăm dò, chưa phải ABBA. Kết quả ABBA riêng của P20 với prompt ngắn đạt 0,874× khi tắt và 0,875× khi bật LoRA.

Có thể chạy lại đối chứng ABBA 10 ID có kiểm tra parity bằng lệnh sau.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.bench_p20 docs/results/short.ids \
  --mode greedy --block 4 --capacity 4096 --tokens 32
```

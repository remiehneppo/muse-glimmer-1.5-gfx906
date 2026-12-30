# KV cache nhiều phiên và HTTP trên MI50

## Một coding agent sửa cuối prompt

Khi chỉ dùng target và giữ nguyên `X-Session-Id`, có thể dùng trực tiếp KV đang ở GPU. Cấu hình sau tắt cả hai tầng snapshot cho nhiều phiên và bật attention adaptive. Dùng cùng thiết lập khóa API như phần dưới.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server --capacity 131584 --chunk 512 --adaptive-split-k \
  --kv-cache-ram-mib 0 --kv-cache-vram-mib 0 --warmup
```

Nếu phần sửa nằm trong chunk cuối của lịch sử KV đang giữ và các chunk trước đó đủ 512 token, engine có thể quay về biên chunk và chỉ nạp lại phần đuôi. Các ID đã decode cũng tính vào lịch sử. Khi điều kiện không còn đúng, yêu cầu phân nhánh sẽ chạy lạnh. Đổi phiên mất KV trước đó với cấu hình này. Nếu cần chuyển phiên thường xuyên hoặc dùng DFlash-2, xem phần dưới. [Điều kiện và benchmark](results/mi50-single-agent.md).

## Chạy gateway

Từ thư mục gốc đã build `muse-run`, đặt model ở `.local/glimmer-target.mi50` và hai file Meta `tokenizer.json`, `chat_template.jinja` ở `.local/target`. Gateway kiểm tra SHA-256 theo `tools/target.json`.

```bash
uv pip install -r tools/requirements-server.txt
export MUSE_API_KEYS="$(.venv/bin/python -c 'import secrets; print(secrets.token_hex(32))')=project_a"
.venv/bin/python -m tools.server --capacity 32768 --chunk 512 --adaptive-split-k --kv-cache-vram-mib 4096 --warmup
# Bật DFlash-2 tùy chọn (mặc định --draft-block adaptive, chọn {adaptive,16,8,4}):
.venv/bin/python -m tools.server --capacity 32768 --chunk 512 --adaptive-split-k --kv-cache-vram-mib 4096 \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive --warmup
```

Client dùng base URL `http://127.0.0.1:8000/v1`, model `muse-glimmer-1.5-30b` và phần trước dấu `=` làm bearer token. Ví dụ trong shell có cùng biến môi trường

```bash
curl -N http://127.0.0.1:8000/v1/responses \
  -H "Authorization: Bearer ${MUSE_API_KEYS%%=*}" \
  -H 'Content-Type: application/json' -H 'X-Session-Id: task-1' \
  -d '{"model":"muse-glimmer-1.5-30b","input":"Explain the effect of git status.","stream":true,"reasoning":{"effort":"low"}}'
```

Có thể thay biến môi trường bằng `--api-keys-file keys.json` chứa ánh xạ JSON từ từng khóa sang workspace. Chỉ gán chung workspace cho client tin cậy lẫn nhau. Header `X-Session-Id`, trường `session_id` và `prompt_cache_key` giúp tiếp tục phiên. ID HTTP gồm 1–128 ký tự chữ ASCII, số, gạch dưới hoặc gạch ngang. Khi vắng ID, gateway tạo ID và engine tìm prefix trong workspace. `--allow-anonymous` chỉ dành cho thử nghiệm cục bộ. Giữ cổng localhost vì `/health` và `/metrics` công khai thống kê toàn tiến trình.

- `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `POST /v1/responses`, `GET /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `POST /v1/responses/{id}/cancel` và `DELETE /v1/responses/{id}` (`object: "response.deleted"`) hỗ trợ văn bản, ảnh PNG/JPEG (`--vision`), SSE, function tools, `OpenAI` Python/JS SDK và CORS (**mặc định tắt**, mở tường minh từng origin bằng `--cors-origin` lặp lại được).
- Hỗ trợ `tool_choice` (`auto`, `none`, `required`, hàm cụ thể hoặc `allowed_tools`), `stop` (chuỗi hoặc tối đa 4 chuỗi không rỗng, hủy sinh qua `SIGUSR1` ngay khi khớp), `response_format` / `text.format` (`text`, `json_object`, `json_schema`), `reasoning_effort` (`none`/`minimal` ánh xạ về `low`, `low`/`medium`/`high`/`xhigh`), `prompt_cache_key` tùy ý (tự băm SHA-256 sang `pck_<32hex>` nếu chứa ký tự đặc biệt hoặc dài > 128 ký tự), và chế độ `--allow-anonymous` chấp nhận cả Bearer token giữ chỗ (ví dụ `Bearer dummy`).
- Mọi lỗi HTTP (400/401/404/502, gồm cả lỗi validate Pydantic) trả về đúng OpenAI error envelope `{"error": {"message", "type", "param", "code"}}` không bọc `{"detail": ...}`. Các phản hồi kèm `X-Request-Id` và `openai-processing-ms`; SSE Responses phát đủ `response.created` → `response.in_progress` → `response.completed`/`response.incomplete` kèm `logprobs: []`; SSE Chat Completions phát `tool_calls` chuẩn hai delta (`id+name` rồi `arguments`) và hỗ trợ `stream_options.include_usage`.
- `previous_response_id` tra lịch sử trong RAM, mặc định 1.024 phản hồi theo LRU. `store: false` bỏ qua lưu lịch sử Responses (vẫn giữ đúng `phase: "commentary"` → `to=commentary` khi client tự replay). `GET`, `GET .../input_items`, `POST .../cancel` và `DELETE /v1/responses/{id}` chỉ tác động lịch sử/request trong workspace. ID hết hạn hoặc thuộc workspace khác trả 404. Lịch sử API và KV có vòng đời độc lập.
- Ngắt kết nối hoặc gọi `POST /v1/requests/{request_id}/cancel` để dừng request đang chạy. Dùng `X-Request-Id` để đặt ID. Một tiến trình Uvicorn điều phối một worker GPU với 1–3 slot. Các lượt có cùng workspace và session chạy theo FIFO. Dùng session riêng để chạy song song trên cùng worker.
- `GET /metrics?format=json` trả thời gian gần nhất và bộ đếm. `usage.prompt_tokens_details.cached_tokens` hoặc `usage.input_tokens_details.cached_tokens` báo hit cho từng request. TTFT của engine gồm lưu và khôi phục, không gồm hàng đợi HTTP và tokenizer. `suffix_ms` bao gồm sample đầu tiên.

### Kết nối nhanh local coding agent (Codex CLI / OpenCode / Cline / OpenAI SDK)

```bash
# Khởi động cục bộ không cần khóa thật (vẫn nhận Bearer dummy từ client)
.venv/bin/python -m tools.server --allow-anonymous --capacity 32768 --chunk 512 \
  --adaptive-split-k --kv-cache-vram-mib 4096 --assistant .local/glimmer-assistant.mi50 \
  --draft-block adaptive --warmup
# Client trỏ base_url="http://127.0.0.1:8000/v1", api_key="dummy", model="muse-glimmer-1.5-30b"
# Giao diện dashboard giám sát trực tiếp: http://127.0.0.1:8000/ (hoặc /dashboard)
```

### Dashboard giám sát trực tiếp (`/dashboard`)

Gateway phục vụ sẵn giao diện dashboard offline (`tools/dashboard.html`, không cần CDN hay Node.js), lấy cảm hứng từ **Basalt UI** (nền mờ graphite/limestone, đường hairline `1px`, số `tabular-nums`) và **Strata** (thanh điều hướng trái + thanh telemetry cố định phía trên). Các endpoint nội bộ:

- `GET /` và `GET /dashboard`: 4 màn hình — **Tổng quan** (trạng thái request trực tiếp, 6 KPI, biểu đồ SVG thông lượng & điện/nhiệt MI50), **Luồng Inference** (phân rã độ trễ, DFlash-2, bảng lọc + drawer chi tiết), **KV Cache & VRAM** (bản đồ HBM2 L1/L2) và **Phần cứng MI50** (xung nhịp DPM, công suất/178 W, nhiệt độ, bộ đếm RAS ECC).
- `GET /dashboard/api/state`: ảnh chụp JSON trạng thái hiện tại, tối đa 50 request gần nhất (chỉ siêu dữ liệu, không lưu nội dung prompt/completion) và chuỗi thời gian cuộn `180` điểm.
- `GET /dashboard/api/stream`: luồng SSE `event: snapshot` cập nhật mỗi `0,5 s` khi đang suy luận (`1,0 s` khi nhàn rỗi).

**Tổng quan** và **Luồng Inference** dùng chung bảng slot. Mở **Chi tiết** để xem ID đầy đủ, session và endpoint. Nút **Hủy** gắn với request đang hiển thị. Khi slot được cấp lại, request mới có nút riêng. Với nhiều slot, mở **Request đang chờ** để xem thời gian chờ của từng lượt thuộc workspace hiện tại. Xem [cách đọc tốc độ và ngân sách L1](INFERENCE_LOGGING.md#dashboard-đa-phiên).

## JSONL và quản trị

```bash
build-native-hip/muse-run --model .local/glimmer-target.mi50 --serve \
  --capacity 32768 --chunk 512 --adaptive-split-k \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive \
  --kv-cache-vram-mib 4096 --kv-cache-ram-mib 16384 --kv-cache-max-sessions 32 \
  --kv-cache-policy lru --kv-cache-compression native \
  --kv-cache-block-tokens 512 --kv-cache-checkpoint-tokens 4096 --kv-cache-min-tokens 512
```

(Tùy chọn `--assistant` và `--draft-block {adaptive,16,8,4}` mặc định tắt; chạy greedy mặc định và hỗ trợ sampling qua `--spec-draft-sampling {off,greedy,probabilistic,auto}` theo `ADR-0004` khi `chunk >= needed_chunk`. Khi `assistant` hoạt động, `SessionCache::State` lưu thêm snapshot vòng đệm SWA-2048 BF16 `40 MiB` của drafter qua `KvTransfer::copy_assistant` và tính đầy đủ vào `cp.metadata` của ngân sách cache. Các trường JSONL bổ sung khi chạy DFlash-2: `dflash`, `dflash_cycles`, `dflash_accept_rate`, `dflash_mean_tokens_per_cycle`, `dflash_block_transitions`, `dflash_bypass_steps`, `spec_sampling_mode`, `spec_fallback_reason`, `tokens_per_cycle`.)

Cả `muse-run --serve` và `tools.server` nhận `--kv-cache-tail-checkpoint` (mặc định tắt). Cần cấp cache RAM hoặc VRAM. Khi prefill có ít nhất hai chunk, engine có thể lưu thêm một checkpoint ngay trước chunk cuối, theo ngưỡng token tối thiểu hiện có. Mốc trùng checkpoint định kỳ chỉ lưu một lần. Cờ hữu ích khi sửa trong chunk cuối nhưng tốn thêm cache và có thể tăng độ trễ khi chỉ nối. Xem [phép đo P19](results/mi50-p19.md).

Khi DFlash hoạt động, JSONL trả thêm `dflash_skipped_prefill_tokens`. Đây là số token cũ mà assistant không cần chiếu lại KV trước draft đầu tiên. Với chunk 512, prompt mới 8.192 token và checkpoint mỗi 4.096 token, assistant bỏ qua tổng cộng 4.096 token. Khi lưu mỗi 512 token, giá trị này bằng 0. Xem [cách tính theo từng checkpoint](ARCHITECTURE.md#prefill-dflash-và-checkpoint). Không trừ số này khỏi `prefill_tokens_run` của target.

Đây là giao thức riêng trên stdin tin cậy. Mặc định CLI dùng 0 MiB cache RAM. Gateway mặc định dùng cấu hình cache trên. Ví dụ các dòng độc lập

```jsonl
{"ids":[200000,101],"request_id":"r1","workspace_id":"project_a","session_id":"a","stream":true,"max_tokens":4,"temp":0}
{"clear_cache":"session","workspace_id":"project_a","session_id":"a"}
{"clear_cache":"workspace","workspace_id":"project_a"}
{"clear_cache":"all"}
```

Gateway đếm cả body truyền theo chunk và trả 413 khi vượt 16 MiB. Mỗi yêu cầu sinh giữ chỗ từ trước khi xử lý prompt đến khi kết thúc phản hồi, kể cả SSE. Tối đa 32 chỗ chờ ngoài lượt đang chạy. Khi đầy, gateway trả 429. ID đang dùng trong cùng workspace trả 409. Hai workspace được dùng cùng ID. Hủy lượt chờ qua `POST /v1/requests/{request_id}/cancel` giải phóng lượt mà không cần đợi GPU. API Responses trả trạng thái `cancelled` và không lưu lịch sử thành công.

Khi JSONL không gửi lại seed, lần rút token đầu vẫn làm thay đổi RNG dù độ dài KV giữ nguyên. Khi chuyển phiên, coordinator lưu lại checkpoint đã đổi để lần khôi phục tiếp tục đúng con trỏ.

Khi stream, mỗi dòng token có `token` và `request_id`, sau cùng là bản ghi thống kê có `out_ids`. Dùng `reset:true` kèm prompt để xóa checkpoint của phiên và chạy lạnh. Với seed tường minh, mỗi request HTTP khởi tạo lại sampler. KV chỉ chứa token đã forward. Snapshot thiếu logits chỉ dùng cho append. Checkpoint định kỳ nằm ở cuối chunk đi qua mốc để giữ nguyên lịch forward.

Radix tree so sánh ID trực tiếp. Block chỉ dùng chung khi cùng workspace, model, tokenizer, layout, arithmetic, attention, LoRA và lịch chunk đến hết forward tạo block. Chỉ sao chép block mới hoặc thay đổi, gồm block biên chưa đầy. Mỗi snapshot giữ tối đa 2.048 token local, với vị trí vật lý modulo kích thước vòng. Ngân sách tính payload, logits, ID, lịch, tham chiếu và ước lượng bảo thủ cho metadata. Bộ đệm pinned tái sử dụng tối đa 256 MiB, scratch nén, lịch sử HTTP và RAM tiến trình nằm ngoài ngân sách cache. Nếu CMake tìm thấy liblz4, `--kv-cache-compression lz4` giữ bản nén khi tiết kiệm ít nhất 5% trên block.

## Đo ngày 27/12/2026

MI50 32 GiB, grouped W4A8 Meta QAT, global Q4, local FP16, chunk 512 và adaptive split-K. [Kết quả JSONL](results/mi50-round6.jsonl) dùng prompt ID tổng hợp, sinh hai token, luân phiên phiên và retry. Mỗi hàng có ít nhất 10 hit. Các số dưới đây tính bằng ms.

| Prompt | Phiên | TTFT p50 | TTFT p95 | Restore p50 | Restore p95 |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 5,73 | 8,10 | 5,25 | 7,19 |
| 512 | 4 | 6,92 | 7,97 | 6,44 | 7,15 |
| 512 | 8 | 6,91 | 8,19 | 6,44 | 7,21 |
| 512 | 16 | 7,01 | 8,03 | 6,48 | 7,19 |
| 512 | 32 | 6,70 | 6,97 | 6,21 | 6,50 |
| 8.192 | 1 | 30,76 | 49,26 | 30,16 | 31,00 |

[Đối chiếu 10 lượt lạnh](results/mi50-round6-parity.json) trên binary trước và sau thay đổi cho trung vị 512,97 và 507,31 token/s, giảm 1,10%. TTFT lạnh trung vị 1.009,26 ms. Với 512 token, native và LZ4 cùng dùng 23.448.712 byte. LZ4 tăng thời gian lưu từ 17,63 lên 29,52 ms. [Đo GEMM](results/mi50-round6-gemm.json) cho tổng thời gian ước tính 52 lớp là 851,74 ms ở dispatch hiện tại và 856,33 ms ở biến thể không spill tốt nhất. Giữ kernel hiện tại. Chưa đạt 560–600 token/s toàn engine.

[Đối chứng llama.cpp](results/mi50-round6-llama.json) dùng llama-server nhánh gfx906, GGUF Q4_0 tổng hợp, KV K/V q4_0, `-ngl 99 -fa on -np 1 -c 8192 -lm none`, endpoint `/completion`, `cache_prompt=true`, cùng dãy 512 ID và hai token sinh. TTFT HTTP p50/p95 qua 10 lượt lạnh là 1.443,76/1.448,88 ms, 10 lượt nóng là 97,48/101,79 ms. Lượt nóng tính lại 5 token. Khác trọng số, KV và điểm đo HTTP so với JSONL nên chỉ dùng tham khảo tốc độ.

[Kịch bản coding agent](results/mi50-round6-agent.jsonl) phát lại hai lượt mỗi phiên với template thật, checkpoint 512, tool đọc `src/plan.hpp` được mô phỏng. Lượt đầu chạy tuần tự, lượt có kết quả tool xếp hàng cùng lúc. Mỗi lượt sinh hai token. Tỷ lệ tái sử dụng token lượt sau là 65,04%. Đây là phép đo phát lại, chưa đánh giá khả năng hoàn thành nhiệm vụ lập trình tự chủ.

| Phiên | Tổng hai lượt của cả nhóm (s) | Hàng đợi p50 (ms) | TTFT từ client nội bộ p50 (ms) |
|---:|---:|---:|---:|
| 1 | 2,38 | 0,19 | 867 |
| 4 | 6,55 | 1.368 | 2.248 |
| 8 | 12,12 | 3.183 | 4.064 |
| 16 | 23,25 | 6.821 | 7.703 |
| 32 | 45,56 | 14.099 | 14.987 |

Các phép đo P10 dưới đây có trước bản sửa `c722bf8`. Khi so hiệu năng phiên dài, dùng cùng lịch xác minh draft và kiểm tra ID greedy với target. Xem [kết quả P14](results/mi50-p14.md).

### Tích hợp DFlash-2 trong `--serve` (`P10-05`, 28/12/2026)

[p10-05-serve-dflash-mi50.json](results/p10-05-serve-dflash-mi50.json) xác minh `all_greedy_exact_match=true`, `stream_exact=true`, cô lập hoàn toàn khi request non-greedy (`A3_nongreedy`: `dflash=false`) hoặc gắn LoRA trong phiên bản P10-05 ban đầu. Hiện nay greedy hỗ trợ LoRA trên target và snapshot assistant dùng chung khóa adapter với target. `B1/B2` đạt **`123,61–124,06 tok/s`** (`2,87–2,89×` so với standalone `42,82–43,19 tok/s`). Với `tools/bench_agent.py --max-tokens 64`:

| Phiên | Standalone (s / tok/s) | DFlash-2 adaptive (s / p50 / p95 tok/s) | Thay đổi elapsed |
|---:|---|---|---:|
| 1 | 4,96 s / 43,21 tok/s | 3,62 s / 74,93 / 74,93 tok/s | **-27,0%** |
| 4 | 17,28 s / 43,14 tok/s | 12,85 s / 64,80 / 74,68 tok/s | **-25,6%** |

### Tầng L1 HBM2 Session Pool & Coalesced PCIe DMA (`P11-01..03`, 28/12/2026)

Bật bằng `--kv-cache-vram-mib <MiB>` (mặc định `0` cho CLI, hỗ trợ ở cả `muse-run --serve`, `tools/server.py`, `tools/bench_sessions.py` và `tools/bench_agent.py`). Các trường JSONL mới: `vram_cache_bytes`, `vram_hits`, `ram_hits`, `vram_demotions`. `KvTransfer` dùng kernel `kv_scatter_gather_planes_kernel` xoay chunk tránh HBM2 partition camping (`726,75 GB/s` / `0,319 ms` ở 8K), pool pinned L2 tối đa `2 GiB` (`hipHostMalloc`, zero-memcpy DMA, tự dự phòng về pageable `std::vector` qua buffer `2 MiB` DDIO khi đầy) và lưu/khôi phục trực tiếp `logits` + assistant ring (`40 MiB`) trên L1 VRAM.

Số liệu [p11-02-03-vram-cache-mi50.json](results/p11-02-03-vram-cache-mi50.json) (toàn bộ `cache_exact=true`):

| Cấu hình | Kích thước KV | Save (steady) | Restore p50 / p95 | Băng thông / Ghi chú |
|---|---:|---:|---:|---|
| 8K L2 RAM (`--vram-mib 0`, `s=1`) | 115,9 MB | 15,97 ms | **9,86 / 10,28 ms** | **11,75 GB/s** (`3,06×` so với `30,16 ms` cũ) |
| 8K L2 RAM (`--vram-mib 0`, `s=4`) | 115,9 MB | 18,41 ms | **10,00 / 10,38 ms** | **11,58 GB/s** |
| 8K L1 VRAM (`--vram-mib 4096`, `s=1/4`) | 115,9 MB | 1,22–1,39 ms | **0,572 / 0,495 ms** | Kernel D2D `0,319 ms` (`726,75 GB/s`); `ttft p50 = 1,04–1,12 ms` |
| 32K L2 RAM (synthetic) | 218,1 MB | 739 ms* | **18,360 ms** | **11,88 GB/s** (*gồm khởi tạo lười `hipHostMalloc 2 GiB` lần đầu) |
| 32K L1 VRAM (synthetic) | 218,1 MB | 0,811 ms | **1,056 ms** | `vram_hits=1`, `cache_exact=true` |
| 32K L1→L2 Demote (`64 MiB` pool) | 218,1 MB | 735 ms* | **24,606 ms** | `vram_demotions=63`, `cache_exact=true` |
| 128K L2 RAM (synthetic) | 627,0 MB | 780 ms* | **53,890 ms** | **11,64 GB/s** |
| 128K L1 VRAM (synthetic) | 627,0 MB | 2,115 ms | **2,483 ms** | **`505 GB/s` eff. D2D (`21,7×` nhanh hơn L2)** |
| 4K L1 VRAM (prefill thật) | 98,8 MB | 0,374 ms | **0,732 ms** | `cache_exact=true` |

### Kết hợp DFlash-2 quick-wins + L1 HBM2 Session Pool (`P10-07 + P11-03`, 28/12/2026)

Đo `tools/bench_agent.py --assistant .local/glimmer-assistant.mi50 --vram-mib 4096` ([p10-07-dflash-quickwins-mi50.json](results/p10-07-dflash-quickwins-mi50.json)):

| Kịch bản | Phiên | Elapsed | Restore p50 / p95 | Save p50 / p95 | Decode tok/s p50 / p95 |
|---|---:|---:|---:|---:|---:|
| `--max-tokens 64` | 1 | 3,354 s | 0,175 / 0,175 ms | 0,380 / 0,380 ms | **81,03 / 81,03** (`+8,1%` vs `P10-05`) |
| `--max-tokens 64` | 4 | 11,918 s | 0,172 / 0,176 ms | 0,395 / 0,404 ms | **70,10 / 80,82** (`+8,2%` vs `P10-05`) |
| `--max-tokens 2` (short-tail guard) | 1 | 2,184 s | 0,000 / 0,000 ms | 0,226 / 0,226 ms | **42,58 / 42,58** (`3,55×` vs `~11,98`) |
| `--max-tokens 2` (short-tail guard) | 4 | 5,966 s | 0,168 / 0,169 ms | 0,397 / 0,400 ms | **42,63 / 42,78** |

## Kiểm tra lại

```bash
cmake --build build-native-hip --target muse-run
.venv/bin/python -m unittest tests.test_server
.venv/bin/python -m tools.bench_sessions
.venv/bin/python -m tools.bench_sessions --tokens 8192 --sessions 1
.venv/bin/python -m tools.bench_agent
.venv/bin/python -m tools.tune_prefill --backend hip --hipcc /opt/rocm/bin/hipcc --ms 512 --warmup 2 --repeats 6
build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 101,102,103 \
  --capacity 33000 --chunk 512 --adaptive-split-k --verify-cache 32768
```

`--verify-cache` so sánh từng byte KV, logits, trạng thái RNG và kết quả sinh sau khi ghi đè bằng phiên khác. Đã qua trên Q4 với prefill đầy đủ 8K, 32K và FP16 2.049 token bật LZ4. Ở 64K, 128K dùng thêm `--synthetic-cache-prefix` và capacity lớn hơn độ dài ít nhất 9 token. Phần đầu KV tổng hợp, chunk cuối và decode chạy thật. Chưa xác minh prefill đầy đủ hai mốc này. Đối chiếu từng bit áp dụng khi cùng lịch forward. Chia chunk khác có thể thay đổi thứ tự tính.

## Phiên coding agent (P14, thử nghiệm)

Cả `muse-run --serve` và `tools.server` nhận `--agent-checkpoints`. Cờ này đặt chunk và khoảng checkpoint bằng 512 token, yêu cầu capacity ít nhất 512. Engine cấp ngân sách VRAM 512 MiB nếu cả hai ngân sách RAM và VRAM đều bằng 0. Để tái lập phép đo, dùng `--agent-checkpoints --kv-cache-vram-mib 512`, giữ nguyên session và gửi lại toàn bộ prompt đã sửa. Kiểm tra `cached_tokens`, `recomputed_tokens` và `checkpoint_restore_ms` trong JSONL. Checkpoint theo số token có thể lệch biên file hoặc tool.

`--prompt-lookup` dùng lại chuỗi ID đã xuất hiện để đề xuất token khi greedy. Target xác minh từng block. `--draft-policy cost` chọn theo chi phí đo được và cần lookup hoặc assistant. Hai cờ này không dùng cùng adapter. Các cờ P14 mặc định tắt. [Kết quả và giới hạn](results/mi50-p14.md).

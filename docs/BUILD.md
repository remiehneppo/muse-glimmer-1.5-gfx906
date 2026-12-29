# Build và kiểm tra

Chạy từ gốc repo trên Linux x86-64 với CMake ≥3.22 và C++20. Dùng thư mục build riêng để tránh binary của phiên bản cũ.

[CMake](../CMakeLists.txt) đặt mặc định `CMAKE_BUILD_TYPE=Release`, tạo `muse-check-norm` và `muse-check-swiglu` trên host. Bật `MUSE_HIP=ON` để build nhánh **`grouped` duy nhất + mặc định Global Q4 KV (`--kv-mode q4`)** ([ADR-0001](adr/ADR-0001-grouped-only-architecture.md)): `muse-run`, `muse-w4a16`, `muse-kv-q4`, `muse-lm-head`, `muse-attn`, `muse-gemm`, `muse-swiglu`, `muse-norm`, `muse-unpack` và `muse-probe`. Các công cụ Python chạy trực tiếp từ thư mục gốc.

## Môi trường Python

Dùng Python 3.10–3.12 với [NumPy đã ghim](../requirements.txt). Nếu dùng uv, chạy các lệnh sau.

~~~sh
test -d .venv || uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -r requirements.txt
~~~

## Kiểm tra trên host (CPU offline)

Giữ môi trường vừa kích hoạt trong lúc cấu hình CMake để CTest dùng đúng Python.

~~~sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j4
ctest --test-dir build-native --output-on-failure
python -m unittest discover -v
python -m tools.progress --check
~~~

Nếu `test_repository_dashboard` báo bảng cũ, kiểm lại ô và bằng chứng ở [docs/tickets/README.md](tickets/README.md), chạy `python -m tools.progress --write` rồi kiểm lại. Lệnh này chỉ cập nhật phần tự sinh trong bảng Markdown.

## Build HIP và kiểm ISA (`gfx906`)

Trỏ `ROCM_PATH` tới prefix ROCm có HIP và AMD Clang (đã xác minh trên ROCm 7.14.0-3, MI50 `gfx906`):

~~~sh
R="${ROCM_PATH:-/opt/rocm}"
export ROCM_PATH="$R" HIP_PATH="$R" PATH="$R/bin:$R/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$R/lib:$R/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build-native-hip -DCMAKE_BUILD_TYPE=Release -DMUSE_HIP=ON \
    -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$R"
cmake --build build-native-hip -j
ctest --test-dir build-native-hip --output-on-failure
./tools/check-isa.sh build-native-hip/isa
~~~

[check-isa.sh](../tools/check-isa.sh) biên dịch mã thiết bị của cả 10 đơn vị HIP, gồm cả `muse_run`. Mỗi kernel phải đạt `gfx906`, `Wave64` và `private_segment_fixed_size == 0`. Script còn kiểm tra `v_dot2_f32_f16`, `v_dot4_i32_i8` và wide loads. Chạy `build-native-hip/muse-lm-head` để so từng bit của 202.048 logits và từng kết quả greedy cục bộ sau repack với đường tham chiếu theo hàng.

Khi chạy trực tiếp trên MI50:

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-probe
build-native-hip/muse-unpack > .local/unpack.jsonl
build-native-hip/muse-gemm > .local/gemm-hip.jsonl
build-native-hip/muse-attn > .local/attn-hip.jsonl
.venv/bin/python -m tools.bench_norm build-native-hip/muse-norm
.venv/bin/python -m tools.bench_swiglu build-native-hip/muse-swiglu
build-native-hip/muse-kv-q4 > .local/kv-q4-hip.jsonl
build-native-hip/muse-lm-head > .local/lm-head-hip.jsonl
~~~

Trong kết quả `muse-attn`, `wave=1` chỉ đường Wave64, `heads_per_block` là số Q head dùng chung K/V và `fdot2=1` chỉ biến thể thử nghiệm dùng cặp FP16 có bù sai số. Thời gian gồm cả reduce khi có nhiều split. Bài kiểm cũng so từng bit các giá trị trung gian của đường runtime dùng vị trí trên GPU với kernel một head dùng vị trí truyền trực tiếp. [Báo cáo P9-01](results/p9-01-mi50.md) giải thích lựa chọn cho runtime.

## Tải checkpoint, tokenizer và chuyển đổi `.mi50`

[tools/target.json](../tools/target.json) ghim revision nguồn `meta-models/Muse-Glimmer-1.5-30B-INT4` (`a40eef960bfbb0afd41ced4ba1fc168f46d968bf`).

~~~sh
python -m tools.check_meta --all-shapes
python -m tools.fetch_target .local/target
python -m tools.checkpoint .local/target > .local/verified.json
uv run --no-project --with transformers==5.27.1 --with jinja2 --with numpy==1.26.4 python -m tools.check_tokenizer .local/target
python -m tools.convert .local/target .local/glimmer-target.mi50
python -m tools.audit_artifact .local/target .local/glimmer-target.mi50
~~~

`convert` chỉ công bố `.local/glimmer-target.mi50` sau khi kiểm tra đảo ngược từng byte và SHA-256 các section.

## Đo hiệu năng 52 layer trên MI50

Dùng [hướng dẫn trace từng layer](MI50_LAYER_TRACE.md) để chạy `tools/profile-layers.sh`, ghép ba lượt rocprofv3, đọc CSV và phân biệt nghẽn GPU với thời gian chờ phía host. [Mốc đo 2K–128K](results/mi50-layers.md) dùng lịch cố định. Phần dưới kiểm tính đúng của kết quả số học.

## Kiểm tra thành phần CPU & trace `grouped`

~~~sh
cmake -S . -B build-ref -DCMAKE_BUILD_TYPE=Release -DMUSE_REFERENCE=ON -DCMAKE_CXX_FLAGS=-march=native
cmake --build build-ref -j4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python -m tools.bench_norm build-ref/muse-check-norm
python -m tools.bench_swiglu build-ref/muse-check-swiglu
mkdir -p .local/fixtures
python -m tools.reference .local/target .local/fixtures/vi --kernel build-ref/libmuse-reference.so \
  --modes grouped --ids 200000 135407 45404 2830 12077 7399 2469 25794 30309 26
~~~

## Chạy suy luận 52 lớp trên MI50 (`muse-run` và `chat.py`)

Theo [khuyến nghị của Meta](https://dev.meta.ai/docs/muse-glimmer/settings), `muse-run` khi sinh văn bản thông thường, `muse-run --serve`, `tools.chat` và `tools.server` mặc định dùng `--temp 1.0 --top-k 64 --top-p 0.95`. Hai API nhận `temperature`, `top_k` và `top_p` theo từng request. Giao thức JSONL của `muse-run --serve` dùng khóa `temp` thay cho `temperature`.

Để dùng DFlash-2 khi đã nạp assistant, đặt `temperature=0` trong request hoặc khởi động server với `--temp 0`. Với sampling mặc định, server sinh bằng target. Khi chạy trực tiếp một lượt với `--assistant` hoặc `--prompt-lookup`, đo bằng `--bench` hoặc chạy đối chứng greedy, CLI vẫn mặc định dùng `--temp 0`.

Xem [log inference và trace từng layer](INFERENCE_LOGGING.md) để bật đo GPU theo request và phân tích p50/p95.

Cả `muse-run` và [chat.py](../tools/chat.py) mặc định chạy **`--mode grouped --kv-mode q4`** (`--kv-mode fp16` vẫn khả dụng nếu cần):

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
# Chat tương tác giữ phiên & KV prefix trên MI50 (không cần nạp lại 14,4 GB giữa các lượt)
uv run --no-project --with tokenizers==0.23.3 python tools/chat.py --interactive --max-tokens 64

# Đo hiệu năng, kiểm tra ma trận VRAM, tái sử dụng prefix và HIP Graph
build-native-hip/muse-run --vram-matrix
build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 200000,101,102,103 --max-tokens 32 --warmup --profile-decode
build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 200000,101,102,103,104,105,106,107 --max-tokens 64 --warmup --test-graph
build-native-hip/muse-run --model .local/glimmer-target.mi50 --capacity 8192 --ids 200000,101,102,103,104,105,106,107,108,109,110,111 --max-tokens 16 --warmup --test-prefix-reuse

# Đối chiếu trace 52 lớp GPU với fixture CPU `grouped`
.venv/bin/python -m tools.verify_gpu_trace .local/glimmer-target.mi50 .local/fixtures/vi/grouped --mode grouped --kv-mode q4
~~~

## DFlash-2 W4A16 tùy chọn trên MI50 (`--assistant`)

~~~sh
# Tải và đóng gói assistant `.local/glimmer-assistant.mi50`
.venv/bin/python -m tools.fetch_assistant .local/assistant
.venv/bin/python -m tools.convert_assistant .local/assistant .local/glimmer-assistant.mi50 --target-config .local/target/config.json

# Đo kernel W4A16/BF16 BF16-exact, GEMM small-M và verify attention
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-w4a16
build-native-hip/muse-gemm --check-interleaved
build-native-hip/muse-gemm --bench-smallm
build-native-hip/muse-attn --bench-verify
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --capacity 8192 --max-tokens 64 --adaptive-split-k --ids 200000,40,104,324,10733,159276,1556,198 --test-dflash
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --capacity 8192 --chunk 512 --max-tokens 128 --adaptive-split-k --draft-block adaptive --ids <ids> --bench-dflash

# Bật DFlash-2 trực tiếp trong --serve / HTTP gateway (mặc định --draft-block adaptive)
.venv/bin/python -m tools.server --capacity 32768 --chunk 512 --adaptive-split-k \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive --warmup
# Dashboard giám sát: http://127.0.0.1:8000/dashboard (xem docs/SESSION_CACHE.md)
~~~

Kết quả nền ban đầu (`P5`) được lưu tại [p5-w4a16-mi50.json](results/p5-w4a16-mi50.json), [p5-dflash-parity-mi50.json](results/p5-dflash-parity-mi50.json) và [p5-dflash-bench-mi50.json](results/p5-dflash-bench-mi50.json). Sau tối ưu `P10-01..P10-07` ([p10-04](results/p10-04-dflash-after-mi50.json), [p10-05](results/p10-05-serve-dflash-mi50.json), [p10-06](results/p10-06-verify-gemm16-fa2v-mi50.json), [p10-07](results/p10-07-dflash-quickwins-mi50.json)), DFlash-2 vẫn opt-in qua `--assistant` (hỗ trợ `--draft-block {adaptive,16,8,4}`), đạt **95,07–101,28 tok/s** (fixed) / **131,66–148,54 tok/s** (adaptive, `2,99–3,37×`) trên sinh mã Python ngắn và **159,46 tok/s** (`3,96×` standalone `40,22 tok/s`, `greedy_exact_match=true`) tại ngữ cảnh thực **16K**. Kết hợp `--kv-cache-vram-mib 4096` trong `--serve`, `bench_agent.py --max-tokens 64` đạt **`81,03 tok/s`** (`s=1`, `restore_ms=0,175 ms`) / **`70,10 p50 / 80,82 p95 tok/s`** (`s=4`), còn `--max-tokens 2` đạt **`42,58–42,78 tok/s`** nhờ short-tail guard.

## Kiểm và đánh giá LoRA trên MI50 (`--adapter`)

Ba adapter (`AtomicChat`, `mrfakename`, `meepen`) được ghim SHA-256 trong [p7-adapters.json](results/p7-adapters.json) và lưu dưới `.local/adapters/<tên tác giả>/`.

~~~sh
# Tải 3 adapter theo SHA-256 đã ghim
python - <<'PY'
import hashlib, json, urllib.request
from pathlib import Path
for pin in json.loads(Path("docs/results/p7-adapters.json").read_text()):
    root = Path(".local/adapters") / pin["repo"].split("/")[0]
    root.mkdir(parents=True, exist_ok=True)
    for name, spec in pin["files"].items():
        url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{name}"
        with urllib.request.urlopen(url, timeout=120) as stream:
            data = stream.read(spec["bytes"] + 1)
        if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(name)
        (root / name).write_bytes(data)
PY

# Kiểm host, GPU parity và đánh giá trên MI50 (mặc định grouped + q4)
unset HSA_OVERRIDE_GFX_VERSION
./build-native-hip/lora-test
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 \
  --capacity 8192 --ids 200000,135407,45404,2830,12077,7399,2469,25794,30309,26 \
  --max-tokens 24 --adapter-strength 0.75 --test-lora
.venv/bin/python -m tools.eval_lora_gpu
~~~

Mặc định LoRA tắt (`off`); khi cần bật, truyền `--adapter AtomicChat|mrfakename|meepen --adapters-dir .local/adapters --adapter-strength <s >`. Kết quả kiểm chứng lưu tại [p7-lora-parity-mi50.json](results/p7-lora-parity-mi50.json) và [p7-lora-eval-mi50.json](results/p7-lora-eval-mi50.json).

## Đo khởi động và prefill

CLI và gateway dùng được liên kết tượng trưng trong `.local`. Nếu đặt model trên NVMe, kiểm tra ổ đã mount và đường dẫn trỏ đúng tệp trước khi chạy. Các lệnh sau dùng binary hiện tại. Để đo A/B, lưu binary cũ trước khi build và truyền đường dẫn đó qua `--baseline`.

```bash
findmnt -T "$(realpath .local/glimmer-target.mi50)"
python3 tools/bench_load.py --cold --runs 2
python3 tools/bench_prefill_ab.py --baseline /path/to/previous/muse-run --runs 10
```

Trên Linux, `--cold` yêu cầu bỏ cache riêng tệp target trước mỗi lượt. Đợi các tác vụ sao chép kết thúc để tránh tranh băng thông. Phép đo prefill giữ cả hai model trên GPU, cần đủ VRAM cho hai tiến trình. Xem [kết quả MI50](MI50_DECODE_PLAN.md) và [cách chạy gateway nhiều phiên](SESSION_CACHE.md).

## Đo toàn prompt dài trên một MI50

Lưu binary nền trước khi build. Mỗi cặp chạy luân phiên hai binary trên cùng prompt, chỉ một tiến trình giữ model tại một thời điểm. Sáu cặp tương ứng ba vòng ABBA. `--ids` nhận mảng JSON token ID hoặc object có trường `ids`. Bỏ tùy chọn này để dùng prompt tổng hợp.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.bench_longctx --base .local/p16/muse-run --runs 6 \
    --lengths 32768 131072 --tokens 129 --chunk 512 --schedule adaptive \
    --ids .local/prompt.json --out .local/long-ab.json
.venv/bin/python -m tools.bench_longctx --lengths 32768 --append 256 --tokens 33
build-native-hip/muse-attn --bench-schedules
build-native-hip/muse-gemm --bench-interleaved
```

`--append` chỉ sinh một token ở lượt đầu để giữ nguyên KV của prompt, sau đó nối suffix vào cùng phiên. Xem `prefill_tokens_run` để xác nhận lượng KV đã dùng lại. `wall_ms` của lượt đầu có thể bao gồm khởi động tiến trình. Dùng `ttft_ms` để so sánh engine. Chọn `--schedule fixed` để kiểm tra lịch mặc định. Dense hỗ trợ chunk đến 1024, sparse tối đa 512. Xem [kết quả và giới hạn P16](results/mi50-p16.md).

## Đo riêng chi phí nối thêm một chunk vào ngữ cảnh dài

Khi đo decode bằng `--probe-pos`, JSON trả thêm `local_gate_up_us`, `local_swiglu_us`, `local_down_us` cho layer 0 và các trường tương ứng có tiền tố `global_` cho layer 3. Engine đo từng phép toán riêng bằng GPU event. Các giá trị này không đại diện cho tổng thời gian FFN của cả 52 layer.

`--probe-prefill` dùng cùng KV tổng hợp trung tính như `--probe-pos`. Mỗi tiến trình làm nóng một lượt rồi đo hai lần forward tại cùng vị trí, đồng bộ stream sau mỗi lần. Thời gian bao gồm tính logits, loại thời gian nạp model, dựng prefix và lấy mẫu. Đo decode bằng lệnh riêng để tránh trộn KV của hai phép đo. Cần đủ capacity cho cả chunk hoặc cho các bước decode.

```bash
unset HSA_OVERRIDE_GFX_VERSION
for pos in 32768 65536 131072; do
    args=(--model .local/glimmer-target.mi50 --capacity 131584 --chunk 512 --probe-pos "$pos")
    build-native-hip/muse-run "${args[@]}" --probe-prefill
    build-native-hip/muse-run "${args[@]}" --max-tokens 32
done
```

Tốc độ của chunk cuối và tốc độ trung bình khi nạp toàn bộ prompt là hai chỉ số khác nhau. Dùng `--serve` với `reset=true` và kiểm `prefill_tokens_run` để đo toàn bộ prompt.

## Bộ công cụ kiểm chứng tối ưu trước triển khai

Các công cụ sau chạy bằng Python 3.10+ (chỉ cần thư viện chuẩn + NumPy đã ghim) để đo nền, kiểm định chất lượng và canh cổng phần cứng trước khi viết kernel mới:

```bash
# 1. Cổng tự động: host (CTest + unittest + progress), isa (VGPR cliff + zero spill), gpu-smoke, undervolt-sdc
python3 -m tools.verify_optimization_gates --profile host
python3 -m tools.verify_optimization_gates --profile isa
python3 -m tools.verify_optimization_gates --profile gpu-smoke
python3 -m tools.verify_optimization_gates --profile undervolt-sdc --loops 5

# 2. Telemetry sysfs MI50 (xung nhịp, công suất, J/tok, tok/J, ECC RAS)
python3 -m tools.mi50_telemetry --inspect
python3 -m tools.mi50_telemetry --interval-ms 20 --tokens 128 --out .local/telemetry.json -- \
  build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 200000,101 --max-tokens 128

# 3. Phân rã khởi động (open/read/sha256/h2d/norms/verify_rb/repack) trước khi chốt ADR-0003 v2
python3 tools/bench_load.py --breakdown --summary --runs 2
python3 tools/bench_load.py --breakdown --verify-sha --summary --runs 1

# 4. Cổng P9-04: KL/cosine/PPL/top-1 holdout + Needle Recall 8K/32K/128K trên KV thật
python3 -m tools.eval_attention_quality --mode dist --out docs/results/p9-04-dist-mi50.json
python3 -m tools.eval_attention_quality --mode needle --lengths 8192 32768 131072 --out docs/results/p9-04-needle-mi50.json

# 5. Chụp mốc tham chiếu mới nhất trên HEAD cho DFlash-2 (Q4), LoRA và startup
python3 -m tools.bench_baselines --suite all --out docs/results/baselines-mi50.json
```

### So sánh speculative decode ở 128K và 256K

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.probe_speculation
```

Công cụ chạy target, lookup, DFlash adaptive và hybrid (lookup + DFlash với policy cost) mỗi chế độ một lần cho từng độ dài. Dùng `--sizes 131072 --modes hybrid` để chỉ so target với hybrid ở 128K. Mỗi dòng lưu ID đầu ra và SHA-256 của phần cuối prompt. Công cụ dừng khi chuỗi greedy lệch hoặc số token prefill sai.

`muse-run --probe-generation --probe-pos N` nhận phần cuối prompt qua `--ids`. N là số token của toàn prompt trước khi sinh. Engine khởi tạo KV trung tính và ID 0 cho phần đầu, sau đó forward toàn bộ ID đã cung cấp ở vị trí tuyệt đối. Cần ít nhất 2.048 ID để ghi đủ ring của assistant trước khi draft. Chỉ dùng cho CLI greedy, không dùng với `--serve` hay `--probe-prefill`.

Mặc định lấy 2.048 ID cuối của workload `complete` 8K đã ghim. TTFT chỉ bao gồm xử lý phần cuối và lấy token đầu. KV tổng hợp có thể làm đầu ra lặp và tăng tỷ lệ chấp nhận draft. Dùng kết quả để kiểm tra cơ chế và chi phí decode. Đánh giá chất lượng hoặc tốc độ coding thực tế cần prompt nạp đầy đủ.

### Thử nghiệm P17

Xem [kết quả, giới hạn và lệnh ABBA](results/mi50-p17.md). Chạy từng phép đo GPU tuần tự. Bản P16 gốc phải được lưu trước khi build P17. Kiểm tra SHA-256 theo báo cáo.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.p17_prompt
build-native-hip/muse-attn --check-invariant
build-native-hip/muse-attn --check-sparse
build-native-hip/muse-attn --bench-sparse-select
.venv/bin/python -m tools.bench_probe_ab --base .local/p17/muse-run-p16 \
  --new build-native-hip/muse-run --base-arg=--inv-shift --base-arg=8 \
  --new-arg=--inv-shift --new-arg=9 --new-arg=--inv-compact \
  --positions 8192 131072 262144 --rounds 6 --tokens 48 --out .local/p17/ab.json
```

- `--inv-compact` yêu cầu `--adaptive-split-k` và Global Q4. Cố định cùng shift và compact trong cả phiên, kể cả target đối chứng khi kiểm tra greedy của DFlash hoặc lookup.
- `--sparse-prefill adaptive` chọn K theo vị trí đầu chunk. `--sparse-dense-mask 0x1ffe` giữ dense ở mọi layer Global trừ layer 3. Để đánh giá riêng layer Global thứ j, dùng mask `8191 ^ (1 << j)` với j từ 0 tới 12. Giới hạn capacity 262.144, kể cả đầu ra. Khi đo needle với 16 token sinh, độ dài tối đa là 262.128.
- `tools.bench_longctx --append 256 --cache-replay` đo đủ năm bước từ cold đến khôi phục. So sánh `restore_exact`, `greedy_exact`, số token cache và TTFT trước khi thay đổi chính sách lưu phiên.
- `tools.probe_speculation --inv-shift 9 --inv-compact --draft-block 8 --modes dflash --abba` chạy target, DFlash, DFlash, target. Chọn 4, 8, 16 hoặc adaptive. Các chu kỳ hiệu chỉnh đã nằm trong tổng thời gian.

### Chẩn đoán P17

Dùng cùng prompt throughput đã tạo bằng `tools.p17_prompt`. Chọn hai đoạn ID rời nhau. Mỗi lần bật `--audit-sparse-pos` cần adaptive Q4 dense, chunk 512, vị trí bắt đầu chia hết cho 512 và chunk nằm trong khoảng [16.384, 262.144). Để nhận đủ 117 dòng `sparse_audit` trên stderr, chạy cold prefill một lần, không bật QK int8 hoặc sparse prefill. Phép đo làm đồng bộ GPU ở mỗi layer, chỉ dùng để đối chiếu sai số.

```bash
unset HSA_OVERRIDE_GFX_VERSION
d=.local/p17
py=.venv/bin/python
$py -c 'import json,sys; print(json.dumps(json.load(sys.stdin)[32768:65536]))' \
  < "$d/prompt.json" > "$d/second.json"
for name in prompt second; do
  $py -m tools.bench_longctx --ids "$d/$name.json" --lengths 32768 --runs 1 \
    --tokens 129 --out "$d/$name-audit.json" -- --audit-sparse-pos 32256 \
    2> "$d/$name-audit.log"
done
$py -m tools.p17_calibrate "$d/prompt-audit.log" "$d/second-audit.log" > "$d/calibration.json"
$py -m tools.bench_p17 --lengths 0 1024 --fixed-blocks --tokens 32 > "$d/stream.jsonl"
build-native-hip/muse-gemm --bench-metadata
```

Đo cache ở biên Split-K với prefix nhân tạo, dùng `--verify-cache` để đối chiếu dữ liệu sao lưu, trạng thái sampler và các token tiếp theo.

```bash
unset HSA_OVERRIDE_GFX_VERSION
for mib in 0 64 512; do
  build-native-hip/muse-run --model .local/glimmer-target.mi50 --capacity 32896 \
    --chunk 512 --ids 200000,40,104,324,10733 --adaptive-split-k --inv-compact \
    --synthetic-cache-prefix --verify-cache 32765 --kv-cache-vram-mib "$mib"
done
```

Tái lập holdout Python bằng CPython 3.12.15 và tokenizer target. Tách 20.480 token prefix và 33 ID kế tiếp để đánh giá 32 bước teacher forcing. Chỉ lưu ID cục bộ.

```bash
unset HSA_OVERRIDE_GFX_VERSION
d=.local/p17
.venv/bin/python - <<'PY'
import hashlib
import inspect
import json
from pathlib import Path
from tokenizers import Tokenizer

path = Path(inspect.__file__)
sha = hashlib.sha256(path.read_bytes()).hexdigest()
assert sha == "5c54ebf0bfdc25397750e5d0f63800751650ee50e65325ff3ea4069c9bfa5f75"
tok = Tokenizer.from_file(".local/target/tokenizer.json")
ids = [200000] + tok.encode(path.read_text(), add_special_tokens=False).ids
spec = {"prefix_len": 20480, "source": "CPython 3.12.15 Lib/inspect.py " + sha, "ids": ids[:20513]}
Path(".local/p17/inspect.json").write_text(json.dumps({"python_inspect": spec}))
PY
.venv/bin/python -m tools.eval_attention_quality --ref-binary "$d/muse-run-p16" \
  --ref-arg=--adaptive-split-k --cand-arg=--adaptive-split-k \
  --cand-arg=--sparse-prefill --cand-arg=adaptive --suite "$d/inspect.json" \
  --prefix-len 20480 --gen-tokens 32 --out "$d/inspect-quality.json"
```

### Gate/Up và SwiGLU trên MI50

`--fuse-gate-up` yêu cầu `--adaptive-split-k`. Engine áp dụng cho prefill target có số hàng chia hết cho 64, dùng tile 64×64 với 4×4 phần tử mỗi thread. Các chunk lẻ, LoRA, verify và decode giữ đường cũ. Cờ không thay đổi định dạng trọng số hoặc KV. Dùng cùng binary ở hai nhánh để đo riêng tác động của cờ trên máy hiện tại.

```bash
unset HSA_OVERRIDE_GFX_VERSION
b=build-native-hip
d=.local/p17
$b/muse-gemm --bench-gate-fusion
.venv/bin/python -m tools.bench_longctx --base "$b/muse-run" --binary "$b/muse-run" \
  --new-arg=--fuse-gate-up --lengths 512 2048 --tokens 17 --runs 10 \
  --ids "$d/prompt.json" --out "$d/fusion-abba.json"
.venv/bin/python -m tools.eval_attention_quality --mode needle \
  --ref-binary "$d/muse-run-p16" --cand-arg=--adaptive-split-k \
  --cand-arg=--sparse-prefill --cand-arg=adaptive --lengths 20480 \
  --depths 0.1 0.5 0.9 --needle-filler "$d/prompt.json" --out "$d/sparse-needle.json"
```

### Nghiệm thu P17-07

Đo hai cấu hình dense trên cùng binary. Cả hai dùng shift 8. Nhánh thứ hai bật fusion và DFlash adaptive. Dùng một GPU, chạy tuần tự, giữ nguyên binary và bộ ID từ đầu tới cuối. Cần bản P16 lưu riêng, tokenizer, template ATEM và hai container target, assistant. Đặt `d` vào một thư mục mới cho mỗi lần đo.

```bash
set -eu
unset HSA_OVERRIDE_GFX_VERSION
d=.local/p17-integration
py=.venv/bin/python
b=build-native-hip
$py -m tools.p17_prompt
$py -m tools.p17_integration inputs "$d"
$py -m tools.bench_p17 --integration --lengths 0 1024 --tokens 32 > "$d/short.jsonl"
$py -m tools.bench_longctx --base "$b/muse-run" --binary "$b/muse-run" \
  --ids "$d/code.json" --lengths 32768 --tokens 129 --runs 2 \
  --new-arg=--fuse-gate-up --new-arg=--assistant \
  --new-arg=.local/glimmer-assistant.mi50 --new-arg=--draft-block \
  --new-arg=adaptive --out "$d/long.json"
$py -m tools.eval_attention_quality --ref-binary .local/p17/muse-run-p16 \
  --ref-arg=--adaptive-split-k --cand-arg=--adaptive-split-k --cand-arg=--fuse-gate-up \
  --suite "$d/quality-input.json" --prefix-len 128 --gen-tokens 32 --out "$d/quality.json"
$b/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 \
  --capacity 8192 --chunk 128 --max-tokens 64 --adaptive-split-k --inv-shift 8 \
  --fuse-gate-up --ids 200000,40,104,324,10733,159276,1556,198 --test-dflash > "$d/dflash.json"
$py -m tools.p17_integration report "$d" > "$d/report.json"
```

`report` kiểm tra thứ tự ABBA, hash binary, ID vào/ra, độ dài cold prefill, số token assistant bỏ qua và đủ năm miền chất lượng. Nếu có `full-commit.json` từ bản cũ, lệnh cũng đối chiếu prompt và chuỗi sinh của bản đó. Mục `checks` báo riêng ngưỡng hồi quy 2% cho từng loại độ trễ và tốc độ decode. Lệnh vẫn xuất kết quả khi một ngưỡng không đạt. Một vòng ABBA dùng để sàng lọc, chưa đủ kết luận chênh lệch nhỏ hoặc phát hành preset.

Để kiểm tra đường lưu checkpoint, chạy thêm một cặp trên 2.577 token. Với chunk 512, `dflash_skipped_prefill_tokens` phải bằng 512 khi không dùng cache phiên và bằng 0 khi lưu checkpoint mỗi 512 token. Kiểm tra `greedy_exact` và số ID sinh của cả hai lượt.

```bash
$py -m tools.bench_longctx --base "$b/muse-run" --binary "$b/muse-run" \
  --lengths 2577 --tokens 17 --runs 1 --ids "$d/code.json" \
  --new-arg=--kv-cache-vram-mib --new-arg=512 \
  --new-arg=--kv-cache-checkpoint-tokens --new-arg=512 --out "$d/checkpoint.json" \
  -- --fuse-gate-up --assistant .local/glimmer-assistant.mi50 --draft-block adaptive
```

### Kiểm tra P18

[Lệnh đo kernel, ABBA và khôi phục checkpoint](results/mi50-p18.md#tái-lập) dùng cùng ID đầu vào với P17. Lưu binary P17 vào `.local/p18/p17` trước khi build bản mới. Chạy từng phép đo GPU tuần tự với `HSA_OVERRIDE_GFX_VERSION` đã bỏ đặt.

### Đo chi phí DFlash P18-03

Chạy với tokenizer và hai container trong `.local`. Dùng thư mục mới cho từng lần đo.

```bash
unset HSA_OVERRIDE_GFX_VERSION
d=.local/p18a
mkdir -p "$d"
sha256sum build-native-hip/muse-run >"$d/binary.sha"
.venv/bin/python -m tools.bench_p18_draft --tokens 49 >"$d/all.jsonl"
sha256sum -c "$d/binary.sha"
.venv/bin/python -m tools.bench_p18_draft --report "$d/all.jsonl" >"$d/report.json"
```

`--profile-draft` chỉ dùng với `muse-run --serve --assistant <path>`. Khi DFlash hoạt động, JSONL ghi thời gian HIP event bằng ms cho `draft_fwd_ms`, `draft_head_ms`, `draft_selector_ms`, `verify_ms`, `rollback_ms`, `prefill_commit_ms` và `decode_commit_ms`. Đo chi tiết tách graph draft thành nhiều phần. Khi đo tốc độ phục vụ thông thường, bỏ cờ này. [Kết quả và giới hạn](results/mi50-p18.md#p18-03--chọn-block-dflash).

### Đo GEMM P18-01

Dùng Bash từ gốc repo. Lưu binary P18-03 trước khi thay đổi mã hoặc dùng bản build thường làm nền khi tái kiểm tra. Dùng thư mục mới và lưu binary nền dưới tên `base`. Bản thử chỉ bật khi biên dịch với `MUSE_BENCH_NEXT_GROUP`. Chỉ build target `muse-run` trong thư mục thử, đo microbenchmark bằng bản thường.

```bash
set -e
unset HSA_OVERRIDE_GFX_VERSION
d=.local/p18b
mkdir -p "$d"
cp -n build-native-hip/muse-run "$d/base"
cmake --build build-native-hip -j
cmake -S . -B "$d/candidate" -DMUSE_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_FLAGS=-DMUSE_BENCH_NEXT_GROUP
cmake --build "$d/candidate" --target muse-run -j
.venv/bin/python -m tools.p17_prompt
build-native-hip/muse-gemm --bench-pipeline >"$d/micro3.jsonl"
ids=$(.venv/bin/python -c 'import json; print(",".join(map(str,json.load(open(".local/p17/prompt.json"))[:128])))')
for bin in base candidate/muse-run; do
  name=base
  if [[ "$bin" != base ]]; then name=new; fi
  .venv/bin/python -m tools.bench_longctx --binary "$d/$bin" --lengths 2048 8192 32768 \
    --runs 1 --tokens 17 --ids .local/p17/prompt.json --out "$d/$name.json"
done
for bin in base candidate/muse-run; do
  "$d/$bin" --model .local/glimmer-target.mi50 --chunk 512 --capacity 1024 \
    --ids "$ids" --dump-dir "$d/$bin-trace"
done
.venv/bin/python -m tools.report_p18_gemm "$d" >"$d/report.json"
```

[Trình kiểm tra](../tools/report_p18_gemm.py) yêu cầu đủ 24 phép đo, không có bộ nhớ private, khớp trace fixed và ID greedy ở cả ba độ dài. Chạy thêm kiểm tra ISA theo hướng dẫn chung trước khi quyết định đổi kernel.

### Đo Global Attention P18-02

Dùng Bash và một thư mục mới. Lưu binary P18-01 dưới tên `base` trước khi build hoặc dùng binary thường khi tái kiểm tra. Cờ biên dịch `MUSE_BENCH_LDS` chọn XOR K (1), V (2) hoặc cả hai (3) cho Global Q4 prefill adaptive với M từ 128. Bản thường dùng 0.

```bash
set -e
unset HSA_OVERRIDE_GFX_VERSION
d="$PWD/.local/p18c"
model="$PWD/.local/glimmer-target.mi50"
mkdir -p "$d"
cp -n build-native-hip/muse-run "$d/base"
cmake --build build-native-hip -j
cmake -S . -B "$d/candidate" -DMUSE_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_FLAGS=-DMUSE_BENCH_LDS=2
cmake --build "$d/candidate" --target muse-run -j
.venv/bin/python -m tools.p17_prompt
for n in 32768 131072; do
  mkdir "$d/$n"
  (cd "$d/$n" && rocprofv3 -d "$PWD" -f csv --kernel-trace -- "$d/base" \
    --model "$model" --chunk 512 --capacity $((n+256)) --adaptive-split-k \
    --max-tokens 5 --probe-pos $((n-512)) --probe-prefill >log 2>&1)
done
build-native-hip/muse-attn --bench-lds >"$d/lds.jsonl"
ids=$(.venv/bin/python -c 'import json; print(",".join(map(str,json.load(open(".local/p17/prompt.json"))[:512])))')
for bin in "$d/base" "$d/candidate/muse-run"; do
  "$bin" --model "$model" --capacity 1024 --chunk 512 --adaptive-split-k \
    --ids "$ids" --dump-dir "$bin-trace"
done
.venv/bin/python -m tools.bench_longctx --base "$d/base" --binary "$d/candidate/muse-run" \
  --lengths 4096 --runs 2 --tokens 17 --ids .local/p17/prompt.json --out "$d/ab.json"
.venv/bin/python -m tools.report_p18_attention "$d" >"$d/report.json"
build-native-hip/muse-attn --check-invariant >"$d/invariants.jsonl"
build-native-hip/muse-attn --check-long-reduce
```

[Kết quả](results/mi50-p18.md#p18-02--global-attention) gồm số đo theo lớp và thời gian xử lý prompt thật. Giữ riêng các phép đo có profiler và ABBA.

### Đo decode P18-05

Chạy Bash từ gốc repo, dùng thư mục mới. Hai cờ thử chỉ dùng khi biên dịch các binary riêng. Đo tuần tự trên một MI50.

```bash
set -e
unset HSA_OVERRIDE_GFX_VERSION
d="$PWD/.local/p18d"
mkdir "$d"
cmake --build build-native-hip -j
cp build-native-hip/muse-run "$d/base"
for mode in candidate single; do
  flag=MUSE_BENCH_DECODE_PAIR
  if [[ $mode == single ]]; then flag=MUSE_BENCH_OUT_SINGLE; fi
  cmake -S . -B "$d/$mode" -DMUSE_HIP=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_FLAGS="-D$flag"
  cmake --build "$d/$mode" --target muse-run muse-gemm -j
done
cmake --build "$d/candidate" --target muse-lm-head -j
cp "$d/candidate/muse-run" "$d/pair"
.venv/bin/python -m tools.p17_prompt
tools/profile-p18-decode.sh "$d" base pair single
args=(--base "$d/base" --lengths 2048 --runs 2 --tokens 129 --ids .local/p17/prompt.json)
.venv/bin/python -m tools.bench_longctx "${args[@]}" --binary "$d/base" --new-arg=--no-graph --out "$d/graph.json"
.venv/bin/python -m tools.bench_longctx "${args[@]}" --binary "$d/pair" --out "$d/ab.json"
.venv/bin/python -m tools.bench_longctx "${args[@]}" --binary "$d/single/muse-run" --out "$d/single.json"
"$d/candidate/muse-gemm" --check-interleaved >"$d/gemm.json"
"$d/single/muse-gemm" --check-interleaved >"$d/single-gemm.json"
"$d/candidate/muse-lm-head" >"$d/lm.json"
.venv/bin/python -m tools.report_p18_decode "$d" >"$d/report.json"
```

[Phân tích kết quả](results/mi50-p18.md#p18-05--gemv-và-lm-head) tách probe KV trung tính ở 32K khỏi số đo p50 và p95 trên prompt thật 2K.

### Kiểm tra gateway và nghiệm thu P18

Dùng môi trường có HTTPX, Uvicorn, FastAPI, tokenizer và template ATEM. Benchmark gateway tự tạo khóa tạm và mở cổng ngẫu nhiên trên loopback. Dùng Python 3.11 trở lên cho `asyncio.timeout`. Phép đo cuối cần binary P17 đã lưu trong bước P18-04. Đối chiếu SHA-256 với báo cáo P18 trước khi chạy.

```bash
set -e
unset HSA_OVERRIDE_GFX_VERSION
d=.local/p18f
mkdir -p "$d"
.venv/bin/python -m tools.bench_p18_gateway >"$d/gateway.json"
.venv/bin/python -m tools.p18_holdout "$d/ids.json"
.venv/bin/python -m tools.bench_longctx --base .local/p18/p17 --binary build-native-hip/muse-run \
  --lengths 512 4096 --runs 6 --tokens 33 --ids "$d/ids.json" --out "$d/ab.json" -- \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive \
  --kv-cache-vram-mib 1024 --kv-cache-checkpoint-tokens 4096
.venv/bin/python -m tools.report_p18_integration "$d/ab.json" >"$d/report.json"
```

[Kiểm tra gateway](results/mi50-p18.md#p18-06--gateway-và-cache-phiên) và [nghiệm thu](results/mi50-p18.md#p18-07--nghiệm-thu) dùng hai cấu hình tách biệt. Mỗi lượt đo hiệu năng chỉ có một worker GPU.

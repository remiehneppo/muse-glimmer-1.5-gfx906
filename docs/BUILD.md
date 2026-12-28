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

# Hướng dẫn Build, Triển khai và Vận hành MI-Kernel

Tài liệu này hướng dẫn từng bước từ cài đặt môi trường, biên dịch host/HIP (`gfx906`), chuẩn bị trọng số Meta QAT `.mi50`, khởi chạy các chế độ suy luận (CLI, Interactive Chat, HTTP OpenAI Gateway, Dashboard, JSONL `--serve`) đến kiểm định hệ thống và xử lý sự cố.

Xem [Kiến trúc hệ thống](ARCHITECTURE.md) để hiểu chi tiết thiết kế kernel, công thức toán học và ý nghĩa từng tham số tối ưu.

---

## 1. Yêu cầu hệ thống

| Thành phần | Yêu cầu | Ghi chú |
|---|---|---|
| Hệ điều hành | Linux x86-64 | Đã kiểm chứng trên Ubuntu / Linux kernel hỗ trợ `amdgpu` và `O_DIRECT`. |
| GPU (khi chạy suy luận) | 1× AMD Instinct MI50 32 GiB (`gfx906`) | 60 CU, Wave64, PCI `0x1002:0x66a0`, 30–32 GiB HBM2. **Bắt buộc `unset HSA_OVERRIDE_GFX_VERSION`** trước mọi lệnh GPU. |
| ROCm & Trình biên dịch | ROCm (đã xác minh `7.14.0-3`) với AMD Clang/HIP (`clang++`, `llvm-readelf`, `llvm-objdump`) | CMake `>= 3.22`, hỗ trợ C++20. |
| Python | Python `3.10` – `3.12` (khuyến nghị `3.12` + `uv`) | Lõi dùng `numpy==1.26.4`; Gateway dùng `tools/requirements-server.txt`. |
| Thư viện hệ thống tùy chọn | `libcrypto` + `openssl/evp.h`, `liblz4`, OpenMP | `libcrypto` tăng tốc `--verify-sha` gấp `15,6×`; `liblz4` bật tùy chọn `--kv-cache-compression lz4`; OpenMP tăng tốc CPU reference. |
| Dung lượng đĩa | `>= 35 GB` trống (khuyến nghị NVMe) | `~14,4 GB` shard nguồn + `~14,4 GB` target `.mi50` + `~1,8 GB` assistant `.mi50` (tùy chọn). |

---

## 2. Thiết lập môi trường Python

Chạy từ thư mục gốc repository:

```bash
# Tạo virtualenv với Python 3.12 (dùng uv hoặc python3 -m venv)
test -d .venv || uv venv --python 3.12 .venv
. .venv/bin/activate

# 1. Cài phụ thuộc lõi (converter, unit tests, telemetry, benchmarks)
uv pip install -r requirements.txt

# 2. Cài phụ thuộc HTTP Gateway, Dashboard và CLI chat
uv pip install -r tools/requirements-server.txt
```

Nếu chỉ cần chạy kiểm thử host mà chưa cài gateway, bước (1) là đủ.

---

## 3. Hướng dẫn Build

Luôn dùng thư mục build tách biệt (`build-native`, `build-native-hip`, `build-ref`) để tránh trộn binary giữa các cấu hình.

### 3.1. Build CPU Host và kiểm thử offline (`build-native`)

Không cần GPU hay ROCm. Giữ `.venv` đang kích hoạt khi cấu hình CMake để CTest dùng đúng Python.

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j"$(nproc)"
ctest --test-dir build-native --output-on-failure
.venv/bin/python -m unittest discover -v
```

### 3.2. Build Native MI50 HIP (`build-native-hip`) và kiểm toán ISA `gfx906`

Trỏ `ROCM_PATH` tới thư mục cài đặt ROCm (mặc định `/opt/rocm`):

```bash
R="${ROCM_PATH:-/opt/rocm}"
export ROCM_PATH="$R" HIP_PATH="$R" PATH="$R/bin:$R/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$R/lib:$R/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S . -B build-native-hip -DCMAKE_BUILD_TYPE=Release -DMUSE_HIP=ON \
  -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" \
  -DCMAKE_PREFIX_PATH="$R" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$R"

cmake --build build-native-hip -j"$(nproc)"
```

Lệnh trên biên dịch 10 binary HIP mặc định trong `build-native-hip/`: `muse-run`, `muse-w4a16`, `muse-kv-q4`, `muse-lm-head`, `muse-attn`, `muse-gemm`, `muse-swiglu`, `muse-norm`, `muse-unpack`, `muse-probe` cùng toàn bộ CTest host, plus GPU test/bench targets `spec-sampling-test`, `bench-dflash-context`, `bench-vision` (13 ISA-audited HIP units total) và `check-isa` CMake target.

Optional shard 4 vision conversion: `.venv/bin/python -m tools.convert_vision --fetch` (see `tools/vision.py` / `tools/bench_vision.py`).

Chạy 2 cổng kiểm chứng bắt buộc ngay sau khi build:

```bash
# 1. Toàn bộ 20 bộ CTest (19 bộ C++ host + 1 bộ Python unittest)
ctest --test-dir build-native-hip --output-on-failure

# 2. Kiểm toán tĩnh ISA gfx906 (Wave64, 0 spill, 0 dynamic stack, kiểm tra rò rỉ kernel)
./tools/check-isa.sh build-native-hip/isa

# 3. Xác minh phần cứng MI50 và băng thông thực tế
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-probe
```

### 3.3. Build thư viện CPU Reference (`build-ref`, tùy chọn)

Chỉ cần khi muốn tự sinh lại fixture trace CPU 52 lớp để đối chiếu số học:

```bash
cmake -S . -B build-ref -DCMAKE_BUILD_TYPE=Release -DMUSE_REFERENCE=ON -DCMAKE_CXX_FLAGS=-march=native
cmake --build build-ref -j"$(nproc)"
```

---

## 4. Chuẩn bị Model, Tokenizer và Artifact

Có thể tải trực tiếp bộ `.mi50` v1 đã convert sẵn từ Hugging Face (mục 4.0) hoặc tự convert từ safetensors Meta gốc vào `.local/` (mục 4.1–4.3).

### 4.0. Tải nhanh bộ `.mi50` v1 đã convert sẵn từ Hugging Face

Repo công khai [`tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50`](https://huggingface.co/tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50) đóng gói sẵn `glimmer-target.mi50`, `glimmer-assistant.mi50`, `glimmer-vision.mi50`, tokenizer/config và `SHA256SUMS.txt` (lossless repack từ revision ghim của Meta):

```bash
# Cách 1: Truyền trực tiếp cờ -hf (mặc định bind 127.0.0.1:8000; dùng --host tailscale nếu muốn expose Tailscale)
tools/serve.sh -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50

# Cách 2: Tải thủ công, kiểm SHA-256 và trỏ qua cờ -m
hf download tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50 --local-dir /path/to/muse-glimmer-1.5-gfx906
cd /path/to/muse-glimmer-1.5-gfx906 && sha256sum -c SHA256SUMS.txt
```

### 4.1. Target Model (`Muse-Glimmer-1.5-30B-INT4`)

Manifest [tools/target.json](../tools/target.json) ghim revision `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` (3 shard text, bỏ shard 4 vision):

```bash
# 1. Kiểm tra metadata và tải shard + tokenizer + chat_template
.venv/bin/python -m tools.check_meta --all-shapes
.venv/bin/python -m tools.fetch_target .local/target
.venv/bin/python -m tools.checkpoint .local/target > .local/verified.json

# 2. (Tùy chọn) Kiểm tra tokenizer & chat template khớp chuẩn Meta
uv run --no-project --with transformers==5.27.1 --with jinja2 --with numpy==1.26.4 \
  python -m tools.check_tokenizer .local/target

# 3. Đóng gói sang .local/glimmer-target.mi50 (629 section, tự kiểm SHA-256 trước khi công bố)
.venv/bin/python -m tools.convert .local/target .local/glimmer-target.mi50

# 4. Kiểm toán đảo ngược từng byte với safetensors nguồn
.venv/bin/python -m tools.audit_artifact .local/target .local/glimmer-target.mi50
```

### 4.2. Assistant DFlash-2 W4A16 (tùy chọn)

Manifest [tools/assistant.json](../tools/assistant.json) ghim revision `1966a87abdb368b106ae19d1382667ecf6d0b928`:

```bash
.venv/bin/python -m tools.fetch_assistant .local/assistant
.venv/bin/python -m tools.convert_assistant .local/assistant .local/glimmer-assistant.mi50 \
  --target-config .local/target/config.json
```

### 4.3. Adapter LoRA (tùy chọn)

Tải và xác minh SHA-256 ba adapter (`AtomicChat`, `mrfakename`, `meepen`) từ `docs/results/p7-adapters.json` vào `.local/adapters/<tên>/`:

```bash
.venv/bin/python - <<'PY'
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
            raise ValueError(f"checksum mismatch: {name}")
        (root / name).write_bytes(data)
print("OK: all pinned LoRA adapters verified")
PY
```

### 4.4. Kiểm tra ngân sách VRAM trước khi chạy

```bash
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-run --vram-matrix --chunk 512 --kv-cache-vram-mib 4096
```

---

## 5. Hướng dẫn khởi chạy hệ thống

> **Lưu ý chung cho mọi lệnh GPU:** Luôn chạy `unset HSA_OVERRIDE_GFX_VERSION` trong shell hiện tại. Trên cùng một card MI50 chỉ chạy **một** tiến trình `muse-run` / `tools.server` tại một thời điểm (không đặt `--workers > 1` ở Uvicorn).

Preset `tools/serve.sh`, CLI và `tools.server` đều tắt LoRA mặc định; khi chỉ định `--adapter <tên>` (`mrfakename`, `AtomicChat`, `meepen`) hoặc `MUSE_ADAPTER=<tên>`, hệ thống tự tải adapter từ repo gốc đã ghim trong `docs/results/p7-adapters.json` vào cache cục bộ (`~/.cache/muse-glimmer/adapters`) và xác minh SHA-256 nếu máy chưa có sẵn. Preset Tailscale cần `MUSE_API_KEYS` hoặc `--api-keys-file`. Chỉ chọn `--allow-anonymous` tường minh khi chấp nhận dùng chung workspace. L2 được giới hạn theo MemAvailable sau khi chừa 4 GiB cho hệ thống, có thể giảm về 0.

Theo [khuyến nghị của Meta](https://dev.meta.ai/docs/muse-glimmer/settings), `muse-run` khi sinh văn bản thông thường, `muse-run --serve`, `tools.chat` và `tools.server` mặc định dùng `--temp 1.0 --top-k 64 --top-p 0.95`. Hai API nhận `temperature`, `top_k` và `top_p` theo từng request. Giao thức JSONL của `muse-run --serve` dùng khóa `temp` thay cho `temperature`.

Để dùng DFlash-2 khi đã nạp assistant, đặt `temperature=0` trong request hoặc khởi động server với `--temp 0`. Khi gọi trực tiếp `tools.server`, sampling mặc định dùng target. Khi chạy trực tiếp một lượt với `--assistant` hoặc `--prompt-lookup`, đo bằng `--bench` hoặc chạy đối chứng greedy, CLI vẫn mặc định dùng `--temp 0`.

#### Chọn dung lượng context

`tools/serve.sh --host 127.0.0.1 --context-size 128K` đặt tổng ngân sách prompt và đầu ra là 131.072 token. Có thể dùng `--ctx-size` hoặc `--capacity` thay cho `--context-size`. Tham số dòng lệnh ưu tiên hơn `MUSE_CAPACITY`. Mặc định là 256K, tối đa 1M (1.048.576 token), tối thiểu bằng `MUSE_CHUNK` (mặc định 512). Dùng `--dry-run` để xem ước tính VRAM trước khi chạy. Dung lượng thực tế phụ thuộc bộ nhớ trống.

#### Thử nghiệm sampling DFlash-2 (P20)

Cả CLI, gateway và `tools/serve.sh` nhận `--spec-draft-sampling`. Giữ `off` để chỉ dùng DFlash-2 cho greedy. Chọn `greedy` để đối chiếu Sample-and-Match, `probabilistic` để lấy mẫu có hiệu chỉnh hoặc `auto` để đo chi phí và tự chọn. Ảnh, Top-K bằng 0 hoặc lớn hơn 64 và assistant lệch context dùng target. Top-K bằng 1 vẫn là greedy.

```bash
unset HSA_OVERRIDE_GFX_VERSION
MODEL_DIR=$(python3 tools/model_dir.py)
build-native-hip/muse-run --model "$MODEL_DIR/glimmer-target.mi50" \
  --assistant "$MODEL_DIR/glimmer-assistant.mi50" --draft-block 8 \
  --spec-draft-sampling greedy --temp 1 --top-k 64 --top-p 0.95 --seed 906 \
  --ids 200000,40,104,324,10733,159276,1556,198 --max-tokens 64 --bench

# Kiểm tra kernel độc lập, có thể thêm đường dẫn logits.bin gồm ít nhất 16 hàng FP32
build-native-hip/spec-sampling-test
```

Đối chiếu ID trên lịch cố định bằng cách bỏ `--assistant` và giữ seed. Chỉ bật `--profile-draft` khi cần thời gian GPU từng pha. Request có trace hoặc profile dùng số đo Auto riêng và giữ nguyên hiệu chỉnh của các request thường. Khi đo throughput, tắt trace và profile. Preset `tools/serve.sh` mặc định dùng `--spec-draft-sampling probabilistic --draft-block 4 --temp 1 --top-k 64 --top-p 0.95 --seed 906` theo [kết quả 256K](results/mi50-dflash-auto.md). Chế độ này có thể chậm hơn target ở context ngắn và sinh chuỗi khác với cùng seed. Với tải hỗn hợp, dùng `--spec-draft-sampling auto`. Khi chưa chỉ định block, các chế độ ngoài probabilistic dùng `adaptive`. Dùng `--no-assistant` để tắt hẳn DFlash-2. Cấu hình Pi giữ nguyên. Xem [báo cáo P20](results/mi50-p20.md).

Khi kiểm tra DFlash, xem `draft_source`, `spec_fallback_reason`, `verified_emitted`, `standalone_tokens` và `tokens_per_cycle` trong JSONL hoặc metrics của lượt cuối. Hai bộ đếm token loại trừ token đầu. `dflash_mean_tokens_per_cycle` giữ cách tính cũ gồm cả bước đơn, còn dashboard hiển thị `tokens_per_cycle` chỉ tính token từ verify. `muse_dflash_active` yêu cầu có vòng verify của assistant. Các chỉ số DFlash trên gateway được đặt về 0 khi lượt mới không chạy assistant. Xem [đối chứng Auto và benchmark snapshot](results/mi50-dflash-auto.md) trước khi chọn cấu hình.

JSONL trả `spec_sampling_mode`, `spec_fallback_reason`, `accepted_tokens`, `rejected_tokens`, `tokens_per_cycle` và `spec_ms_per_token`. Các thời gian chưa đo (kể cả `verify_ms`) và `spec_speedup` khi thiếu đối chứng có giá trị `null`. Với stop dạng văn bản, gateway có thể gửi `token_ack:true` trong request streaming. Khi nhận dòng token có `ack:true`, client phải trả một dòng `next` hoặc `stop` để kết thúc đúng tại token vừa nhận.

Xem [log inference và trace từng layer](INFERENCE_LOGGING.md) để bật đo GPU theo request và phân tích p50/p95.

### 5.1. Chạy suy luận trực tiếp bằng `muse-run`

```bash
unset HSA_OVERRIDE_GFX_VERSION

# Suy luận một lượt và đo tốc độ (mặc định --mode grouped --kv-mode q4)
build-native-hip/muse-run \
  --model .local/glimmer-target.mi50 \
  --capacity 32768 --chunk 512 --adaptive-split-k \
  --ids 200000,40,104,324,10733,159276,1556,198 \
  --max-tokens 64 --warmup --bench

# Đo chi tiết thời gian nạp model (tùy chọn --direct-io cho đọc lạnh NVMe, --verify-sha kiểm SHA-256)
build-native-hip/muse-run \
  --model .local/glimmer-target.mi50 \
  --ids 200000,101 --max-tokens 1 --direct-io --startup-breakdown

# Chạy kèm DFlash-2 speculative decoding (greedy, --draft-block adaptive)
build-native-hip/muse-run \
  --model .local/glimmer-target.mi50 \
  --assistant .local/glimmer-assistant.mi50 \
  --draft-block adaptive --capacity 32768 --chunk 512 --adaptive-split-k \
  --ids 200000,40,104,324,10733,159276,1556,198 \
  --max-tokens 128 --bench-dflash

# Chạy kèm GPU LoRA (mặc định tắt; ví dụ meepen strength=1.0)
build-native-hip/muse-run \
  --model .local/glimmer-target.mi50 \
  --adapter meepen --adapters-dir .local/adapters --adapter-strength 1.0 \
  --capacity 8192 --chunk 512 --adaptive-split-k \
  --ids 200000,40,104,324 --max-tokens 64 --bench
```

### 5.2. Chat tương tác trên terminal (`tools/chat.py`)

```bash
unset HSA_OVERRIDE_GFX_VERSION

# Chế độ giữ phiên (giữ model & KV prefix trên GPU qua muse-run --serve; lệnh nội bộ: /reset, /quit)
.venv/bin/python tools/chat.py \
  --interactive --capacity 32768 --chunk 512 --adaptive-split-k --max-tokens 256

# Chọn model kiểu llama.cpp từ thư mục local / tệp .mi50 hoặc trực tiếp từ Hugging Face
.venv/bin/python tools/chat.py -m /path/to/muse-glimmer-1.5-gfx906 --interactive
.venv/bin/python tools/chat.py -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50 "Giải thích ngắn gọn cơ chế Sliding Window Attention."

# Hoặc chạy một lượt
.venv/bin/python tools/chat.py \
  --adaptive-split-k --max-tokens 128 "Giải thích ngắn gọn cơ chế Sliding Window Attention."
```

### 5.3. Khởi chạy HTTP Gateway OpenAI-Compatible (`tools/server.py`)

`tools/serve.sh`, `tools/server.py` và `tools/chat.py` hỗ trợ cờ chọn model kiểu `llama.cpp` (và neo mọi đường dẫn mặc định theo gốc repo nên gọi được từ bất kỳ thư mục làm việc nào):
- `-m /path/to/dir` hoặc `-m /path/to/glimmer-target.mi50` (tự động suy ra `target/tokenizer.json`, `target/chat_template.jinja`, `adapters/`, và trong `serve.sh` tự suy ra `glimmer-assistant.mi50`, `glimmer-vision.mi50`).
- `-hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50` (hỗ trợ hậu tố `@revision` hoặc tiền tố `hf://`; tải qua `huggingface_hub.snapshot_download` và cache cục bộ).
- Khi chạy trực tiếp `tools.server`, truyền `--assistant auto` / `--vision auto` (hoặc `--assistant` / `--vision` không kèm đường dẫn) để tự lấy tệp tương ứng từ `-hf` hoặc `-m`.
- `tools/serve.sh` mặc định bind `127.0.0.1:8000`; truyền `--host tailscale` (hoặc `MUSE_HOST=tailscale`) để bind IP Tailscale IPv4 kèm yêu cầu xác thực.

Gateway kiểm tra SHA-256 của `tokenizer.json` và `chat_template.jinja` theo `tools/target.json` ngay khi khởi động, và mở giao diện dashboard trực tiếp tại `http://127.0.0.1:8000/dashboard`.

#### Cấu hình khóa API (Bắt buộc trừ khi bật `--allow-anonymous`)

Có 3 cách cấu hình ánh xạ `api_key -> workspace_id` (mỗi workspace được cô lập hoàn toàn KV cache và lịch sử `/v1/responses`):

```bash
# Cách 1: Biến môi trường (nhiều khóa phân cách bằng dấu phẩy)
export MUSE_API_KEYS="$(.venv/bin/python -c 'import secrets; print(secrets.token_hex(32))')=project_a"

# Cách 2: Truyền trực tiếp --api-key (lặp lại được)
#   --api-key "sk-secret-a=project_a" --api-key "sk-secret-b=project_b"

# Cách 3: Tệp JSON --api-keys-file keys.json với nội dung {"sk-secret-a": "project_a"}
```

#### Các cấu hình khởi chạy (Presets) khuyến nghị

**Preset A — Gateway đa phiên khuyến nghị (L1 HBM2 4 GiB + L2 RAM 16 GiB + DFlash-2 adaptive):**
Phù hợp cho nhiều phiên song song hoặc coding agent chuyển đổi phiên thường xuyên.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server \
  --host 127.0.0.1 --port 8000 \
  --capacity 32768 --chunk 512 --adaptive-split-k \
  --kv-cache-vram-mib 4096 --kv-cache-ram-mib 16384 \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive \
  --warmup
```

**Preset B — Một Coding Agent đơn lẻ ngữ cảnh dài (`128K`, giữ KV trực tiếp trên GPU):**
Tắt cả hai tầng snapshot để tận dụng cơ chế `rewind_last_chunk` khi sửa phần đuôi prompt mà không tốn thời gian sao lưu/khôi phục.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server \
  --host 127.0.0.1 --port 8000 \
  --capacity 131584 --chunk 512 --adaptive-split-k \
  --kv-cache-vram-mib 0 --kv-cache-ram-mib 0 \
  --warmup
```

**Preset C — Phát triển cục bộ không cần API key thật (Codex CLI / OpenCode / Cline / OpenAI SDK):**
Chỉ bind `127.0.0.1`; chấp nhận cả `Authorization: Bearer dummy`.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server \
  --allow-anonymous --host 127.0.0.1 --port 8000 \
  --capacity 32768 --chunk 512 --adaptive-split-k \
  --kv-cache-vram-mib 4096 \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive \
  --warmup
```

**Preset D — Gateway kèm GPU LoRA (`meepen`) và DFlash-2 greedy:**
Đặt `temperature=0` ở request để kích hoạt DFlash-2; request non-greedy vẫn tự động áp dụng LoRA trên target.

```bash
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server \
  --allow-anonymous --host 127.0.0.1 --port 8000 \
  --capacity 32768 --chunk 512 --adaptive-split-k \
  --kv-cache-vram-mib 4096 \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive \
  --adapter meepen --adapter-strength 1.0 --temp 0 \
  --warmup
```

> **Lưu ý bảo mật CORS:** CORS mặc định **tắt**. Nếu gọi từ ứng dụng web trình duyệt khác origin, truyền `--cors-origin http://localhost:3000` (có thể lặp lại).

#### Kiểm tra và kết nối Client

```bash
# 1. Kiểm tra sức khỏe và thống kê
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s 'http://127.0.0.1:8000/metrics?format=json' | python3 -m json.tool

# 2. Gọi /v1/responses (SSE streaming + giữ phiên qua X-Session-Id)
curl -N http://127.0.0.1:8000/v1/responses \
  -H "Authorization: Bearer ${MUSE_API_KEYS%%=*}" \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: task-1' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "input": "Explain the effect of git status.",
    "stream": true,
    "temperature": 0,
    "reasoning": {"effort": "low"}
  }'

# 3. Gọi /v1/chat/completions
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer ${MUSE_API_KEYS%%=*}" \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: task-1' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Viết hàm binary search bằng Python."}],
    "temperature": 0,
    "max_tokens": 256
  }'

# 4. Hủy một request đang chạy theo X-Request-Id
curl -X POST http://127.0.0.1:8000/v1/requests/my-req-id/cancel \
  -H "Authorization: Bearer ${MUSE_API_KEYS%%=*}"
```

Kết nối từ **OpenAI Python SDK / Coding Agent**:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="muse-glimmer-1.5-30b",
    messages=[{"role": "user", "content": "Hello MI50"}],
    temperature=0,
    extra_headers={"X-Session-Id": "agent-1"},
)
print(resp.choices[0].message.content)
```

Truy cập **Dashboard giám sát trực tiếp**: mở `http://127.0.0.1:8000/dashboard` trên trình duyệt. Khi chạy có API key (không bật `--allow-anonymous`), nhập Bearer token trên thanh tiêu đề dashboard để xác thực với `/dashboard/api/state` và `/dashboard/api/stream` (giới hạn tối đa 8 luồng SSE đồng thời).

Khi cập nhật [dashboard đa phiên](INFERENCE_LOGGING.md#dashboard-đa-phiên), tải lại trang để nhận HTML mới. Khi gateway còn chạy mã Python cũ, trình duyệt tự thu thập tốc độ từng slot từ lúc mở trang. Để nhận danh sách chi tiết hàng đợi và lịch sử tốc độ do máy chủ lưu, chờ các request và hàng đợi kết thúc rồi khởi động lại gateway với cấu hình hiện tại. Bước này xóa cache trong RAM và VRAM.

### 5.4. Chạy trực tiếp giao thức JSONL (`muse-run --serve`)

Dành cho tích hợp tiến trình con tin cậy không qua HTTP:

```bash
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-run \
  --model .local/glimmer-target.mi50 --serve \
  --capacity 32768 --chunk 512 --adaptive-split-k \
  --kv-cache-vram-mib 4096 --kv-cache-ram-mib 16384 \
  --kv-cache-max-sessions 32 --kv-cache-policy lru --kv-cache-compression native \
  --kv-cache-block-tokens 512 --kv-cache-checkpoint-tokens 4096 --kv-cache-min-tokens 512
```

Các thông điệp JSONL hợp lệ trên `stdin` (mỗi dòng 1 đối tượng JSON; hỗ trợ thêm `top_k`, `top_p`, `seed`, `token_ack`, `trace_layers`, và `rgb_frames` cho ảnh):

```jsonl
{"ids":[200000,101,102],"request_id":"r1","workspace_id":"project_a","session_id":"s1","stream":true,"max_tokens":32,"temp":0,"top_k":64,"top_p":0.95,"seed":906}
{"ids":[200000,101,102],"request_id":"r2","workspace_id":"project_a","session_id":"s1","stream":true,"token_ack":true,"trace_layers":false,"reset":true,"max_tokens":16,"temp":0}
{"clear_cache":"session","workspace_id":"project_a","session_id":"s1"}
{"clear_cache":"workspace","workspace_id":"project_a"}
{"clear_cache":"all"}
```

Các trường tuỳ chọn trong yêu cầu JSONL:

- `top_k`, `top_p`, `seed`: tham số sampling theo từng request.
- `token_ack`: khi `stream: true`, yêu cầu client gửi phản hồi `next` hoặc `stop` sau mỗi dòng token có `ack: true`.
- `trace_layers`: bật/tắt ghi nhận thời gian GPU từng layer cho request hiện tại.
- `rgb_frames`: chuỗi hex dữ liệu khung ảnh RGB đóng khung gửi kèm prompt khi bật `--vision`.

Khi `stream: true`, `stdout` phát từng dòng `{"token": <id>, "request_id": "..."}` và kết thúc bằng 1 bản ghi JSON tổng kết chứa `out_ids`, `ttft_ms`, `prefill_tokens_run`, `cached_tokens`, `decode_tok_s`, `vram_hits`, `ram_hits`, `dflash_*` (nếu bật `--assistant`). Riêng S=1, gửi tín hiệu `SIGUSR1` tới PID `muse-run` để hủy lượt đang chạy một cách an toàn mà không làm lệch luồng JSONL.

### Chế độ đa phiên P21 trên một MI50

Chọn một trong hai lệnh ở thời điểm khởi động. Chờ `active_slots` và `queued_requests` về 0 trước khi dừng tiến trình để đổi cấu hình. Khởi động lại sẽ xóa checkpoint trong RAM và VRAM.

```bash
./tools/serve.sh --batch-slots 3 --max-sessions 3 --vram-mib 10240
./tools/serve.sh --batch-slots 1
```

Launcher mặc định 3 slot ở 256K và 1 slot ở các kích thước khác. `--batch-slots` ưu tiên hơn `MUSE_BATCH_SLOTS`. Cấu hình 3 slot vẫn đang thử nghiệm vì chưa đạt mục tiêu giảm thời gian chờ ở 8–32 client. S=2..3 cần ngân sách L1 dương, chunk ít nhất 16×S, dense attention và tắt prompt lookup. `--max-sessions` giới hạn session trong cache. Tham số `--vram-mib` bao gồm phần trích cho slot bổ sung. Xem `muse_effective_l1_bytes` sau khi nhận request. Không chạy nhiều worker trên cùng MI50.

Client HTTP giữ nguyên API. Dùng `session_id` riêng cho các agent muốn chạy song song. Các request cùng workspace và session giữ FIFO từ trước bước token hóa. Có thể hủy cả request đang chuẩn bị. Nếu hủy quá hạn, gateway đợi các lượt khỏe kết thúc trước khi thu hồi worker bị treo và chạy tiếp hàng đợi. Request ảnh đợi độc quyền. Hủy qua `POST /v1/requests/{request_id}/cancel` với đúng workspace. Dashboard hiển thị từng slot.

Khi dùng trực tiếp JSONL ở S>1, thêm `"op":"submit"` và `"handle":"h1"` vào request. Mỗi lần submit dùng handle mới. Đợi bản ghi `accepted` có slot, sau đó đọc token và kết quả theo handle. Với `token_ack=true`, gửi `{"op":"ack","handle":"h1","ack":"next"}` hoặc đổi `next` thành `stop` cho từng token. Gửi `{"op":"cancel","handle":"h1"}` để hủy. Chờ bản ghi kết thúc trước khi dùng lại chỗ trống.

Đo gateway đang rảnh với URL thật và log cùng tiến trình. Chỉ thêm `--pi` nếu provider muse của Pi trỏ tới đúng endpoint. Công cụ ghi thời gian và số liệu phần cứng, không ghi nội dung hội thoại.

```bash
.venv/bin/python -m tools.bench_multi --url "$MUSE_URL" --clients 1,2,3,4,8,16,32 \
  --log .local/logs/inference.jsonl --require-overlap 3 --require-dflash \
  --max-tokens 128 --output .local/multi.json
```

Với gateway 3 slot rảnh, chạy `.venv/bin/python -m tools.verify_multi_queue --url "$MUSE_URL"` để kiểm tra hai phiên độc lập có thể chạy khi một phiên đang bận và có request tiếp theo trong hàng đợi. Thêm `--require-batch-width 3` vào `tools.bench_multi` với `--clients 3 --log .local/logs/inference.jsonl` để yêu cầu bằng chứng gộp target. Mỗi request ghi số lần tham gia theo độ rộng vào `target_passes_b1`, `target_passes_b2`, `target_passes_b3`. Trong lượt chạy riêng biệt thu thập đủ các request, tổng bộ đếm ở độ rộng B chia B là số lượt forward tương ứng. Chỉ tiêu này gồm cả decode đơn token đi qua cùng đường xử lý.

Để kiểm tra hủy một phiên trong ba phiên DFlash khi gateway rảnh, chạy `.venv/bin/python -m tools.verify_multi_cancel --url "$MUSE_URL"`. Để đo hai cấu hình, giữ nguyên tham số và input của `tools.bench_multi`, bỏ `--require-overlap` cho S=1. Dùng `--warmup 1 --repeat 10 --context-file prompt.txt` để đo cache nóng và `--cold` cho lượt có tiền tố khác. So sánh bằng `.venv/bin/python -m tools.compare_multi serial.json candidate.json`. Với một client, đo sau warmup và kiểm tra throughput đạt ít nhất 95% baseline. Exit 1 khi chỉ tiêu throughput hoặc queue có đủ dữ liệu để so sánh nhưng chưa đạt. Xem cả [giới hạn của phép đo](results/mi50-p21.md). Exit 0 không tự động cho phép chuyển mặc định. Với bài tải một giờ dùng `--duration 3600 --clients 3`, chỉ trên GPU dành riêng cho benchmark.

Trong log, `target_graph_replays` và `packed_draft_heads` đếm số lần từng request tham gia graph target và phép chiếu LM head assistant gộp. `graph_replays` khi bật DFlash chỉ tính graph assistant của chính slot. Trong `--vram-matrix`, dùng `fits` để kiểm tra cả VRAM còn trống lẫn điều kiện phục vụ. `theoretical_fits` chỉ xét dự toán bộ nhớ.

Đối chiếu token trên GPU rảnh sau khi dừng gateway. Hai tiến trình tham chiếu và ứng viên chạy lần lượt. Không bật adaptive split-K hoặc fuse-gate-up khi kiểm tra lịch fixed.

```bash
.venv/bin/python -m tools.verify_multi --lengths 71,2631,157 --tokens 96 --holdout-seeds 12 \
  --require-packed-heads --require-target-graph -- \
  build-native-hip/muse-run --serve --model "$M/glimmer-target.mi50" \
  --assistant "$M/glimmer-assistant.mi50" --draft-block 4 --spec-draft-sampling probabilistic \
  --adapters-dir "$M/adapters" --adapter mrfakename --adapter-strength 0.75 \
  --capacity 262144 --chunk 512 --kv-mode q4 --kv-cache-vram-mib 10240
```


### Kiểm tra dung lượng và tải hỗn hợp P21

Trên MI50 rảnh với server ba slot, tạo dữ liệu tổng hợp cục bộ. Mỗi client có session và phần mở đầu riêng. Bài đầu kiểm tra độ dài prompt mà gateway thực sự nhận, tránh kết luận từ dung lượng đã cấp phát. Bài thứ hai chạy ba độ dài xen kẽ và thêm request thứ tư để gây thay phiên trong cache. Dự trù vài giờ cho cả hai, tùy thời gian prefill.

```bash
mkdir -p .local/p21
.venv/bin/python - <<'PY'
from pathlib import Path
from tools.audit_p20 import encode
for n in (512, 32768, 261600):
    text = " data" * n
    assert len(encode(text)) == n
    Path(f".local/p21/input-{n}.txt").write_text(text)
PY
.venv/bin/python -m tools.bench_multi --url "$MUSE_URL" --clients 3 \
  --context-file .local/p21/input-261600.txt --min-prompt-tokens 261600 \
  --max-tokens 64 --timeout 14400 --require-dflash --require-overlap 3 \
  --log .local/logs/inference.jsonl --output .local/p21/near.json
.venv/bin/python -m tools.bench_multi --url "$MUSE_URL" --clients 3,4 --duration 3600 \
  --context-file .local/p21/input-512.txt --context-file .local/p21/input-32768.txt \
  --context-file .local/p21/input-261600.txt --timeout 14400 --max-tokens 128 \
  --log .local/logs/inference.jsonl --require-dflash --output .local/p21/mixed.json
```

Kiểm tra các mẫu RAM còn trống, swap, VRAM, bộ đếm hit và demotion của cache cùng lỗi ECC. Nếu lượt prefill đầu chiếm gần hết thời lượng, cần chạy thêm để đo tải ổn định. Kiểm tra các phiên đồng thời bằng `muse_dflash_active_slots` và các lượt forward bằng `target_passes_b3`.

---

## 6. Kiểm định, Profiling và Giám sát phần cứng

### 6.1. Bộ cổng kiểm định tự động

```bash
# Cổng host (CTest + unittest)
.venv/bin/python -m tools.verify_optimization_gates --profile host

# Cổng ISA tĩnh (gfx906 Wave64 + zero spill + VGPR cliffs)
.venv/bin/python -m tools.verify_optimization_gates --profile isa

# Cổng GPU smoke và kiểm tra sai số im lặng (SDC) + RAS ECC
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.verify_optimization_gates --profile gpu-smoke
.venv/bin/python -m tools.verify_optimization_gates --profile undervolt-sdc --loops 5
```

### 6.2. Kiểm tra tính đúng số học & độ toàn vẹn Cache / Graph / DFlash / LoRA

```bash
unset HSA_OVERRIDE_GFX_VERSION

# 1. Đối chiếu trace GPU 52 lớp (fixed schedule) với fixture CPU
.venv/bin/python -m tools.reference .local/target .local/fixtures/vi \
  --kernel build-ref/libmuse-reference.so --modes grouped \
  --ids 200000 135407 45404 2830 12077 7399 2469 25794 30309 26
.venv/bin/python -m tools.verify_gpu_trace .local/glimmer-target.mi50 .local/fixtures/vi/grouped \
  --mode grouped --kv-mode q4

# Đối chiếu cùng loại KV, gồm cả local SWA FP16. Chọn thư mục đầu ra mới.
# Trên prompt trên, FP16 khớp. Q4 cùng layout còn lệch top-1 cuối
# (CPU 25794, GPU 51986), nên --require-top1 trả 1. Fixture Meta cũ dùng
# SWA BF16 cho 51986. Kiểm tra riêng mã thoát của mỗi lần đối chiếu.
M=$(.venv/bin/python tools/model_dir.py)
for kv in fp16 q4; do
  .venv/bin/python -m tools.reference "$M/target" ".local/fixtures/vi-$kv" \
    --kernel build-ref/libmuse-reference.so --modes grouped --kv-mode "$kv" \
    --ids 200000 135407 45404 2830 12077 7399 2469 25794 30309 26
  .venv/bin/python -m tools.verify_gpu_trace "$M/glimmer-target.mi50" \
    ".local/fixtures/vi-$kv/grouped" --kv-mode "$kv" --require-top1
done

# 2. Kiểm tra HIP Graph, tái sử dụng prefix, DFlash-2, LoRA và độ chính xác KV cache
build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 200000,101,102,103,104,105,106,107 --max-tokens 64 --warmup --test-graph
build-native-hip/muse-run --model .local/glimmer-target.mi50 --capacity 8192 --ids 200000,101,102,103,104,105,106,107,108,109,110,111 --max-tokens 16 --warmup --test-prefix-reuse
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --capacity 8192 --max-tokens 64 --adaptive-split-k --ids 200000,40,104,324,10733,159276,1556,198 --test-dflash
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --capacity 8192 --ids 200000,135407,45404,2830,12077,7399,2469,25794,30309,26 --max-tokens 24 --adapter-strength 0.75 --test-lora
build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 101,102,103 --capacity 33000 --chunk 512 --adaptive-split-k --kv-cache-vram-mib 512 --verify-cache 32768
```

### 6.3. Đo hiệu năng, Telemetry MI50 và Profiling từng lớp

```bash
unset HSA_OVERRIDE_GFX_VERSION

# Kiểm tra telemetry phần cứng MI50 (chỉ đọc: xung nhịp, công suất / 178 W, nhiệt độ, RAS ECC)
.venv/bin/python -m tools.mi50_telemetry --inspect

# Đo năng lượng (J/tok, tok/J) trong khi chạy suy luận
.venv/bin/python -m tools.mi50_telemetry --interval-ms 20 --tokens 128 --out .local/telemetry.json -- \
  build-native-hip/muse-run --model .local/glimmer-target.mi50 --ids 200000,101 --max-tokens 128 --adaptive-split-k

# Benchmark khởi động, ngữ cảnh dài, KV session cache, coding agent và chất lượng attention
.venv/bin/python tools/bench_load.py --breakdown --summary --runs 2
.venv/bin/python -m tools.bench_longctx --lengths 8192 32768 --tokens 65 --chunk 512 --schedule adaptive
.venv/bin/python -m tools.bench_sessions --tokens 8192 --sessions 4 --vram-mib 4096
.venv/bin/python -m tools.bench_agent --vram-mib 4096
.venv/bin/python -m tools.eval_attention_quality --mode needle --lengths 8192 32768 131072 --out .local/needle.json
.venv/bin/python -m tools.eval_lora_gpu

# Microbenchmark từng kernel độc lập
build-native-hip/muse-gemm > .local/gemm-hip.jsonl
build-native-hip/muse-attn > .local/attn-hip.jsonl
build-native-hip/muse-kv-q4 > .local/kv-q4-hip.jsonl
build-native-hip/muse-lm-head > .local/lm-head-hip.jsonl
build-native-hip/muse-w4a16
```

---

## 7. Xử lý sự cố thường gặp

| Triệu chứng / Thông báo lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `unset HSA_OVERRIDE_GFX_VERSION` | Biến môi trường giả lập kiến trúc đang được đặt trong shell. | Chạy `unset HSA_OVERRIDE_GFX_VERSION` trước khi khởi động binary hoặc gateway. |
| `cannot confirm MI50 32 GiB` | GPU số 0 không phải `gfx906` 60 CU / 30–32 GiB hoặc không đọc được `/sys/bus/pci/devices/...`. | Kiểm tra `rocm-smi` / `HIP_VISIBLE_DEVICES`, đảm bảo MI50 ở device 0 và quyền đọc sysfs. |
| `insufficient VRAM: required ... available ...` | Tổng `weights + kv + vram_cache + extra + scratch + 256 MiB headroom` vượt VRAM trống. | Chạy `muse-run --vram-matrix` để tính toán lại; giảm `--capacity`, giảm `--kv-cache-vram-mib` hoặc bỏ `--assistant`. |
| `unexpected Meta artifact` hoặc `container header/SHA-256 mismatch` | Tệp `.mi50`, `tokenizer.json`, `chat_template.jinja` hoặc adapter bị hỏng/sai revision. | Chạy lại `tools.checkpoint`, `tools.audit_artifact` hoặc tải lại đúng revision trong `tools/target.json` / `tools/assistant.json`. |
| Dashboard trả `401 Unauthorized` hoặc `429 stream_limit_exceeded` | `/dashboard/api/*` yêu cầu xác thực Bearer token khi không bật `--allow-anonymous`, hoặc đã mở quá 8 tab SSE. | Nhập API key hợp lệ trên giao diện dashboard (hoặc thêm `--allow-anonymous` nếu chỉ chạy localhost) và đóng bớt tab thừa. |
| Cổng `undervolt-sdc` / `mi50_telemetry` báo lỗi ECC | `mi50_telemetry.py` áp dụng cơ chế fail-closed: mọi lỗi RAS ECC > 0 hoặc không đọc được bộ đếm đều dừng cổng. | Kiểm tra `dmesg` và `rocm-smi --showrasinfo`, đưa xung nhịp/điện áp về mặc định VBIOS trước khi chạy lại. |
| `only --mode grouped is supported (ADR-0001)` | Truyền chế độ thử nghiệm cũ (`meta`, `bf16_lut`). | Bỏ `--mode` hoặc đặt `--mode grouped`. |

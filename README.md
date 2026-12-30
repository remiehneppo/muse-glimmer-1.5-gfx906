# MI-Kernel (`muse-glimmer-1.5-gfx906`)

Engine suy luận native C++20/HIP (`gfx906` Wave64) và HTTP Gateway OpenAI-compatible (FastAPI) cho **Meta `Muse-Glimmer-1.5-30B-INT4`** trên một GPU **AMD Instinct MI50 32 GiB**.

- **[Kiến trúc hệ thống chi tiết](docs/ARCHITECTURE.md):** Thiết kế hiện tại, quyết định kỹ thuật, công thức toán học & kernel `gfx906`, bảng tham số tối ưu hệ thống và danh mục công cụ tính toán/kiểm định.
- **[Hướng dẫn Build và Khởi chạy](docs/BUILD.md):** Cài đặt môi trường, build host/HIP, chuẩn bị `.mi50`, chạy CLI/Chat/HTTP Gateway/Dashboard/JSONL, preset tối ưu và xử lý sự cố.
- **[Bảng thuật ngữ & module](GLOSSARY.md)** · **[Chỉ mục ADR](docs/adr/README.md)** · **[Bảng tiến độ](docs/tickets/README.md)**

---

## Tổng quan hệ thống

- **Trọng số Meta QAT nguyên bản (`ADR-0001`):** Giữ nguyên mã INT4 `fractional_q4`, scale/offset FP16 và SHA-256 của revision `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`. Chạy duy nhất nhánh **`grouped`** (`v_dot4_i32_i8`) kết hợp **Global Q4 KV mặc định (`--kv-mode q4`)** (39 lớp local SWA-2048 FP16 + 13 lớp global Q4 nhóm 32, hỗ trợ tối đa **1M token** trong `~18,65 GiB` VRAM).
- **Hiệu năng đã kiểm chứng trên MI50 32 GiB:**
  - **Prefill (`--adaptive-split-k`):** `597,12 tok/s` tại 512 token (GEMM `64×64` XOR-swizzle 0 bank conflict), `519,81 tok/s` ở 8K, `446,71 tok/s` ở 32K, `278,39 tok/s` ở 128K với needle recall `9/9` (`100%`).
  - **Decode:** `43,9–44,1 tok/s` ở ngữ cảnh ngắn, `36,79 tok/s` ở 64K và `12,75 tok/s` ở 1M (`q4`, `--adaptive-split-k`).
  - **Khởi động từ NVMe:** `2,72 s` ấm không SHA, `6,76 s` ấm kèm `--verify-sha`, `9,93 s` lạnh với `--direct-io`.
  - **L1 HBM2 Session Cache & Coalesced DMA (`ADR-0002`):** Bật qua `--kv-cache-vram-mib`; khôi phục 8K trên L1 mất `0,495–0,572 ms` (`726,75 GB/s`), L2 RAM mất `9,86 ms` (`11,75 GB/s`).
- **Mở rộng tùy chọn:**
  - **DFlash-2 Drafter W4A16/BF16 (`--assistant`):** [Launcher 256K](tools/serve.sh) mặc định dùng [probabilistic block 4](docs/results/mi50-dflash-auto.md) khi sampling. Với greedy và `--draft-block adaptive`, tốc độ đạt `95–159 tok/s` tùy tải và ngữ cảnh, xác minh theo đúng lịch decode từng vị trí để khớp greedy với target.
  - **GPU LoRA FP32 (`--adapter`):** Hỗ trợ 3 adapter ghim SHA-256 (`AtomicChat`, `mrfakename`, `meepen`), cô lập trong `PrefixKey` và `DecodeGraphKey`. CLI và gateway trực tiếp mặc định tắt. [Preset 256K](tools/serve.sh) bật `mrfakename` ở mức 0,75, có thể tắt bằng `--no-lora`. Khi dùng Tailscale, cấu hình khóa API trước khi chạy.
- **Gateway OpenAI-compatible & Dashboard (`tools/server.py`):** Hỗ trợ `/v1/chat/completions`, `/v1/responses`, `/v1/models`, streaming SSE, `tools`/`tool_choice`, `stop`, `response_format`, hủy request bằng `SIGUSR1`, cô lập `workspace_id`, CORS tắt mặc định và dashboard giám sát offline tại `http://127.0.0.1:8000/dashboard`.

---

## Yêu cầu môi trường & phiên bản ghim

- **Phần cứng:** Linux x86-64 + 1× AMD Instinct MI50 32 GiB (`gfx906`, 60 CU, Wave64). Luôn chạy `unset HSA_OVERRIDE_GFX_VERSION` trước khi thực thi trên GPU.
- **Toolchain:** CMake `>= 3.22`, C++20, ROCm (đã kiểm chứng `7.14.0-3`), AMD Clang/HIP (`llvm-readelf`, `llvm-objdump`). Tùy chọn: `libcrypto` (OpenSSL `EVP_sha256`), `liblz4`, OpenMP.
- **Python:** `3.10`–`3.12` (khuyến nghị `3.12` + `uv`); lõi ghim `numpy==1.26.4` ([requirements.txt](requirements.txt)); gateway dùng [tools/requirements-server.txt](tools/requirements-server.txt) (`fastapi`, `uvicorn`, `pydantic`, `jinja2`, `tokenizers==0.23.3`, `httpx`).

---

## Lệnh phát triển và khởi chạy nhanh

```bash
# 1. Thiết lập môi trường Python
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -r requirements.txt -r tools/requirements-server.txt

# 2. Build Native MI50 HIP
R="${ROCM_PATH:-/opt/rocm}"
cmake -S . -B build-native-hip -DCMAKE_BUILD_TYPE=Release -DMUSE_HIP=ON \
  -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$R"
cmake --build build-native-hip -j"$(nproc)"

# 3. Chat tương tác trên terminal
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python tools/chat.py --interactive --capacity 32768 --chunk 512 --adaptive-split-k --max-tokens 128

# 4. Khởi chạy HTTP Gateway + Dashboard cục bộ (kèm L1 VRAM cache và DFlash-2)
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server --allow-anonymous --host 127.0.0.1 --port 8000 \
  --capacity 32768 --chunk 512 --adaptive-split-k --kv-cache-vram-mib 4096 \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive --warmup
```

Chi tiết chuẩn bị artifact `.mi50`, cấu hình API key, preset cho coding agent đơn/đa phiên, LoRA và JSONL `--serve` xem tại [docs/BUILD.md](docs/BUILD.md).

---

## Kiến trúc và bố cục thư mục

```text
.
├── CMakeLists.txt           # Cấu hình build host, HIP gfx906 (MUSE_HIP) và CPU reference
├── GLOSSARY.md              # Từ vựng miền và các seam kiến trúc sâu
├── src/                     # Engine C++20/HIP (W4Layout, ProjectionPlan, AttentionPlan,
│                            #   MuseEngine, DFlashDrafter, LoraAdapter, SessionCache,
│                            #   KvTransfer, SessionCoordinator, sampling & microbenchmarks)
├── tools/                   # HTTP Gateway (server.py, serve_backend.py, atem.py, dashboard.py),
│                            #   CLI chat, converter/audit .mi50, telemetry MI50 và benchmarks
├── tests/                   # 18 bộ C++ host + Python unittest (19 bộ CTest)
├── docs/
│   ├── ARCHITECTURE.md      # Tài liệu kiến trúc hệ thống hiện tại, tối ưu & công cụ
│   ├── BUILD.md             # Hướng dẫn build, triển khai và vận hành chi tiết
│   ├── adr/                 # Quyết định kiến trúc (ADR-0001..ADR-0003)
│   ├── diagrams/            # Sơ đồ phân cấp thực thi & bộ nhớ MI50 (.drawio)
│   ├── tickets/             # Checklist tiến độ và bằng chứng (kiểm qua tools.progress)
│   └── results/             # Dữ liệu đo kiểm và manifest adapter ghim SHA-256
└── .local/                  # Model .mi50, shard nguồn, adapter cục bộ (gitignored)
```

---

## Biến môi trường

| Biến | Mục đích | Ví dụ / Ghi chú |
|---|---|---|
| `ROCM_PATH`, `HIP_PATH` | Đường dẫn cài đặt ROCm khi build HIP và chạy `check-isa.sh` | `/opt/rocm` |
| `HSA_OVERRIDE_GFX_VERSION` | **Phải bỏ đặt** (`unset`) trước khi chạy trên MI50 thật | Engine từ chối chạy nếu biến này tồn tại |
| `MUSE_API_KEYS` | Ánh xạ khóa API → `workspace_id` cho `tools/server.py` (phân cách bằng `,`) | `<token_hex>=project_a` (không commit khóa thật) |
| `MUSE_CHECK_SWIGLU`, `MUSE_CHECK_NORM`, `MUSE_REFERENCE_LIB` | Tự động thiết lập bởi CTest cho bài kiểm Python đối chiếu C++ | Không cần đặt thủ công khi chạy `ctest` |

---

## Kiểm thử và xác minh

```bash
# 1. CTest (18 bộ C++ host + 1 bộ Python unittest = 19 bộ)
cmake --build build-native-hip -j"$(nproc)"
ctest --test-dir build-native-hip --output-on-failure

# 2. Python unittest độc lập
.venv/bin/python -m unittest discover -v

# 3. Kiểm tra DAG ticket và bảng tiến độ
.venv/bin/python -m tools.progress --check

# 4. Kiểm toán tĩnh ISA gfx906 (Wave64, 0 spill, 0 dynamic stack)
./tools/check-isa.sh build-native-hip/isa
```

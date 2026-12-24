# Build và kiểm tra

Chạy từ gốc repo trên Linux x86-64 với CMake ≥3.22 và C++20. Dùng thư mục build riêng để tránh binary của phiên bản cũ.

[CMake](../CMakeLists.txt) tạo `host-test` khi `BUILD_TESTING=ON` (mặc định) và thêm `muse-probe` khi `MUSE_HIP=ON`. Các công cụ Python chạy trực tiếp từ thư mục gốc.

## Môi trường Python

Dùng Python 3.10–3.12 với [NumPy đã ghim](../requirements.txt). Nếu dùng uv, chạy các lệnh sau.

~~~sh
test -d .venv || uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -r requirements.txt
~~~

Nếu đã có `.venv`, bỏ bước tạo mới. Môi trường do uv tạo có thể thiếu pip. Với Python có sẵn venv và pip, có thể dùng cách sau.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## CPU

Giữ môi trường vừa kích hoạt trong lúc cấu hình CMake để CTest dùng đúng Python.

~~~sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j4
ctest --test-dir build-native --output-on-failure
~~~

CTest chạy hai nhóm offline, không cần GPU hoặc checkpoint. Nhóm `host` kiểm chỉ số attention, giới hạn prompt và vòng sinh bằng callback. Nhóm `python` dùng unittest discovery, gồm [số học](../tests/test_quant.py), [so logits](../tests/test_score.py) và [đồng bộ bảng tiến độ](../tests/test_progress.py).

~~~sh
python -m unittest discover -v
python -m tools.progress --check
~~~

Nếu `test_repository_dashboard` báo bảng cũ, kiểm lại ô và bằng chứng ở [file giai đoạn](tickets/README.md), chạy `python -m tools.progress --write` rồi kiểm lại. Lệnh này chỉ cập nhật phần tự sinh trong bảng Markdown.

## Kiểm mẫu Meta qua mạng

~~~sh
python -m tools.check_meta
~~~

Lệnh đọc HTTP Range từ revision đã ghim, khoảng 1 MB gồm header ba shard và mẫu gate lớp 0. Server phải trả 206. Kiểm shape metadata, khôi phục mã và so projection với FP64 ở ngưỡng L2 tương đối dưới 1e-5. Hai đường tính dùng cùng mã A8 và scale. Lệnh không kiểm hash toàn shard, tokenizer hay logits 52 lớp. Xem [kết quả mẫu](tickets/P0-foundation.md#p0-01).

## Probe HIP

Trong cùng môi trường, trỏ R đến prefix ROCm có HIP và AMD Clang. Đã cross-compile với ROCm 7.14.0-3.

~~~sh
R="${ROCM_PATH:-/opt/rocm}"
export ROCM_PATH="$R" HIP_PATH="$R" PATH="$R/bin:$R/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$R/lib:$R/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build-native-hip -DCMAKE_BUILD_TYPE=Release -DMUSE_HIP=ON \
    -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$R"
cmake --build build-native-hip -j4
ctest --test-dir build-native-hip --output-on-failure
tools/check-isa.sh build-native-hip/isa
~~~

[Kiểm ISA](../tools/check-isa.sh) biên dịch riêng mã thiết bị của probe và kiểm gfx906, Wave64, dot4 và dot2. CTest và bước này đều không chạy GPU.

Trên máy có MI50 32 GiB ở thiết bị HIP số 0 và quyền truy cập KFD, chạy riêng probe.

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-probe
~~~

Dòng `add65537 dot4 dot2 PASS` xuất hiện trước khi kiểm chuỗi dot và HBM. Chỉ ghi [P0-05](tickets/P0-foundation.md#p0-05) hoàn tất khi lệnh trả mã 0 và có đủ `dot4_us`, `dot2_us`, `empty_us`, `copy_GB_s` và `read_GB_s`.

## So logits

`python -m tools.score REF CANDIDATE` nhận hai thư mục fixture có cùng chuỗi ID và cách ánh xạ token. Mỗi thư mục gồm `blocks.npz` (ids nguyên một chiều, source ghi checkpoint và revision, mode ghi chế độ số học/KV) và `head-0.npz`, `head-1.npz`… Mỗi shard chứa logits tối đa 16 hàng × 202048 và NLL theo nhãn kế tiếp, bỏ nhãn của hàng cuối toàn chuỗi. Các khóa trong shard là `logits` và `nll`. Cần ít nhất hai ID. Công cụ tính lại NLL theo nhãn kế tiếp và từ chối NLL không khớp. Người tạo fixture cần xác minh tokenizer và revision vì công cụ chỉ so ID, không tải tokenizer. Xem [mẫu kiểm thử](../tests/test_score.py).

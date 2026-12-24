# Build và kiểm tra

Chạy từ gốc repo trên Linux x86-64 với CMake ≥3.22, C++20 và Python 3.10–3.12. Dùng thư mục build riêng để tránh binary của phiên bản cũ.

## CPU

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j4
ctest --test-dir build-native --output-on-failure
~~~

CTest chạy C++ host và unittest Python, không cần mạng, GPU hay checkpoint sau khi cài dependency. Dùng `python -m unittest discover -v` để xem từng phép thử Python.

## Kiểm mẫu Meta qua mạng

~~~sh
python -m tools.check_meta
~~~

Lệnh đọc HTTP Range từ revision đã ghim, khoảng 1 MB gồm header ba shard và mẫu gate lớp 0. Server phải trả 206. Kiểm shape metadata, khôi phục mã và so projection với FP64 ở ngưỡng L2 tương đối dưới 1e-5. Xem [phạm vi kiểm tra](tickets/README.md).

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

Trên máy có MI50 32 GiB và quyền truy cập KFD, bỏ biến `HSA_OVERRIDE_GFX_VERSION` rồi chạy `build-native-hip/muse-probe`. Probe dùng thiết bị HIP số 0. Kiểm mã thoát, dòng PASS và các phép đo cuối chương trình. CTest không khởi chạy GPU.

## So logits

`python -m tools.score REF CANDIDATE` nhận hai thư mục fixture có cùng chuỗi ID và cách ánh xạ token. Mỗi thư mục gồm `blocks.npz` (ids nguyên một chiều, source ghi checkpoint và revision, mode ghi chế độ số học/KV) và `head-0.npz`, `head-1.npz`… Mỗi shard chứa logits tối đa 16 hàng × 202048 và NLL theo nhãn kế tiếp, bỏ nhãn của hàng cuối toàn chuỗi. Xem [mẫu kiểm thử](../tests/test_score.py).

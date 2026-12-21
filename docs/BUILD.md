# Build và kiểm chứng bản thử nghiệm

Linux x86-64 little-endian, CMake ≥3.22, C++20 có _Float16, libcrypto của OpenSSL 3 và Python ≥3.10. Đã thử GCC 13.3, CMake 3.28, Python 3.12, ROCm 7.14.0-3 trên Ubuntu 24.04. Python sinh chỉ mục khi build, binary nhận ID chỉ cần thư viện C++ hệ thống, crypto và HIP. Giữ nguyên CRLF của CSV.

## Không cần GPU

Từ thư mục gốc của repo, tạo bản host và chạy CTest. Không cần model, ROCm hay cài gói Python cho bước này.

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
build/muse-check
~~~

Lệnh cuối báo số tensor, byte weight và dung lượng KV theo capacity. Đây là phép tính trước cấp phát. Truyền đường dẫn GGUF để kiểm cả file.

### Dự toán bộ nhớ trước khi nạp

~~~sh
build/muse-check --plan 8192 512 P1
build/muse-check --plan 8192 512 P1 16000000000
build/muse-check --plan 131072 512 QG
~~~

Tham số là capacity, chunk, chế độ cache và tùy chọn số byte VRAM trống. JSON ghi chunk sau khi giảm nếu cần. [Bộ cấp phát](../src/workspace.hpp) dùng chung với engine, giữ nguyên capacity và độ chính xác, thử lũy thừa hai thấp hơn cho đến 1. Nếu vẫn thiếu, lệnh trả mã 1. Trên GPU, hipMalloc còn có thể thất bại do phân mảnh.

device_bytes là một lần cấp phát gồm payload GGUF gốc, 39 cache local, 13 cache global, padding và scratch. Hai buffer host dùng ở hai giai đoạn khác nhau. Số liệu chưa gồm driver, thư viện, page cache hoặc bộ nhớ frontend. Xem [kiểm tra T16](VERIFICATION_CHECKLIST.md#arena-host).

### Mẫu số học và frontend

Bước tải tường minh dùng curl và [revision GGUF](RESEARCH.md) cùng [tokenizer đã ghim](ARCHITECTURE.md). Có thể bỏ bước tải nếu đã chuẩn bị đủ năm file. Dùng Python 3.12 với [requirements](../requirements.txt).

~~~sh
uv venv --python 3.12
. .venv/bin/activate
uv pip install -r requirements.txt
python -m tools.assets .local/assets
export MUSE_ASSETS=.local/assets OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
MUSE_TRACE_TEST=build/trace-test python -m unittest discover -v
build/host-test "$MUSE_ASSETS/ffn.bin"
python -m tools.chat "$MUSE_ASSETS" 'Xin chào!' --date 2026-12-21
~~~

[tools/assets.py](../tools/assets.py) tải tokenizer và chỉ các vùng K/V, embedding, FFN cần kiểm. Nếu có model, thêm --model với đường dẫn để trích các vùng tại chỗ. Kiểm SHA256 trước khi lưu. Không ghi đè file có hash sai. Không đặt MUSE_ASSETS thì unittest bỏ qua ba bài cần dữ liệu thật. Không đặt MUSE_TRACE_TEST thì bỏ qua bài kiểm tra giao tiếp C++ và Python. Thông báo Transformers thiếu torch khi render là bình thường.

### Thí nghiệm riêng trên các block đầu

Với file có ít nhất 1.798.370.400 byte đầu của revision đã ghim, chạy lệnh sau để kiểm một block đầy đủ bằng hai đường NumPy.

~~~sh
OPENBLAS_NUM_THREADS=1 python -m tests.block0 .local/assets/muse.gguf.part
# Khi đã có 2.070.681.696 byte đầu
OPENBLAS_NUM_THREADS=1 python -m tests.block0 .local/assets/muse.gguf.part --layers 2 --fold
# Dùng GGUF hoàn chỉnh hoặc bản thí nghiệm có đủ bốn vùng đã ghim
for kv in P1 QG Q; do
    OPENBLAS_NUM_THREADS=1 python -m tests.block0 .local/assets/muse.gguf --layers 4 --kv "$kv" --trace-test build/trace-test
done
~~~

[Test block 0](../tests/block0.py) cũng nhận file hoàn chỉnh. Kiểm SHA256 từng vùng. Lượt P1 so W4A8 với dequant, QG và Q so với W4A8 P1. Các block không liền nhau trong GGUF. [Chỉ mục](../muse-glimmer-ud-q4_k_xl-tensors.csv) xếp tên layer theo thứ tự từ điển. Test đọc vùng đầu 1.798.370.400 byte và ba vùng dài 272.311.296 byte lần lượt từ offset 1.798.370.400, 4.793.794.656, 7.789.218.912. Các hash cục bộ chỉ dùng để tái lập thí nghiệm. Xem [kết quả](VERIFICATION_CHECKLIST.md#offline). Loader và chương trình sinh fixture chính luôn yêu cầu đủ 15.686.273.120 byte cùng SHA256 LFS.

### GGUF đầy đủ và hai bộ logits CPU

~~~sh
model=.local/assets/muse.gguf
url=https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/ed6648bec6218743a833b54606b4ab8a6fce0d87/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
curl -fLS --retry 3 -C - "$url" -o "$model.part" &&
    build/muse-check "$model.part" && mv -n "$model.part" "$model"
python -m tools.reference "$model" .local/dequant
python -m tools.reference "$model" .local/native --native
python -m tools.score .local/dequant .local/native
~~~

Dùng tệp hoàn chỉnh bất biến trong suốt lần chạy. Mỗi lượt xác minh kích thước, header và SHA256 toàn file. Hai lần chạy [NumPy](../tools/reference.py) dùng cùng tám ID trong [nghiên cứu](RESEARCH.md#cpu-w4a8), cùng KV FP16 và mask. Bản dequant giữ activation FP32. Bản native dùng INT8 nhóm 32, dx half và tổng nguyên. Có thể thay prompt bằng --ids trỏ tới file ID cách nhau bằng whitespace. Chọn thư mục kết quả mới mỗi lượt. blocks.npz lưu ID, hash, chế độ, activation và mẫu FFN ở block 0–3, 48, 51. head-N.npz lưu logits và negative log likelihood dự đoán ID kế tiếp, mỗi shard tối đa 16 hàng.

[Công cụ chấm điểm](../tools/score.py) kiểm cùng SHA model, cùng ID và tính lại NLL từ logits để bắt lỗi lệch nhãn. So theo từng shard, bỏ đúng hàng cuối của cả chuỗi. Với tám ID có bảy vị trí chấm. JSON báo cosine trung bình, top-1, tỷ lệ giao top-5, PPL và thay đổi PPL tương đối. first_different_target_index là chỉ số ID đích đầu tiên có dự đoán top-1 khác nhau khi dùng cùng prefix thật, đánh số từ 0. Đây là teacher forcing, khác với sinh tự do.

Muốn tách riêng sai số KV trên cùng ID, sinh thêm hai bộ tham chiếu sau khi đã có native P1.

~~~sh
python -m tools.reference "$model" .local/qg --native --kv QG
python -m tools.reference "$model" .local/q --native --kv Q
python -m tools.score .local/native .local/qg
python -m tools.score .local/qg .local/q
python -m tools.score .local/native .local/q
~~~

Công cụ này dành cho fixture ngắn. Chia ma trận theo 256 hàng, vẫn giữ activation của cả prompt và các block mẫu trên host. Không dùng cho 128K. Chưa khóa tập tuning, holdout hoặc xác nhận chất lượng.

<a id="cross-compile-gfx906"></a>

## Cross-compile gfx906

Trỏ R tới prefix đã giải nén theo [sáu gói AMD](ROCM_MI50.md), hoặc thay bằng prefix HIP của máy đích. Đặt biến trong shell riêng và dùng build dir khác nhau cho từng stack. CMake phân loại đuôi .hip.cpp là HIP để CodeGraph cũng thấy các file này.

~~~sh
R="$PWD/.local/amd/stage/opt/rocm/core-7.14"
export ROCM_PATH="$R" HIP_PATH="$R" PATH="$R/bin:$R/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$R/lib:$R/lib/llvm/lib"
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DMUSE_HIP=ON \
    -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$R"
cmake --build build-hip -j4
ctest --test-dir build-hip --output-on-failure
tools/check-isa.sh
ldd build-hip/muse
~~~

CTest ở đây chỉ chạy test host, gồm lỗi CLI trước khởi tạo HIP. [check-isa.sh](../tools/check-isa.sh) dùng AMD Clang 7.14 để tạo ELF device riêng ở build-hip/isa, kiểm gfx906, Wave64, dot4 và dot2 của probe. Đây là bước kiểm compiler. Để xác nhận runtime phải có MI50 32 GiB và quyền truy cập KFD. Không đặt HSA_OVERRIDE_GFX_VERSION.

## Trên MI50

Chọn GPU đích làm thiết bị nhìn thấy số 0. Ghi PCI BDF, subsystem và đối chiếu rocminfo. Engine yêu cầu tên HIP chứa MI50, AMD, gfx906, 60 CU, Wave64, VRAM khoảng 32 GiB và đọc được PCI sysfs. Trường hợp tên marketing bị thiếu cần xác minh nhận diện trước khi tiếp tục.

~~~sh
build-hip/muse-probe
build-hip/muse-kernel-test
build-hip/muse-kernel-test "$model"
python -m tools.compare "$model" .local/native --chunk 1
python -m tools.compare "$model" .local/native --chunk 512
python -m tools.chat "$MUSE_ASSETS" 'Xin chào!' --model "$model" --tokens 128
~~~

Dừng và điều tra nếu bất kỳ phép kiểm nào lỗi. Probe chạy cộng 65537 phần tử, dot có dấu, chuỗi dot, đọc 1 GiB, copy và launch rỗng. [Test HIP](../tests/kernels.hip.cpp) kiểm softcap, tie, mask qua hai vòng ring, merge, KV FP16/Q8 và GEMV/GEMM. Khi truyền model, test từng layout B/C/D/E FP32 với A trên FFN thật block 0 và cùng mã activation tổng hợp, M=1/16/64/65/512, hai lượt warm-up và năm cặp đổi thứ tự. B và C giữ thứ tự hàng như A. D ghép hàng theo cặp. E FP32 dùng 192 B. [E FP16 dừng ở CPU](VERIFICATION_CHECKLIST.md#layout-host). Mỗi log gồm thời gian pack CPU riêng, byte logic, byte layout và thời gian projection chưa gồm K03, repack hay SwiGLU. Lượt ghép Gate/Up thay đổi cả số launch. Chưa dùng kết quả này để chọn layout mặc định.

[So logits](../tools/compare.py) đọc chế độ KV từ blocks.npz, kiểm hàng cuối với CPU native, atol=rtol=1e-4 và greedy ID. Chunk được giới hạn theo chiều dài prompt. Sai khác tích lũy phải khoanh vùng theo layer trước khi kết luận. Không dùng một ID để nghiệm thu T22.

<a id="layer-trace"></a>

### Đối chiếu từng block trên MI50

~~~sh
python -m tools.compare "$model" .local/native --chunk 1 --trace
python -m tools.compare "$model" .local/native --chunk 5 --trace
python -m tools.compare "$model" .local/native --chunk 512 --trace
~~~

[Chế độ trace](../tools/trace.py) dành cho fixture native ngắn. Dùng .local/qg hoặc .local/q để kiểm cùng định dạng cache với CPU. Với tám ID, chunk yêu cầu 512 được giới hạn thành 8. Nếu runtime phải giảm thêm chunk khi cấp phát, trace dừng và báo lỗi. Mỗi chunk xuất các block 0–3, 48 và 51 theo thứ tự chạy. Q sau chuẩn bị, K/V đọc lại từ cache, b sau RMS trước FFN, z sau SwiGLU, x sau residual. Kết thúc bằng logits cuối và ID greedy do GPU chọn.

[Định dạng](../src/trace.hpp) gồm tên tensor, vị trí token đầu từ 0, số hàng và số byte dưới dạng ASCII cách nhau một dấu cách, xuống dòng LF rồi đến đúng số byte little-endian. Giá trị float32, ID int32. Sau b và z có thêm bản ghi A8 mỗi nhóm 36 byte gồm dx FP16, tổng INT16 và 32 mã INT8. Công cụ kiểm theo thứ tự, báo vị trí sai đầu tiên trong tensor. Dòng K03 so với phép lượng tử lại chính đầu vào GPU, dòng fixture so với chuẩn CPU. Khi lỗi chỉ ở fixture cần kiểm đầu vào nằm sát biên làm tròn. Kiểm tra cuối đối chiếu cả ID greedy trên thiết bị với argmax logits và CPU.

Trace đồng bộ stream và sao chép về host ở từng mốc. Không đo tốc độ bằng đường này. [Kiểm tra ngoại tuyến](VERIFICATION_CHECKLIST.md#trace-host) dùng trace-test thay cho GPU để kiểm định dạng và làm tròn.

### CLI nhận ID

~~~sh
printf '200000 158616 124927 13\n' | build-hip/muse "$model" 8 8192 1 P1
printf '200000 158616 124927 13\n' | build-hip/muse "$model" logits > .local/last.f32
python -c 'print(*([200000]+[13]*639))' > .local/bench.ids
build-hip/muse "$model" bench 8192 512 P1 < .local/bench.ids
~~~

Sau đường dẫn model là giới hạn ID sinh, logits, trace hoặc bench. Ba tham số tùy chọn lần lượt là capacity, chunk và P1/QG/Q. Mặc định 8192, min(512,capacity), P1. Dùng chunk 1 khi đối chiếu M=1. Trong [API C++](../src/engine.hpp), forward nhận phần nối mới, prefill nhận toàn lịch sử đã render. Nếu trùng hoàn toàn, prefill trả lại ID greedy đã lưu. Nếu lịch sử đã commit thay đổi, prefill reset và chạy lại từ đầu. Gọi reset khi đổi cấu hình render hoặc khi lượt chạy hỏng. CLI hiện xử lý một yêu cầu mỗi tiến trình. Log ghi stderr. Stdout chứa ID, một hàng 202048 float32 little-endian, các bản ghi trace hoặc JSON Lines tùy chế độ. EOS/EOT mới sinh được tính vào ngân sách. Frontend bỏ ID dừng khi hiển thị.

Bench lấy 128 ID cuối làm đầu vào decode cố định, phần trước làm prompt. Ví dụ trên đo pp512 và tg128@512. Mỗi mẫu reset KV. Hai lượt khởi động rồi năm mẫu. Thời gian pp trên device bắt đầu sau upload ID và kết thúc khi có logits đã softcap. TTFT tính từ ID trên host đến ID trả về. tg128 báo tổng thời gian event sau upload từng ID tới khi trả kết quả và wall time toàn vòng. Cần ghi thêm telemetry, manifest, cặp đối chứng và chất lượng theo [benchmark](BENCHMARK.md) để kết luận.

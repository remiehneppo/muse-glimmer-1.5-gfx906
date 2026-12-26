# Build và kiểm tra

Chạy từ gốc repo trên Linux x86-64 với CMake ≥3.22 và C++20. Dùng thư mục build riêng để tránh binary của phiên bản cũ.

[CMake](../CMakeLists.txt) tạo `muse-check-gemv` và `muse-check-norm` trên host. Bật `MUSE_HIP=ON` để thêm `muse-probe`, `muse-unpack`, `muse-norm` và `muse-bench`. Các công cụ Python chạy trực tiếp từ thư mục gốc.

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

CTest chạy ba nhóm offline, không cần GPU hoặc checkpoint. Nhóm `host` kiểm chỉ số attention, giới hạn prompt và vòng sinh bằng callback. Nhóm `bench-stats` kiểm phân vị, sai số và chuỗi JSON. Nhóm `python` dùng unittest discovery, gồm [số học](../tests/test_quant.py), [so logits](../tests/test_score.py) và [đồng bộ bảng tiến độ](../tests/test_progress.py).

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
    -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$R"
cmake --build build-native-hip -j4
ctest --test-dir build-native-hip --output-on-failure
tools/check-isa.sh build-native-hip/isa
~~~

[Kiểm ISA](../tools/check-isa.sh) biên dịch riêng mã thiết bị của probe, bộ đo unpack, bốn kernel GEMV cơ sở, 12 kernel chuyên biệt theo K và số lane, 24 kernel thử unroll và prefetch, cùng hai kernel kiểm tích vô hướng. Kiểm gfx906, Wave64, dot2 và xác nhận riêng hai lệnh dot4 trong từng kernel `grouped`, `grouped_row`, `audit_dots` và `audit_local`. CTest và bước này đều không chạy GPU.

Trên máy có MI50 32 GiB ở thiết bị HIP số 0 và quyền truy cập KFD, chạy riêng probe.

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-probe
~~~

Dòng `add65537 dot4 dot2 PASS` xuất hiện trước khi kiểm chuỗi dot và HBM. Chỉ ghi [P0-05](tickets/P0-foundation.md#p0-05) hoàn tất khi lệnh trả mã 0 và có đủ `dot4_us`, `dot2_us`, `empty_us`, `copy_GB_s` và `read_GB_s`.

## Kiểm tách mã W4

Trên CPU, chạy `ctest --test-dir build-ref -R unpack --output-on-failure`. Test so từng nibble theo thứ tự bốn mã thấp rồi bốn mã cao, thử các biên block 128 luồng, hàng cuối và cố ý sửa byte cuối cùng cùng hai vùng canh để kiểm khả năng phát hiện lỗi. Script ISA kiểm riêng `global_load_dword`, `global_load_dwordx2` và `global_load_dwordx4` trong đúng kernel.

Khi probe đã đạt trên MI50, chạy lệnh sau.

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-unpack > .local/unpack.jsonl
~~~

Mỗi ma trận tổng hợp có 2.049 hàng với K bằng 4.096, 6.656 hoặc 19.968. Địa chỉ đầu vào căn 16 byte. Mỗi hàng gồm các nhóm đủ 256 mã. Trước khi đo, kiểm mọi mã và 128 byte canh ở mỗi đầu output. Báo cáo chỉ xuất sau khi cả ba kích thước đạt.

Mỗi K có bốn dòng JSON. Ba dòng `unpack` đo đọc 32, 64, 128 bit. Dòng `store_only` đo riêng kernel ghi 0 vào cùng dung lượng đầu ra. Sau 6 lượt làm nóng, chương trình xoay thứ tự 60 lượt, đo p50 và p95 bằng HIP events. `total_GB_s` bằng tổng byte đọc và ghi chia cho p50 tính bằng micro giây rồi chia 1.000. Unpack đọc NK/2 byte mã và ghi NK byte, không đọc metadata. Đây là lưu lượng logic, có thể chịu ảnh hưởng của cache. Thời gian ghi riêng chỉ để tham khảo vì đọc và ghi có thể chồng lấp. GEMV grouped tách mã ngay trong thanh ghi.

## So logits

`python -m tools.score REF CANDIDATE` nhận hai thư mục fixture có cùng chuỗi ID và cách ánh xạ token. Mỗi thư mục gồm `blocks.npz` (ids nguyên một chiều, source ghi checkpoint và revision, mode ghi chế độ số học/KV) và `head-0.npz`, `head-1.npz`… Mỗi shard chứa logits tối đa 16 hàng × 202048 và NLL theo nhãn kế tiếp, bỏ nhãn của hàng cuối toàn chuỗi. Các khóa trong shard là `logits` và `nll`. Cần ít nhất hai ID. Công cụ tính lại NLL theo nhãn kế tiếp và từ chối NLL không khớp. Người tạo fixture cần xác minh tokenizer và revision vì công cụ chỉ so ID, không tải tokenizer. Xem [mẫu kiểm thử](../tests/test_score.py).

## Xác minh checkpoint trên CPU

[Danh sách ghim](../tools/target.json) dùng revision chung cho mọi file. SHA256 shard lấy từ LFS của Hugging Face tại revision này. Với file Git thường, đối chiếu blob ID trước khi ghi SHA256. Tải metadata, tokenizer và kiểm các mẫu thật theo sáu shape bằng các lệnh sau.

~~~sh
python -m tools.fetch_target .local/target --metadata-only
python -m tools.checkpoint .local/target --metadata-only
uv run --no-project --with transformers==5.27.1 --with jinja2 --with numpy==1.26.4 python -m tools.check_tokenizer .local/target
python -m tools.check_meta --all-shapes
~~~

Transformers 5 chỉ cần cho kiểm tokenizer. [Fixture](../tests/chat.json) lưu kết quả AutoTokenizer với ngày cố định, không thêm generation prompt. Lệnh so văn bản do template render và từng ID khi mã hóa lại bằng tokenizers.

Để kiểm toàn bộ payload, cần curl và khoảng 14,4 GB trống. Chạy lại lệnh tải để tiếp tục từ file .part nếu gián đoạn. Chỉ chạy một tiến trình tải vào cùng thư mục.

~~~sh
python -m tools.fetch_target .local/target
python -m tools.checkpoint .local/target > .local/verified.json.tmp && mv .local/verified.json.tmp .local/verified.json
~~~

Manifest chỉ được in sau khi kiểm kích thước, SHA256, tên, dtype, shape và khoảng byte. Dùng `Checkpoint(Path(".local/target")).rows(name, first, count)` để đọc hàng, đánh số từ 0. Norm BF16 trả về bit uint16. Không sửa file trong lúc đọc.

## Converter CPU

Từ môi trường NumPy đã cài, dùng checkpoint đầy đủ ở trên. Cần thêm khoảng 14,4 GB trống cho artifact. Các lệnh sau đọc lại và hash đủ ba shard ở mỗi lần chạy.

~~~sh
python -m tools.audit_reader .local/target
python -m tools.audit_rows .local/target
python -m tools.convert .local/target .local/glimmer-target.mi50
~~~

- `audit_reader` so hàng đầu và cuối của 1.463 tensor cùng biên shard bằng mmap. Khi có safetensors, công cụ dùng thêm thư viện này cho U8 và F16, cùng BF16 nếu có ml_dtypes. Sáu shape projection được kiểm trên mẫu hàng đầu và cuối, với dot và tổng INT64 đối chiếu từng nhóm.
- `audit_rows` kiểm cả hai hoán vị FFN trên 52 lớp, mỗi lần xử lý một lớp.
- `convert` ghi từng khối 512 hàng nguồn. Trước khi công bố file, công cụ kiểm SHA256, đảo layout và so từng byte với nguồn. Đường dẫn đích phải mới. Dùng `python -m tools.convert .local/target .local/glimmer-target.mi50 --verify-only` để kiểm lại file có sẵn.
- Với môi trường có PyTorch và NumPy, chạy thêm `python -m tools.audit_decode .local/target`. Phép so dùng CPU, kiểm bit BF16 theo công thức trong packed_quant_config.json trên mẫu hai nhóm và hàng cuối của 418 ma trận.

## Trace CPU 52 lớp

Dùng checkpoint text đã xác minh. Trên Linux với GCC và OpenMP, build helper tùy chọn để tăng tốc projection. Nếu bỏ `--kernel`, công cụ dùng NumPy. Truyền từ 2 đến 256 ID và một thư mục đích mới cho mỗi lần chạy.

~~~sh
cmake -S . -B build-ref -DCMAKE_BUILD_TYPE=Release -DMUSE_REFERENCE=ON -DCMAKE_CXX_FLAGS=-march=native
cmake --build build-ref -j4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
ctest --test-dir build-ref --output-on-failure
mkdir -p .local/fixtures
python -m tools.reference .local/target .local/fixtures/vi --kernel build-ref/libmuse-reference.so --ids 200000 135407 45404 2830 12077 7399 2469 25794 30309 26
python -m tools.score .local/fixtures/vi/meta .local/fixtures/vi/grouped
python -m tools.trace .local/fixtures/vi/meta .local/fixtures/vi/grouped
~~~

Mỗi nhánh xuất `blocks.npz` và các shard `head-*.npz`. Trường source chứa tên model, revision và SHA256 từng tệp nguồn. Các điểm lưu gồm Q/K/V sau xử lý, attention sau gate, residual sau attention, SwiGLU, đầu ra down và residual cuối ở block 0–3, 48, 51 cùng final norm. Điểm có chuẩn bằng 0 dùng sai số tuyệt đối và để trống cosine, L2 tương đối.

`score` chấm N−1 nhãn kế tiếp. Top-1 là tỷ lệ hai nhánh dự đoán giống nhau, top-5 là phần giao trung bình của hai tập 5 ID. `trace` còn so toàn bộ N hàng logits kể cả hàng cuối. `last_top1` lưu hai ID tại hàng không có nhãn theo thứ tự meta, grouped.

Nếu môi trường đã có PyTorch, dùng `python -m tools.audit_kv .local/target` để so bit mã, scale, offset và kết quả giải mã với công thức Q4 trong recipe ghim.

## Tách lỗi convert và sai lệch số học

Sau khi có artifact và fixture tiếng Việt, chạy ba phép kiểm từ gốc repo. Dùng cùng binary và cấu hình BLAS đã tạo fixture để so từng bit.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python -m tools.audit_artifact .local/target .local/glimmer-target.mi50
python -m tools.replay .local/glimmer-target.mi50 .local/fixtures/vi --kernel build-ref/libmuse-reference.so
python -m tools.audit_math .local/target .local/fixtures/vi --kernel build-ref/libmuse-reference.so
~~~

1. `audit_artifact` xác minh hash nguồn và checksum container. Reader v1 tự tính vị trí Q/K/V/gate, hàng chẵn/lẻ gate/up, cặp scale/offset và mã trong mỗi từ 32 bit. Reader dùng chung schema nguồn và parser container, độc lập với bảng gộp và phép đảo nibble của writer. CLI convert áp dụng phép so từng byte này trước khi công bố artifact và khi chạy `--verify-only`.
2. `replay` đọc trọng số từ .mi50, khôi phục từng lát về thứ tự Meta và chạy graph CPU. So mỗi mode với fixture cùng mode từ Safetensors. Kết quả phụ thuộc thứ tự tích lũy của binary. Phép thử này chưa kiểm kernel đọc trực tiếp layout trên GPU.
3. `audit_math` lấy đầu vào thực của nhánh meta tại 417 phép chiếu, chọn 32 hàng mỗi ma trận và giữ nguyên A8 cho cả hai cách tính. Embedding chỉ tra hàng. Hai tích ma trận FP64 dùng cùng đầu vào và trọng số giải mã FP32 trước hoặc sau khi làm tròn BF16. `residual_after_bf16` là L2 của phần chênh còn lại sau khi trừ hiệu hai tích này, chia cho chuẩn L2 đầu ra đã làm tròn. `activation_errors` đo riêng sai lệch hai trace trước và sau A8.

Xem [kết quả trên checkpoint a40eef9](results/p1-conversion-audit.json). Không dùng số đo trên một câu để suy rộng chất lượng toàn model.

## Giữ bước làm tròn BF16 bằng bảng tra

Build lại `muse-reference` theo [hướng dẫn trace](#trace-cpu-52-lớp) để có symbol `muse_project_v2`. Mặc định vẫn xuất hai nhánh `meta` và `grouped`. Tham số `--modes` chọn nhánh cần xuất, có thể chọn cả ba trong một lần chạy.

~~~sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python -m tools.reference .local/target .local/check-vi --kernel build-ref/libmuse-reference.so --modes meta bf16_lut --ids 200000 135407 45404 2830 12077 7399 2469 25794 30309 26
python -m tools.trace .local/check-vi/meta .local/check-vi/bf16_lut --require-exact
python -m tools.replay .local/glimmer-target.mi50 .local/check-vi --kernel build-ref/libmuse-reference.so --check-lut
OMP_PLACES=cores OMP_PROC_BIND=close python -m tools.bench_projection .local/target --kernel build-ref/libmuse-reference.so --warmup 3 --repeats 21
~~~

`--require-exact` so dtype, shape và byte từng mảng trong fixture, bỏ qua nhãn mode. So cùng backend và cùng cấu hình để giữ thứ tự cộng. `--check-lut` đọc artifact bằng reader CPU, chạy riêng bf16_lut rồi so với thư mục meta. Thay danh sách ID và thư mục đích để lặp lại với mẫu code và gọi công cụ trong [báo cáo](results/p1-bf16-lut.json).

Benchmark CPU đo thời gian gọi projection, gồm chuẩn bị A8, metadata và cấp phát đầu ra. Mỗi mẫu lấy 4.096 hàng Q, O hoặc down tại lớp 0 hoặc 51, đầu vào ngẫu nhiên seed 906. Đọc tệp và so kết quả nằm ngoài khoảng đo. Xoay thứ tự ba nhánh sau mỗi lượt. Tổng p50 của sáu lát chỉ dùng để so chi phí CPU trên các lát đã chọn.

## RMSNorm và A8

Dùng Python trong venv. Lệnh đầu chạy độc lập với checkpoint. Lệnh thứ hai thêm các vector từ trace Meta đã tạo ở trên, dùng trọng số norm của checkpoint đã ghim.

~~~sh
python -m tools.bench_norm build-ref/muse-check-norm
python -m tools.bench_norm build-ref/muse-check-norm --target .local/target --fixtures .local/fixtures > .local/norm-cpu.jsonl
~~~

Mỗi K trong 4096, 6656 và 19968 có năm ca tổng hợp gồm zero, cực trị ở luồng cuối, hòa ở nửa đơn vị, clipping tại scale FP16 nhỏ nhất và dữ liệu ngẫu nhiên seed 906. Trace dùng residual trước FFN tại lớp 0, 1, 2, 3, 48, 51 với centered và đầu ra lớp 51 trước norm cuối không centered. Kiểm lại norm cuối với fixture. [Tổng hợp CPU](results/p2a-norm-cpu.json) ghi riêng ba tập vi, code, tool.

Trên MI50 sau khi probe đạt, chạy cùng dữ liệu.

~~~sh
python -m tools.bench_norm build-native-hip/muse-norm --target .local/target --fixtures .local/fixtures > .local/norm-hip.jsonl
~~~

Yêu cầu L2 tương đối của norm dưới 1e-5 so với Meta FP32. Trên cùng vector sau norm, scale FP16, mã INT8 và tổng INT32 phải bằng nhau chính xác. Với toàn chuỗi, `scale_changed` và `sums_changed` báo vector có sai khác, `codes_changed` đếm số mã lệch so với Meta. Xem xét mọi khác biệt trước khi chọn kernel. Hai đường HIP phải khớp cả norm và A8. Chỉ các dòng `random` đo thời gian, mỗi đường làm nóng 6 lần rồi đo xen kẽ 60 lần bằng HIP events. So p50 và p95 của hai lần launch tách với một lần launch gộp. Cả hai đều ghi norm FP32. Thời gian không gồm truyền dữ liệu hoặc kiểm kết quả.

## So ba nhánh GEMV

### Chuẩn bị trên CPU

Dùng môi trường Python đang kích hoạt, thư viện OpenMP đã build ở phần trace và file .mi50 đã kiểm. Lệnh cần thư mục đích mới và khoảng 902 MiB cho năm tệp đầu vào.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python -m tools.bench_input .local/glimmer-target.mi50 .local/gemv-v1 --kernel build-ref/libmuse-reference.so
build-ref/muse-check-gemv .local/gemv-v1/*.bin
~~~

Dữ liệu gồm QKVG, O, gate/up và down của lớp 0 cùng toàn bộ LM head. Mỗi tệp chứa revision, seed 906, N, K, A8 từ một vector chuẩn ngẫu nhiên, tổng nhóm, sx, mã và cặp metadata v1 cùng hai đầu ra CPU W4A8. Định dạng MIGEMV01. Dùng lại đúng bộ tệp này khi đổi binary. Host mô phỏng thứ tự cộng của 32 lane mỗi hàng, kiểm L2 tương đối dưới 1e-5 so với chuẩn cùng nhánh và yêu cầu hai nhánh BF16 khớp bit. Xem [15 kết quả CPU](results/p2a-gemv-cpu.txt).

Chuẩn duy nhất là `meta`, mô phỏng quy tắc giải mã W4 làm tròn BF16, lượng tử hóa A8 và tích lũy FP32 của Meta. Dùng `meta_rel_l2` và `meta_max_abs` để so độ chính xác. Sai số so với công thức riêng của từng nhánh chỉ dùng để phát hiện lỗi triển khai. Ví dụ, `grouped` khớp công thức riêng vẫn có thể lệch Meta.

Trước khi cộng offset và nhân scale, `muse-check-gemv` so từng tổng INT32 của 32 lane với phép nhân vô hướng theo thứ tự cột. Trường `dots_checked` của `grouped` phải bằng N × K / 256. Hai nhánh BF16 không dùng dot INT32 nên ghi 0. Nếu sai, chương trình báo hàng, nhóm, giá trị mong đợi và thực tế. Chạy `ctest --test-dir build-ref -R group-dot --output-on-failure` để kiểm riêng phép tách nibble và dấu của byte A8.

### Chạy khi có MI50 32 GiB

Build theo [Probe HIP](#probe-hip), xác nhận probe qua trước khi đo. Dùng hai tên log mới. Đo mốc trước, sau đó chạy binary cần kiểm với cùng tệp, thiết bị và stack. Có thể dùng cùng binary trong cả hai lần đầu để kiểm độ dao động.

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-probe &&
build-native-hip/muse-bench .local/gemv-v1/*.bin > .local/base.jsonl &&
build-native-hip/muse-bench .local/gemv-v1/*.bin > .local/candidate.jsonl &&
python -m tools.bench_tradeoff .local/candidate.jsonl &&
python -m tools.bench_compare .local/base.jsonl .local/candidate.jsonl --max-regression 0.05
~~~

Mỗi tệp có ba dòng JSON cho mỗi shape. Trước warm-up, `audit_dots` dùng chung hàm dot4 và cây cộng với `grouped`. Host đọc lại từng tổng, kiểm hai vùng canh và đối chiếu chính xác với CPU. Bộ đệm kiểm tra được giải phóng trước khi đo. Trước khi đo, kiểm vùng canh, giá trị hữu hạn, L2 tương đối dưới 1e-5 với chuẩn CPU của nhánh và khớp bit giữa meta với bf16_lut trên GPU. Nếu kiểm thất bại, chương trình thoát khác 0 và không xuất báo cáo dở dang.

- Sáu lượt làm nóng, 60 lượt đo mỗi nhánh, xoay thứ tự sau mỗi vòng. HIP events trên cùng stream đo một GEMV. Wall clock tính từ lúc ghi event đầu qua đồng bộ event cuối. Cả hai loại khỏi phép đo thời gian đọc tệp, tạo A8 và upload.
- `rel_l2` và `max_abs` đối chiếu CPU cùng nhánh. `meta_rel_l2` và `meta_max_abs` đối chiếu CPU meta. Nếu chuẩn bằng 0, dùng sai số tuyệt đối. Thông số thanh ghi, LDS và local memory từ HIP có thể kiểm thêm trong `build-native-hip/isa/bench.metadata`.
- `bench_tradeoff` báo sai số so với Meta và hệ số tăng tốc GPU p50, p95 cho từng shape. Chia thời gian của `meta` cho thời gian nhánh đang xét ở cùng phân vị. Giá trị lớn hơn 1 là nhanh hơn. Tính thêm chi phí tạo A8 khi đánh giá toàn bước.
- `bench_compare` kiểm cùng shape và nhánh giữa hai lần chạy. Báo lỗi nếu thiếu mốc, thiếu nhánh, sai kết quả, khác stack hoặc p50/p95 GPU hay wall vượt ngưỡng. Mức 5% minh họa cần được kiểm lại bằng nhiều lần chạy thực tế trước khi tuning. Công cụ không xếp hạng ba cách tính với nhau.

### So hai cách cộng của grouped

Dùng cùng bộ MIGEMV01. Lệnh đầu chạy trên CPU. Lệnh sau cần MI50 đã qua probe.

~~~sh
build-ref/muse-check-gemv --compare-reductions .local/gemv-v1/*.bin > .local/reductions-cpu.jsonl
build-native-hip/muse-bench --compare-reductions .local/gemv-v1/*.bin > .local/reductions-hip.jsonl
~~~

Mỗi dòng là một shape. Báo cáo này có cấu trúc riêng, không dùng làm đầu vào cho `bench_compare`. Đường `grouped` cộng trong từng nhóm INT32 rồi áp offset và scale. Đường `grouped_row` tích lũy FP32 trong từng lane qua tất cả nhóm rồi cộng cây một lần. Lane `g % 32` cộng hiệu chỉnh offset đúng một lần cho nhóm g, kể cả khi K có 78 nhóm.

- `local_dots_checked` đếm các tích vô hướng tám cột đã kiểm chính xác với CPU, bằng NK/8. Trên GPU, `audit_local` trả kết quả từng đợt tối đa 1.024 hàng trước warm-up.
- `group_rel_l2` và `row_rel_l2` kiểm triển khai so với công thức grouped trên CPU, ngưỡng dưới 1e-5. `delta_rel_l2` đo riêng ảnh hưởng của đổi thứ tự cộng, lấy đầu ra theo nhóm làm mẫu số. Mỗi trường có thêm sai số tuyệt đối cực đại tương ứng.
- Dùng `group_meta_rel_l2` và `row_meta_rel_l2` để đánh giá sai số so với Meta. Trên MI50, đo xen kẽ Meta và hai cách cộng, mỗi kernel có 6 lượt làm nóng và 60 lượt đo. Hệ số tăng tốc p50 và p95 đều tính theo thời gian của Meta trên cùng shape.

[Xem kết quả CPU](results/p2a-reductions-cpu.jsonl). Chưa dùng số liệu này để chọn cách cộng cho autotuner.

### So số lane mỗi hàng

Chạy trên cùng bộ MIGEMV01 đã chuẩn bị ở trên. Lệnh thứ hai cần MI50 đã qua probe.

~~~sh
build-ref/muse-check-gemv --compare-lanes .local/gemv-v1/*.bin > .local/lanes-cpu.jsonl
build-native-hip/muse-bench --compare-lanes .local/gemv-v1/*.bin > .local/lanes-hip.jsonl
~~~

Mỗi shape có bốn dòng JSON. Các cấu hình `grouped` chỉ đổi cách chia việc, nên yêu cầu `max_abs` bằng 0 so với chuẩn grouped CPU. `meta_rel_l2` và `meta_max_abs` vẫn đo độ lệch so với chuẩn Meta. Trên GPU, kiểm vùng canh và đầu ra từng cấu hình trước khi đo. Chạy xen kẽ bốn cấu hình với Meta, 6 lượt làm nóng và 60 lượt đo mỗi kernel. Báo hệ số tăng tốc GPU ở p50 và p95 so với Meta. Thời gian chưa bao gồm tạo A8. Log có cấu trúc riêng, đọc trực tiếp theo `n`, `k`, `lanes` và `load_bits`.

| Lane mỗi hàng | Bit W4 đọc mỗi lane mỗi vòng | VGPR cho K 4096 / 6656 / 19968 | SGPR |
|---|---|---|---|
| 8 | 128 | 21 / 21 / 21 | 20 |
| 16 | 64 | 20 / 20 / 20 | 20 |
| 32 | 32 | 17 / 18 / 18 | 20 |
| 64 | 32 | 24 / 24 / 24 | 20 |

Bảng lấy từ metadata cross-compile ROCm 7.14.0-3 cho gfx906. Cả 12 kernel có private segment bằng 0. [Kết quả CPU](results/p2a-lanes-cpu.jsonl) dùng trọng số thật và A8 tổng hợp seed 906. Chờ đo MI50 trước khi chọn cấu hình.

## Danh mục kernel GEMV

Dùng các tệp MIGEMV01 đã chuẩn bị ở phần [GEMV](#so-ba-nhánh-gemv). Lệnh đầu chạy mô phỏng CPU cho từng kernel tương thích và xuất một dòng JSON cho mỗi cặp kernel và shape. Hai lệnh sau kiểm lựa chọn theo ID và đường dự phòng.

~~~sh
build-ref/muse-check-gemv --catalog .local/gemv-v1/*.bin > .local/catalog.jsonl
build-ref/muse-check-gemv --kernel gemv.grouped.tile16.v1 .local/gemv-v1/o.bin
build-ref/muse-check-gemv --kernel obsolete.v0 .local/gemv-v1/*.bin
~~~

ID rỗng hoặc không tồn tại trả về `gemv.meta.v1` với `fallback=true` khi đầu vào hợp lệ. ID đã biết nhưng không tương thích bị từ chối. Kiểm [kết quả CPU](results/p2b-catalog-cpu.json) theo `op` và `kernel_id`. Dùng `meta_rel_l2` và `meta_max_abs` để so sai số với Meta. Bộ kiểm tra không tự chọn kernel nhanh nhất.

Log HIP mới ghi `layout=mi50-v1`, `dtype=w4a8-f32`, `op` và `kernel_id`. Số lane thuộc cấu hình kernel. Log cũ ghi số lane trong tên layout. `bench_compare` vẫn đọc cặp log cũ đồng nhất và từ chối so sánh nếu chỉ một phía có thông tin danh mục, thiếu trường hoặc ID khác nhau.

## Autotuner GEMV gfx906

Xem [kế hoạch đã biên dịch](results/p2b-tune-plan.json) hoặc tạo lại mà không cần KFD. Kích thước binary tính theo tệp thực thi tại thời điểm chạy.

~~~sh
build-native-hip/muse-bench --tune-plan > .local/tune-plan.jsonl
~~~

Để kiểm thứ tự cộng, chạy mô phỏng CPU trên cùng tệp MIGEMV01 ở phần GEMV.

~~~sh
build-ref/muse-check-gemv --compare-pipelines .local/gemv-v1/*.bin > .local/pipeline-cpu.jsonl
ctest --test-dir build-ref -R pipeline --output-on-failure
~~~

[Kiểm vòng K](../tests/pipeline.cpp) theo dõi từng lần đọc và sử dụng dữ liệu cho 16, 26 và 78 nhóm. Mỗi nhóm được đọc đúng một lần, giữ nguyên thứ tự cộng. Đoạn cuối xử lý riêng các nhóm còn dư rồi dùng hết phần đã đọc trước. [45 kết quả CPU](results/p2b-pipeline-cpu.jsonl) đều khớp grouped trên năm shape. Sai số L2 tương đối lớn nhất so với Meta là 0,166%.

Với ROCm 7.14.0-3, 24 kernel mới dùng 19–37 VGPR, 20–24 SGPR và private segment bằng 0. Tệp muse-bench tăng từ 208.984 lên 309.352 byte khi thêm các biến thể và lên 324.792 byte sau khi thêm dispatch. ISA xác nhận lệnh dot4 cho từng biến thể. Mức chồng lấp giữa đọc bộ nhớ và tính toán còn phụ thuộc trình biên dịch và phần cứng.

Sau khi probe đạt trên MI50, dùng cùng tệp MIGEMV01 ở phần GEMV.

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-probe &&
python -m tools.tune build-native-hip/muse-bench .local/gemv-v1/*.bin --runs 3 > .local/tune.json
~~~

Mỗi lần chạy kiểm dot INT32, vùng canh và đầu ra trước khi đo. Lỗi vùng canh, lỗi dot hoặc sai chuẩn Meta làm dừng phiên đo. Với từng ứng viên còn lại, lỗi so với công thức riêng từ 1e-5 trở lên hoặc kết quả không hữu hạn bị loại trước khi đo. LUT phải khớp bit với Meta trên GPU và các kernel tile phải khớp chính xác đầu ra grouped CPU. Lỗi bị loại được ghi trong `reason`.

Mỗi kernel hợp lệ chạy nóng 6 lượt. Sau đó thứ tự xoay vòng với ít nhất 60 lượt đo, làm tròn lên bội của số cấu hình hợp lệ để cân bằng vị trí. Nếu cả 24 cấu hình đạt, mỗi cấu hình có 72 lượt đo. Các lần chạy phải có cùng seed, thiết bị, stack, binary và bộ cấu hình. Báo cáo lưu các lượt trong `samples`, lý do loại trong `rejected`, trung vị p50 và p95 GPU giữa các lần chạy cùng khoảng dao động p50 trong `ranked`.

Mặc định chỉ xếp hạng đầu ra khớp từng bit với kernel Meta trên cùng thiết bị. Sai số `meta_rel_l2` vẫn đo với chuẩn CPU Meta. Các mẫu grouped đúng công thức nhưng lệch Meta vẫn có thời gian trong `samples` để xem đánh đổi. Chỉ dùng `--max-meta-l2` khi đã chọn ngân sách sai số cho grouped. Hòa p50 ưu tiên Meta. Kết quả chỉ áp dụng cho một phép chiếu với A8 có sẵn. Mặc định lệnh chỉ in báo cáo.

## Profile và dispatch GEMV

Trên MI50, chạy hai lệnh sau từ thư mục gốc sau khi nạp môi trường ROCm và chuẩn bị các tệp GEMV.

~~~sh
python -m tools.tune build-native-hip/muse-bench .local/gemv-v1/*.bin --runs 3 \
  --profile profiles/gfx906/muse-glimmer-1.5-30b.json > .local/tune.json
python -m tools.profile build-native-hip/muse-bench .local/gemv-v1/*.bin
~~~

Chỉ ghi profile sau ít nhất ba lần đo theo chuẩn khớp bit với Meta. Không kết hợp `--max-meta-l2` với `--profile`. Tệp mới thay thế tệp cũ bằng thao tác đổi tên nguyên tử sau khi kiểm tra các lượt đo và tính lại thứ hạng. Lệnh thứ hai đọc đường dẫn mặc định ở trên. Dùng `--profile PATH` nếu đã lưu ở nơi khác.

Mỗi dòng JSON ứng với một ca. `profile_hit` cho biết có tìm được cấu hình khớp hay không. `requested` là lựa chọn gửi cho GPU, `candidate` là cấu hình thực dùng. Khi thiếu profile hoặc ứng viên bị loại, `fallback` bằng true và dùng Meta. Nếu Meta thắng ngay từ lúc đo và profile hợp lệ, `fallback` bằng false.

Đây là bước kiểm tra dispatch trong bộ đo GEMV. Mỗi ca đều chạy Meta và đối chiếu từng bit nếu chọn kernel khác. Lỗi vùng canh hoặc lỗi chuẩn Meta làm dừng lệnh. Chưa tích hợp vào luồng suy luận và chưa đo chi phí dispatch trên MI50.

## Kiểm layout W4 trên CPU

~~~sh
python -m tools.audit_layout .local/target .local/glimmer-target.mi50 > .local/layout-cpu.json
~~~

Công cụ xác minh checkpoint theo revision đã ghim, sau đó thử bốn tổ hợp trên từng ma trận. Mỗi nhóm có 256 trọng số W4 trong 128 byte và hai giá trị FP16. Với N hàng và G nhóm mỗi hàng, các vùng liên tục trong bộ nhớ có dạng sau.

| Thứ tự | Mã W4 | Metadata xen cặp | Metadata tách |
|---|---|---|---|
| Theo hàng | N × G × 128 | N × G × 2 | 2 × N × G |
| Theo nhóm | G × N × 128 | G × N × 2 | 2 × G × N |

Tầng 0 có QKVG, O, down và hai thứ tự gate/up (xen cặp hoặc hai nửa liên tiếp). Embedding và LM head được đọc riêng từ nguồn. Tổng cộng có 28 ca. Mỗi ca đảo toàn bộ hàng về byte QAT và kiểm từng bit của mã, scale và offset. Với sáu ma trận có cùng layout như tệp v1, kiểm thêm từng byte trực tiếp trong artifact. Trên hàng đầu, giữa và cuối, công cụ tính địa chỉ phẳng riêng để mô phỏng load 32, 64 và 128 bit cho mọi nhóm. Mỗi nhóm tương ứng 32, 16 hoặc 8 lần đọc mã theo độ rộng đã chọn.

Trong [báo cáo CPU](results/p2b-layout-cpu.json), `pack_ms` đo một lần sắp xếp trên RAM, `scan_and_verify_ms` gồm đảo layout và so với nguồn. `mean_gather_restore_us` đo trung bình 256 lượt đọc và phục hồi từng hàng embedding ngẫu nhiên với seed 906. Thời gian có chi phí NumPy và không đại diện cho tốc độ GEMV hay băng thông MI50.

`extra_bytes_if_retained` ước tính số byte dữ liệu tăng thêm khi giữ cả v1 lẫn một phương án khác, chưa tính padding hoặc bộ nhớ tạm. Khi chỉ tách metadata và giữ nguyên thứ tự hàng, có thể dùng chung mã W4. Với mỗi ma trận vocab, phần tăng là 21.012.992 byte nếu dùng chung mã hoặc 693.428.736 byte khi giữ thêm toàn bộ ma trận. Cần đo upload, VRAM, tra embedding và quét vocab trên GPU trước khi lưu lựa chọn theo shape.

## Gate và up theo cặp

Dùng ca tầng 0 từ bộ GEMV v1, mã W4 và metadata thật với A8 sinh từ seed 906.

~~~sh
build-ref/muse-check-gemv --gate-up .local/gemv-v1/gate_up.bin
# Trên MI50
build-native-hip/muse-gate-up .local/gemv-v1/gate_up.bin > .local/gate-up.jsonl
~~~

[Kiểm CPU](results/p2b-gate-up-cpu.jsonl) so từng bit của 19.968 cặp trước SiLU với phép chiếu từng hàng theo cùng cây cộng. Meta và BF16 LUT phải khớp với mô phỏng Meta. Grouped phải khớp với grouped độc lập. Trường `independent_exact` ghi kết quả kiểm này. Các trường `gate_meta_rel_l2` và `up_meta_rel_l2` luôn lấy chuẩn Meta CPU lưu trong ca GEMV.

Bộ đo HIP kiểm toàn bộ đầu ra và vùng canh trước khi đo, kể cả khi rút còn 19.967 cặp để tile cuối thiếu một cặp. Cả hai cách dùng cùng trọng số xen cặp, cùng đầu ra FP32 159.744 byte. Mỗi chế độ chạy nóng 6 lượt và đo 60 lượt đảo thứ tự. Một mẫu thời gian GPU gồm cả hai launch riêng hoặc một launch chung. Chưa tính SiLU, lượng tử hóa A8 tiếp theo hay thời gian nạp.

| Chế độ | VGPR riêng / chung | SGPR riêng / chung |
|---|---:|---:|
| Meta | 31 / 38 | 16 / 18 |
| BF16 LUT | 34 / 45 | 16 / 18 |
| Grouped | 25 / 30 | 20 / 20 |

Metadata gfx906 khi biên dịch với ROCm 7.14.0-3 cho sáu kernel đều ghi private segment và số thanh ghi spill bằng 0. Cần đo trên MI50 để biết việc giảm một launch và dùng chung A8 có bù được số VGPR tăng thêm hay không.

## SwiGLU và A8 trước down

~~~sh
python -m tools.bench_swiglu build-ref/muse-check-swiglu
OPENBLAS_NUM_THREADS=1 python -m tools.bench_swiglu build-ref/muse-check-swiglu \
  --target .local/target --fixtures .local/fixtures --kernel build-ref/libmuse-reference.so \
  > .local/swiglu-cpu.jsonl
~~~

Lệnh đầu kiểm đầu ra toàn 0, cực đại âm ở phần tử cuối cùng với các điểm làm tròn giữa hai số nguyên, bão hòa ở scale nhỏ nhất và dữ liệu ngẫu nhiên seed 906. Lệnh thứ hai bổ sung 402 ca từ các trace Meta của vi, code và tool ở tầng 0, 1, 2, 3, 48 và 51. Công cụ dựng lại gate/up từ residual và trọng số Meta, buộc kết quả SwiGLU NumPy khớp từng byte với trace trước khi gửi sang C++. Đây là phép kiểm riêng bước sau gate/up.

[CPU](results/p2b-swiglu-cpu.json) kiểm 406 ca. Đường tách và gộp phải khớp bit ở z, scale FP16, từng mã A8 và tổng INT32 của 78 nhóm. C++ kiểm lại bộ lượng tử hóa với kết quả NumPy trên cùng z chuẩn. Khi so z tính bằng C++ với chuẩn Meta, sai số L2 tương đối phải dưới 1e-5. Báo riêng các thay đổi sau lượng tử hóa qua `scale_changed`, `codes_changed` và `sums_changed`. Trên tập đã chạy, cả ba đều bằng 0.

Trên MI50 thay `build-ref/muse-check-swiglu` bằng `build-native-hip/muse-swiglu` và đổi tệp đầu ra. Bộ đo kiểm từng cực đại cục bộ rồi đo 60 lượt xen kẽ sau 6 lượt làm nóng mỗi cách. Thời gian HIP event bao gồm ghi z 79.872 byte và các kernel nối tiếp trên cùng stream, từ gate/up đã có trong VRAM đến A8 và tổng nhóm. Chưa đo trên MI50.

## Down và post-norm

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python -m tools.bench_down build-ref/muse-check-down \
  --target .local/target --fixtures .local/fixtures --kernel build-ref/libmuse-reference.so \
  > .local/down-cpu.jsonl
~~~

Trên MI50 thay chương trình kiểm CPU bằng `build-native-hip/muse-down` và đổi tệp đầu ra. Mỗi ca lấy token cuối của vi, code hoặc tool tại block 0, 1, 2, 3, 48 và 51. Bộ kiểm lấy SwiGLU từ trace Meta, lượng tử hóa A8 và dùng trọng số down từ checkpoint gốc. Trước khi tạo tệp tạm, phải khôi phục đúng từng byte của `ffn` và `x` bằng đường chuẩn Meta. Post-norm trước residual được tính lại bằng NumPy vì trace không lưu riêng điểm này.

[Số liệu CPU](results/p2b-down-cpu.jsonl) gồm 18 vị trí × 3 chế độ. Bảng ghi sai số L2 tương đối lớn nhất so với chuẩn Meta tại từng điểm. Mỗi cột lấy cực đại riêng.

| Chế độ | Down | Post-norm | Sau residual |
|---|---:|---:|---:|
| Meta | 4,62e-9 | 1,17e-7 | 6,40e-8 |
| BF16 LUT | 4,62e-9 | 1,17e-7 | 6,40e-8 |
| Grouped | 1,27e-3 | 1,44e-3 | 6,92e-4 |

Bộ đo HIP so cách tách ba launch với cách gộp hai launch. Cả hai ghi 6.656 giá trị down FP32 và 1.664 tổng bình phương cục bộ FP32. Bản gộp tránh đọc lại 26.624 byte down để tính tổng cục bộ. Trước khi đo, hai cách phải khớp từng bit ở down, các tổng cục bộ, post-norm và đầu ra. Kiểm riêng phép cộng residual và đối chiếu với mô phỏng CPU. Mỗi cách chạy nóng 6 lượt rồi đo 60 lượt xen kẽ, gồm ghi post-norm để kiểm tra. Thời gian bắt đầu khi đã có A8 của SwiGLU. Còn đo FFN trọn vẹn và kiểm trên MI50.

## FFN từ residual đến residual

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python -m tools.bench_ffn build-ref/muse-check-ffn \
  --target .local/target --fixtures .local/fixtures --kernel build-ref/libmuse-reference.so \
  > .local/ffn-cpu.jsonl
~~~

Trên MI50 dùng `build-native-hip/muse-ffn` và đổi tệp đầu ra. Mỗi ca bắt đầu từ residual sau attention của token cuối, ở block 0, 1, 2, 3, 48 hoặc 51. Công cụ dựng lại các mốc chuẩn bằng trọng số QAT gốc của Meta và kiểm từng byte SwiGLU, down và residual cuối với fixture. Từng nhánh tự tính pre-norm, A8, gate/up, SwiGLU, A8 lần hai, down, post-norm và residual. Các block được kiểm riêng nên kết quả không phản ánh sai số tích lũy qua 52 lớp.

[Trace CPU](results/p2b-ffn-cpu.jsonl) có 54 dòng cho 18 vị trí và ba nhánh. Sai số L2 tương đối cực đại của từng bước so với chuẩn Meta như sau.

| Nhánh | Gate/up | SwiGLU | Down | Post-norm | Sau residual |
|---|---:|---:|---:|---:|---:|
| Meta và BF16 LUT | 1,70e-8 | 7,61e-8 | 4,62e-9 | 1,17e-7 | 6,40e-8 |
| Grouped | 1,51e-3 | 1,93e-3 | 2,04e-2 | 2,19e-2 | 1,24e-2 |

Hai nhánh đầu khớp từng bit với nhau và giữ nguyên scale cùng mã ở cả hai bước A8 so với chuẩn. Với grouped, A8 trước gate/up vẫn khớp. Sau SwiGLU, 684 trên 359.424 mã thay đổi và 11 trên 18 vị trí có scale khác. Trường `output_meta_a8_rel_l2` đo lại sau residual với down grouped nhận A8 chuẩn của Meta. Trường `output_vs_control_rel_l2` lấy đầu ra đối chứng này làm mẫu số. Ca vi, block 2, token 9 có sai số cuối cao nhất. Khi dùng A8 chuẩn cho down, sai số giảm từ 1,239% xuống 0,0692%. Vì vậy cần đánh giá cả FFN trước khi chọn kernel theo chi phí và sai số.

| Thành phần | Launch tách | Launch gộp |
|---|---:|---:|
| Pre-norm và A8 | 2 | 1 |
| Gate/up | 2 | 1 |
| SwiGLU và A8 | 3 | 2 |
| Down, post-norm và residual | 3 | 2 |
| **Tổng** | **10** | **6** |

Hai đường HIP dùng chung một stream và giữ scale trên GPU. Mỗi đường cấp 353.508 byte trung gian, gồm các vector phục vụ kiểm tra, chưa tính padding, trọng số, residual đầu vào và đầu ra cuối. Đây là dung lượng vùng đệm theo mã nguồn. HIP event bao trọn chuỗi kernel, loại thời gian upload và đọc kết quả để kiểm tra. Trước khi đo, phải khớp từng bit giữa hai đường, đối chiếu phép chiếu với A8 thực tế và so BF16 LUT với Meta. Sau 6 lượt làm nóng, đo 60 lượt mỗi đường, luân phiên thứ tự. Số đo trên MI50 được lưu tại [p2b-ffn-mi50.jsonl](results/p2b-ffn-mi50.jsonl) (bản gộp 6 launch thắng 10 launch ở cả ba nhánh).

## Chạy suy luận 52 lớp trên MI50 (`muse-run` và `chat.py`)

Sau khi build `build-native-hip` và có `.local/glimmer-target.mi50`:

~~~sh
unset HSA_OVERRIDE_GFX_VERSION
# Chat tương tác giữ phiên & KV prefix trên MI50 (không cần nạp lại 14,4 GB giữa các lượt)
uv run --no-project --with tokenizers==0.23.3 python tools/chat.py --interactive --mode grouped --max-tokens 64

# Đo hiệu năng, kiểm tra chunking, tái sử dụng prefix và HIP Graph
build-native-hip/muse-run --model .local/glimmer-target.mi50 --mode grouped --ids 200000,101,102,103 --max-tokens 32 --warmup --profile-decode
build-native-hip/muse-run --model .local/glimmer-target.mi50 --mode grouped --ids 200000,101,102,103,104,105,106,107 --max-tokens 64 --warmup --test-graph
build-native-hip/muse-run --model .local/glimmer-target.mi50 --mode grouped --capacity 8192 --ids 200000,101,102,103,104,105,106,107,108,109,110,111 --max-tokens 16 --warmup --test-prefix-reuse

# Đối chiếu trace 52 lớp GPU với fixture CPU Meta
.venv/bin/python -m tools.verify_gpu_trace .local/glimmer-target.mi50 .local/fixtures/vi/meta --mode bf16_lut
~~~

## DFlash-2 W4A16 tùy chọn trên MI50 (`--assistant`)

~~~sh
# Tải và đóng gói assistant `.local/glimmer-assistant.mi50`
.venv/bin/python -m tools.fetch_assistant .local/assistant
.venv/bin/python -m tools.convert_assistant .local/assistant .local/glimmer-assistant.mi50 --target-config .local/target/config.json

# Đo kernel W4A16/BF16 BF16-exact và kiểm parity greedy + rollback + benchmark DFlash-2
unset HSA_OVERRIDE_GFX_VERSION
build-native-hip/muse-w4a16
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --mode grouped --capacity 8192 --max-tokens 64 --ids 200000,40,104,324,10733,159276,1556,198 --test-dflash
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --mode grouped --capacity 8192 --max-tokens 128 --ids <ids> --bench-dflash
~~~

Kết quả kiểm chứng được lưu tại [p5-w4a16-mi50.json](results/p5-w4a16-mi50.json), [p5-dflash-parity-mi50.json](results/p5-dflash-parity-mi50.json) và [p5-dflash-bench-mi50.json](results/p5-dflash-bench-mi50.json). Target độc lập giữ làm mặc định (`--assistant` bật opt-in, đạt **56,53 tok/s** ở `block=16` và **54,31 tok/s** ở `block=8` trên sinh mã Python).

## Kiểm LoRA trên CPU

Bốn tệp trong [manifest P7](results/p7-adapters.json) nằm dưới `.local/adapters/<tên tác giả>/`, giữ nguyên tên và chữ hoa. Có thể dùng đoạn sau để lấy đúng revision trên máy mới. Không thực thi mã từ repo adapter.

~~~sh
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
python -m tools.adapters .local/adapters
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python -m tools.audit_adapter_block .local/adapters \
  --target .local/target --fixtures .local/fixtures --kernel build-ref/libmuse-reference.so
~~~

[Kiểm chuyển adapter](results/p7-blocks.json) chạy riêng block 0 từ embedding và block 2 từ đầu ra block 1 của fixture Meta. Mỗi lần thử dùng hệ số 0, bật ở 0,75 rồi tắt. Khi hệ số 0 hoặc tắt, mọi điểm trace đã ghi của block phải trùng từng byte với Meta. Khi bật, `change_rel_l2` đo mức thay đổi đầu ra so với Meta. Con số này không đánh giá chất lượng câu trả lời. Ở meepen, cả hai cặp o_proj và down_proj của block 0 và 1 đều chứa toàn số 0.

### Đối chiếu độc lập với GGML và PEFT

Phép thử bổ sung dùng [llama.cpp d8c5a34](https://github.com/ggml-org/llama.cpp/tree/d8c5a344f5c090eb2bbccdf43659911ca369a850) với thư viện CPU tĩnh và Python riêng có PEFT 0.22.0, PyTorch 2.11.0 và Safetensors. Đặt `L` trỏ tới checkout llama.cpp đã build và `PEFT_PYTHON` tới trình thông dịch đó.

~~~sh
g++ -std=c++20 -O2 -I"$L/src" -I"$L/include" -I"$L/ggml/include" tests/lora_ggml.cpp \
  -L"$L/build/ggml/src" -lggml-cpu -lggml-base -fopenmp -o build-ref/lora-ggml
OPENBLAS_NUM_THREADS=1 python -m tools.audit_adapters .local/adapters \
  --ggml build-ref/lora-ggml --peft-python "$PEFT_PYTHON"
~~~

[Đối chiếu FP32](results/p7-oracles.json) dùng một vector xác định cho mỗi phép chiếu và ID 0, 202047, 7, 0 cho embedding AtomicChat. Hệ số 0,75 chỉ dùng để kiểm đường nhân scale. GGML đọc trực tiếp GGUF, dùng `get_scale` của llama.cpp và nhân hai ma trận hoặc tra hàng. PEFT chạy lớp Linear có đầu ra nền bằng 0 để tách phần LoRA. Ngưỡng kiểm L2 tương đối từng hàng là 1e-4. Đây là phép kiểm phần hiệu chỉnh riêng, chưa so logits của model đầy đủ.

## Trace LoRA xuyên suốt 52 lớp

Chuẩn bị [ba adapter](#kiểm-lora-trên-cpu), thư viện CPU và các fixture `vi`, `code`, `tool` gồm cả `meta` và `grouped`. Nếu cần dựng lại fixture trên máy mới, dùng đúng ID lưu ở trường `ids` của [báo cáo P7](results/p7-trace.json) với `tools.reference`. Mỗi thư mục đầu ra phải mới để tránh trộn các lượt chạy.

~~~sh
(
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
for mode in meta grouped bf16_lut; do
  python -m tools.adapter_trace .local/adapters ".local/trace-$mode" \
    --target .local/target --fixtures .local/fixtures --kernel build-ref/libmuse-reference.so \
    --mode "$mode" --strength 0.75 || exit 1
done
python -m tools.adapter_scores .local/trace-meta .local/trace-grouped .local/trace-bf16_lut \
  --fixtures .local/fixtures --adapters .local/adapters > .local/p7-details.json
)
~~~

Dùng thêm `--summary-only` ở lệnh chấm điểm để chỉ xuất bảng tổng hợp và danh sách ID. Bản đầy đủ có `tasks` gồm các điểm trace từng lớp, mã token dự đoán ở vị trí cuối và số mã A8 hoặc scale thay đổi. Các tensor thô nằm trong `.local`. Lệnh chạy trên CPU nên không dùng thời gian thực thi để xếp hạng MI50.

Mỗi nhánh chạy lần lượt AtomicChat, mrfakename, meepen rồi tắt adapter trên cùng đối tượng graph. Riêng nhánh Meta chạy thêm AtomicChat ở hệ số 0 trước khi bật. Mỗi lượt bắt đầu từ ID prompt gốc. Khi tắt, các điểm trace và mọi logit phải khớp từng byte với fixture gốc cùng công thức. BF16 LUT được đối chiếu với Meta ở cả bốn trạng thái. Công cụ tính lại từng mã A8 và scale từ `gated` và `swiglu` tại các block 0, 1, 2, 3, 48, 51. Lỗi trộn ID, revision, hệ số hay sai dữ liệu kiểm chứng làm dừng báo cáo.

| Khóa trong báo cáo | Mốc so sánh |
|---|---|
| `adapter` | Cùng nhánh tính, tắt adapter |
| `kernel` | Cùng trạng thái adapter, nhánh Meta |
| `total` | Grouped bật adapter so với Meta gốc. Với BF16 LUT, kết quả trùng so sánh `adapter` do đã kiểm khớp bit |
| `a8_delta_sensitivity` | Độ lệch L2 tương đối của phần LoRA khi thay x FP32 bằng mã A8 nhân scale, gộp sáu lớp theo từng phép chiếu. Chỉ tính ngoài graph |

KL tính theo hướng từ phân phối mốc sang ứng viên, dùng log tự nhiên trên toàn vocab. KL và số lần trùng top-1 tính trên cả 67 vị trí, kể cả hàng cuối của mỗi prompt. PPL lấy hàm mũ của NLL trung bình trên 64 token có nhãn kế tiếp, không nối nhãn giữa các prompt. Các vị trí dùng ID cố định nên phép thử đo mức thay đổi phân phối, chưa đánh giá chất lượng sinh tự do hay tỷ lệ từ chối.

Khi chuẩn L2 bằng 0, báo cáo ghi `null` cho tỷ lệ tương đối. Với meepen, cả sáu cặp o_proj được lấy mẫu đều có trọng số LoRA bằng 0. Chỉ down_proj ở block 2 có hiệu chỉnh khác 0 trong sáu block này. Không suy rộng kết quả của các điểm lấy mẫu cho các lớp còn lại.

Kết quả nhánh `meta` với hệ số 0,75 trên ba chuỗi cố định như sau. Cột top-1 tính số vị trí có cùng dự đoán với Meta gốc. PPL thấp hơn nghĩa là mô hình gán xác suất cao hơn cho các token đã có trong chuỗi.

| Trạng thái | Top-1 trùng | KL trung bình (nat) | PPL |
|---|---:|---:|---:|
| Tắt | 67/67 | 0 | 5,8993 |
| AtomicChat | 64/67 | 0,04208 | 6,1117 |
| mrfakename | 63/67 | 0,03238 | 6,1702 |
| meepen | 62/67 | 0,03879 | 5,9776 |

Chuỗi tool chiếm 45 trên 64 nhãn. Các con số này chỉ dùng kiểm hồi quy, chưa đủ để chọn adapter mặc định.

## Kiểm và đánh giá LoRA trên MI50 (P7-04 / P7-05)

Biên dịch `lora-test` cùng `muse-run` và chạy kiểm parity/đánh giá 12 cấu hình trực tiếp trên MI50 (giữ nguyên ROCm env đã xuất và `unset HSA_OVERRIDE_GFX_VERSION`):

~~~sh
cmake --build build-native-hip --target lora-test muse-run -j
./build-native-hip/lora-test
build-native-hip/muse-run --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 \
  --mode grouped --capacity 8192 --ids 200000,135407,45404,2830,12077,7399,2469,25794,30309,26 \
  --max-tokens 24 --adapter-strength 0.75 --test-lora
.venv/bin/python -m tools.eval_lora_gpu
~~~

Tùy chọn suy luận với adapter giữ nguyên trạng thái tắt theo mặc định; khi cần bật một adapter cụ thể, truyền `--adapter AtomicChat|mrfakename|meepen --adapters-dir .local/adapters --adapter-strength <s >`. Kết quả MI50 xem tại [p7-lora-parity-mi50.json](results/p7-lora-parity-mi50.json) và [p7-lora-eval-mi50.json](results/p7-lora-eval-mi50.json).

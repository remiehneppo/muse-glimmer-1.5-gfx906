# MI50 và ROCm · 21/12/2026

**Đưa 7.14.0 vào vòng thử chính của core HIP.** Giữ host làm đối chứng, thử bộ AMD tối thiểu trước khi bỏ công build từ nguồn. Chọn phiên bản phát hành sau khi chạy đúng trên MI50. Không nâng KMD host để thử user space.

## Bằng chứng theo từng lớp

| Lớp | Đã kiểm tra | Giới hạn kết luận |
|---|---|---|
| Phần cứng | [Bảng thông số 7.14.0](https://rocm.docs.amd.com/en/docs-7.14.0/reference/gpu-specs.html) có MI50 16/32 GiB, GCN5.1, gfx906, 60 CU, Wave64, 64 KiB LDS, 4 MiB L2. MI60 cũng là gfx906 nhưng có 64 CU. | Dùng tính tài nguyên và nhận diện card. |
| Hỗ trợ chính thức | [Ma trận 7.14.0](https://rocm.docs.amd.com/en/docs-7.14.0/compatibility/compatibility-matrix.html) và [release notes](https://rocm.docs.amd.com/en/docs-7.14.0/about/release-notes.html) liệt kê Instinct gfx950, gfx942, gfx90a và gfx908. [Hướng dẫn cài](https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html) chỉ sang TheRock cho GPU ngoài danh sách. | MI50 ngoài ma trận. gfx908 là MI100. Không thay target hoặc giả kiến trúc. |
| Lịch sử | [AMD thông báo](https://rocm.docs.amd.com/en/docs-6.1.0/about/CHANGELOG.html#amd-instinct-mi50-end-of-support-notice) 5.7 là dòng cuối hỗ trợ đầy đủ, maintenance từ 6.0, dự kiến kết thúc Q2/2024. [Ma trận 6.4.3](https://rocm.docs.amd.com/en/docs-6.4.3/compatibility/compatibility-matrix.html) cũng thiếu gfx906. | 6.4.3 là ứng viên đối chứng. Cả 6.4.3 và 7.14.0 đều cần kiểm thực nghiệm. |
| Mã nguồn | Tag TheRock `therock-7.14` có [target gfx906-dgpu](https://github.com/ROCm/TheRock/blob/418cd5f63abb7a604bad5874cd7b2e29334e640f/cmake/therock_amdgpu_targets.cmake#L69-L78) trong dgpu-all. [LLVM](https://github.com/ROCm/llvm-project/blob/46fcb339fb61119b337f973c7ca9e710a319fdd0/llvm/lib/Target/AMDGPU/GCNProcessors.td#L175-L177), [device libs](https://github.com/ROCm/llvm-project/blob/46fcb339fb61119b337f973c7ca9e710a319fdd0/amd/device-libs/oclc/CMakeLists.txt#L29-L36), [ROCr](https://github.com/ROCm/rocm-systems/blob/2b22ab0195cc1461cd9abf3b969e9dd7c10af350/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/isa.cpp#L373-L381) và [CLR](https://github.com/ROCm/rocm-systems/blob/2b22ab0195cc1461cd9abf3b969e9dd7c10af350/projects/clr/rocclr/device/device.cpp#L127-L137) còn nhận diện 906. | Nếu tự build, chọn đúng family. Target này loại hipBLASLt, hipSPARSELt, composable_kernel, rocWMMA, hipTensor và rocprofiler-compute. Core không cần chúng. |
| Cộng đồng | [ML-gfx906](https://github.com/mixa3607/ML-gfx906/blob/bf16498143084e05d4fc519a8746009535590918/rocm/README.md) có bản Ubuntu 24.04 `7.14.0-gfx906+20261018172427`. [Báo cáo Bonsai #304](https://github.com/PrismML-Eng/Bonsai-demo/issues/304) chạy một MI50 32 GB với image ROCm 7.14 của mixa3607, llama.cpp và Q1_0/Q2_0. | Đủ căn cứ cho một dòng thử dự phòng. Khác bản phân phối, model và lượng tử. Chưa có số đo MI-Kernel. |

## Gói AMD 7.14.0 trên Ubuntu 24.04 amd64

Đã đọc [Packages.gz của AMD](https://repo.amd.com/rocm/packages-multi-arch/ubuntu2404/dists/stable/main/binary-amd64/Packages.gz), SHA256 nén `b32a4db9546e160776481ee8ecdfdfb777a26f8164f11c46cfb99636ca968478`. Trong 462 mục phiên bản `7.14.0-3`, nhóm amdrocm7.14-gfx9* có 908, 90a, 942 và 950. Toàn chỉ mục không chứa chuỗi gfx906. Đây là metadata của gói, không phải danh sách target compiler.

Theo trường Depends, `amdrocm-runtime-dev7.14` kéo theo đúng năm gói AMD khác ngoài thư viện hệ thống. Khóa cả sáu ở `7.14.0-3` vì kho stable có nhiều phiên bản. Không cần gói theo GPU hay rocBLAS để bắt đầu T00. Tên file trong [pool](https://repo.amd.com/rocm/packages-multi-arch/ubuntu2404/pool/main/) là `<tên>_7.14.0-3_amd64.deb`.

| Tên | SHA256 theo chỉ mục |
|---|---|
| amdrocm-base7.14 | `4221475e72a3481ae746f7562d6db2094133bb5b9c394fd7f9f1820a5f83695b` |
| amdrocm-sysdeps7.14 | `6e6ab8b0560f9157ceb2afefe481eddb93789041cbb53137018571d749205a8b` |
| amdrocm-runtime7.14 | `3b940320e839d68e05360ef70e6c4d3222cd135a4b02d68ece2267366330748c` |
| amdrocm-runtime-dev7.14 | `2b3f822939a87291ccf19670c3a0a20472df6aa4ae3042472988afa7de552e8d` |
| amdrocm-llvm7.14 | `46f336f876528d0c2c98503491cb1e1e176986caaf2ea281f84c56c1a8822747` |
| amdrocm-llvm-dev7.14 | `d5319c83a26687ece983b03da6d68ca6b3dcf3f20313c5c93efd7fd9df9b7de9` |

## Thứ tự thử và quyết định

1. **Host**. Ghi kernel, amdgpu/KFD, firmware, ROCr/HIP, biến môi trường, thư viện nạp thật, nhiệt, điện và RAM khả dụng. Giữ launcher cũ nguyên trạng. Biên dịch lại cùng nguồn probe bằng toolchain của từng tổ hợp, kiểm đường dẫn runtime đã resolve. Không chạy chéo binary giữa các bản HIP để chấm PASS.
2. **AMD 7.14.0-3**. Prefix hoặc container sạch cùng KMD nếu tương thích, đúng bộ sáu gói. Phân biệt thiếu metapackage gfx906 với lỗi compiler, device libs, link, nạp code object và dispatch. Nếu thiếu BLAS, chỉ đánh dấu T01 tương ứng.
3. **6.4.3**. Dùng [kho Noble](https://repo.radeon.com/rocm/apt/6.4.3/dists/noble/main/binary-amd64/Packages.gz) và build dir riêng làm mốc 6.x. Bỏ lượt trùng host. Ghim đúng nguồn, phiên bản và SHA. Container dùng chung KMD, không giải quyết mọi lỗi driver.
4. **TheRock gfx906**. Chỉ mở nếu cần khoanh lỗi, thiếu target hoặc thử đối chứng ngoài. Tách build nguồn và binary cộng đồng thành hai dòng riêng, ghim commit hoặc digest. Không trộn Tensile hay thư viện từ stack khác. Image đầy đủ không làm bằng chứng build tối thiểu.
5. **Chọn**. Qua T02 và một phép T07 Gate/Up + Down trên mọi stack khả dụng trước khi tune. Giữ stack đạt kiểm đúng, ổn định, có thể tái lập. Khi hiệu năng trong nhiễu ưu tiên host đạt chuẩn. Xác nhận lại ứng viên phát hành ở T18–22. Ghi thất bại từng nhánh, không để một nhánh chặn nhánh đã qua.

## Ma trận bằng chứng cho mỗi tổ hợp

Ghi PASS, FAIL, BLOCKED hoặc chưa chạy cho từng hàng. Lưu phiên bản, lệnh, log, mã lỗi launch và đồng bộ. Không cộng dồn PASS giữa các bộ thư viện.

| Lớp | Phép thử và tiêu chí |
|---|---|
| Compiler ngoại tuyến | Dùng HIP Clang hoặc hipcc với `--offload-arch=gfx906`. Kiểm ELF, target features, disassembly dot4, device libs và link host. |
| KFD và ROCr | Quyền /dev/kfd và render node, rocminfo thấy đúng PCI BDF, gfx906, xnack/sramecc, 60 CU, Wave64. Đối chiếu hipGetDeviceProperties, hipMemGetInfo. |
| Runtime | Cấp phát, H2D, cộng 65537 phần tử, kiểm lỗi launch, sync, D2H so CPU. Thử lại qua process mới. |
| Core | T02 kiểm dot2, dot4 có dấu và HBM. T04–T08 dùng hàng thật. T15 kiểm nhóm bốn block. Build sạch khi thiếu engine đối chứng. |
| Model | T18 CLI và reset, T20–21 prefill, decode và KV, T22 đo holdout. |
| T01 tùy chọn | [CMake llama.cpp đã ghim](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-hip/CMakeLists.txt#L35-L56) yêu cầu HIP ≥6.3, hipBLAS và rocBLAS. Kiểm thêm Tensile và FA theo binary. Giới hạn này chỉ áp dụng cho T01. |

## Kết quả ngoại tuyến đã tái hiện · Ubuntu 24.04 x86-64

**PASS cho biên dịch và link. Chưa chạy thiết bị.** Tải và kiểm SHA256 khớp cả sáu gói trên, giải nén bằng `dpkg-deb -x` vào cùng thư mục stage tạm. Có `lib/llvm/amdgcn/bitcode/oclc_isa_version_906.bc` (2680 B). AMD Clang 23.0.0git revision 46fcb339 + patch 440716f8 tạo ELF gfx906, cả hai kernel có wavefront_size 64. Disassembly có `v_dot4_i32_i8` và `v_dot2_f32_f16`. Cả clang++ và hipcc link host với libamdhip64.so.7, không cần BLAS. Host nghiên cứu thiếu /dev/kfd. Chưa xác minh target features của card, runtime, giá trị dot hay thông lượng.

Probe độc lập cho compiler, lưu dưới tên `probe.hip`. Hàm main tạo tham chiếu để kiểm link HIP. Nó không dispatch kernel.

```cpp
#include <hip/hip_runtime.h>
extern "C" __global__ void probe(int *out, int a, int b) {
    out[threadIdx.x] = __builtin_amdgcn_sdot4(a,b,0,false);
}
using half2v = _Float16 __attribute__((ext_vector_type(2)));
extern "C" __global__ void probe2(float *out, half2v a, half2v b) {
    out[threadIdx.x] = __builtin_amdgcn_fdot2(a,b,0.0f,false);
}
int main() {
    int n = 0;
    return hipGetDeviceCount(&n) != hipSuccess || !n;
}
```

Lệnh chạy trong shell riêng tại thư mục chứa stage. Dùng `--no-gpu-bundle-output` vì mặc định device-only trả về offload bundle, llvm-readelf cần ELF tách riêng.

```sh
set -eu
R="$PWD/stage/opt/rocm/core-7.14"
export PATH="$R/bin:$R/lib/llvm/bin:$PATH" ROCM_PATH="$R" HIP_PATH="$R"
export LD_LIBRARY_PATH="$R/lib:$R/lib/llvm/lib"
clang++ --version
clang++ --rocm-path="$R" --offload-arch=gfx906 -O3 --cuda-device-only --no-gpu-bundle-output probe.hip -o probe.hsaco
llvm-readelf -hn probe.hsaco | grep -E 'Flags|gfx906|wavefront_size'
llvm-objdump -d probe.hsaco | grep 'v_dot'
clang++ --rocm-path="$R" --offload-arch=gfx906 -O3 probe.hip -o probe -L"$R/lib" -lamdhip64
readelf -d probe | grep NEEDED
ldd probe | grep -E 'libamdhip|not found'
hipcc --offload-arch=gfx906 -O3 probe.hip -o viahipcc
readelf -d viahipcc | grep NEEDED
```

SHA256 quan sát của probe.hip là `3204a7a490c6f6a0d8c76bfd97b4024fdb36259fc1e409588fbb35147af0692f`, probe.hsaco là `105a7238c17ffcee859b96a2d148d487f68e48644d07af4bc2f47a19048513e4`. Khi tái lập ở đường dẫn khác kiểm target và lệnh máy trước khi so hash binary.

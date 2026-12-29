#include "device.hpp"
#include <vector>

using namespace muse;
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
constexpr int count = 65537, words = 1 << 26, groups = 4096;

__global__ void add(int *a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        a[i] += i;
}
__global__ void dots(int *out, int x, int y, Half2 a, Half2 b) {
    out[0] = __builtin_amdgcn_sdot4(x, y, 0, false);
    out[1] = int(__builtin_amdgcn_fdot2(a, b, 0.f, false));
}
constexpr int rounds = 128;
template <bool Integer> __global__ void dot_chains(int *out, int x, int y, Half2 a, Half2 b) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int di[4] = {};
    float df[4] = {};
    for (int i = 0; i < rounds; ++i)
        for (int j = 0; j < 4; ++j) {
            if constexpr (Integer)
                di[j] = __builtin_amdgcn_sdot4(x, y + j, di[j], false);
            else {
                Half2 c = b;
                c[0] += _Float16(j);
                df[j] = __builtin_amdgcn_fdot2(a, c, df[j], false);
            }
        }
    for (int j = 0; j < 4; ++j)
        out[4 * tid + j] = Integer ? di[j] : int(df[j]);
}
__global__ void empty() {}
__global__ void scan(const uint4 *data, unsigned *sums) {
    __shared__ unsigned scratch[256];
    unsigned s = 0, l = threadIdx.x;
    for (int i = blockIdx.x * 256 + l; i < words; i += groups * 256) {
        auto v = data[i];
        s += v.x + v.y + v.z + v.w;
    }
    scratch[l] = s;
    for (int step = 128; step; step /= 2) {
        __syncthreads();
        if (l < unsigned(step))
            scratch[l] += scratch[l + step];
    }
    if (!l)
        sums[blockIdx.x] = scratch[0];
}

template <class F> double time_us(F launch) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
    launch();
    HIP(hipEventRecord(a));
    for (int i = 0; i < 100; ++i)
        launch();
    HIP(hipGetLastError());
    HIP(hipEventRecord(b));
    HIP(hipEventSynchronize(b));
    float ms;
    HIP(hipEventElapsedTime(&ms, a, b));
    HIP(hipEventDestroy(a));
    HIP(hipEventDestroy(b));
    return ms * 10;
}

int main() try {
    require_mi50();
    Buffer result;
    result.allocate(count * sizeof(int));
    std::vector<int> host(count, 17);
    HIP(hipMemcpy(result.ptr, host.data(), count * sizeof(int), hipMemcpyHostToDevice));
    add<<<(count + 255) / 256, 256>>>(result.as<int>());
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    HIP(hipMemcpy(host.data(), result.ptr, count * sizeof(int), hipMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
        if (host[i] != 17 + i)
            throw std::runtime_error("add mismatch");
    dots<<<1, 1>>>(result.as<int>(), 0x04fd02ff, 0x08070605, Half2{1, -2}, Half2{3, 4});
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    HIP(hipMemcpy(host.data(), result.ptr, 2 * sizeof(int), hipMemcpyDeviceToHost));
    if (host[0] != -5 + 12 - 21 + 32 || host[1] != -5)
        throw std::runtime_error("dot mismatch");
    std::cout << "add65537 dot4 dot2 PASS\n";
    for (bool integer : {true, false}) {
        double us = time_us([&] {
            if (integer)
                dot_chains<true>
                    <<<64, 256>>>(result.as<int>(), 0x04fd02ff, 0x08070605, Half2{1, -2}, Half2{3, 4});
            else
                dot_chains<false>
                    <<<64, 256>>>(result.as<int>(), 0x04fd02ff, 0x08070605, Half2{1, -2}, Half2{3, 4});
        });
        HIP(hipMemcpy(host.data(), result.ptr, 65536 * sizeof(int), hipMemcpyDeviceToHost));
        for (int i = 0; i < 65536; ++i)
            if (host[i] != rounds * (integer ? 18 - i % 4 : -5 + i % 4))
                throw std::runtime_error("dot chain mismatch");
        std::cout << (integer ? "dot4_us=" : "dot2_us=") << us << '\n';
    }
    Buffer data, copy;
    constexpr size_t bytes = words * sizeof(uint4);
    data.allocate(bytes);
    copy.allocate(bytes);
    HIP(hipMemset(data.ptr, 1, bytes));
    double launch = time_us([] { empty<<<1, 1>>>(); });
    double copy_us =
        time_us([&] { HIP(hipMemcpyAsync(copy.ptr, data.ptr, bytes, hipMemcpyDeviceToDevice)); });
    double read_us = time_us([&] { scan<<<groups, 256>>>(copy.as<uint4>(), result.as<unsigned>()); });
    std::vector<unsigned> sums(groups);
    HIP(hipMemcpy(sums.data(), result.ptr, groups * sizeof(unsigned), hipMemcpyDeviceToHost));
    for (auto x : sums)
        if (x != 0x01010101u * (words / groups) * 4u)
            throw std::runtime_error("HBM mismatch");
    std::cout << "empty_us=" << launch << " copy_GB_s=" << 2 * bytes / copy_us / 1000
              << " read_GB_s=" << bytes / read_us / 1000 << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

#pragma once
#include "container.hpp"
#include "layer_trace.hpp"
#include "device.hpp"
#include "vision_a8.hpp"
#include "vision_layout.hpp"
#include "vision_attention.hpp"
#include "lm_head_kernels.hpp"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <span>
#include <vector>

namespace muse::vision {
constexpr int D = 1536, H = 16, K = D / H, L = 6656;
constexpr int score_capacity = H * 1024 * 1024;

__device__ inline float bf(const uint16_t *p, int i) {
    return __uint_as_float(unsigned(p[i]) << 16);
}

__global__ void patchify(const uint8_t *rgb, float *x, const int *order, int width) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < 588; i += blockDim.x) {
        int y = (order[t] / width) * 14 + (i / 14) % 14;
        int col = (order[t] % width) * 14 + i % 14;
        float v = float(rgb[3 * (width * 14 * y + col) + i / 196]) * (2.f / 255.f) - 1.f;
        x[t * 1176 + i] = x[t * 1176 + 588 + i] = v;
    }
}

// The trainer resizes the learned 32x32 table with H and W swapped,
// then flattens it. Convert the window index back to the original raster.
__global__ void add_position(float *x, const uint16_t *table, const int *order, int w, int h) {
    int t = blockIdx.x, id = order[t];
    float u = fmaxf(0.f, (id % h + .5f) * 32.f / h - .5f);
    float v = fmaxf(0.f, (id / h + .5f) * 32.f / w - .5f);
    int x0 = int(u), y0 = int(v), x1 = min(x0+1,31), y1 = min(y0+1,31);
    float dx = u-x0, dy = v-y0;
    for (int c=threadIdx.x; c<D; c+=256) {
        float a = bf(table,(y0*32+x0)*D+c), b = bf(table,(y0*32+x1)*D+c);
        float d = bf(table,(y1*32+x0)*D+c), e = bf(table,(y1*32+x1)*D+c);
        x[t*D+c] += (a*(1-dx)+b*dx)*(1-dy) + (d*(1-dx)+e*dx)*dy;
    }
}

// Each Wave64 expands two contiguous groups. Scratch is reused between GEMMs.
template<int Bits>
__global__ void unpack(const uint8_t *codes, const __half *meta, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Bits == 4) {
        int q = (codes[i / 2] >> (4 * (i & 1))) & 15;
        out[i] = lm_round_bf16(float(q) * float(meta[i / 32 * 2]) + float(meta[i / 32 * 2 + 1]));
    } else if constexpr (Bits == 8) {
        out[i] = lm_round_bf16(float(reinterpret_cast<const int8_t *>(codes)[i]) * float(meta[i / 32]));
    } else {
        out[i] = bf(reinterpret_cast<const uint16_t *>(codes), i);
    }
}

template<bool Max = false>
__device__ inline float reduce(float v) {
    __shared__ float lanes[4];
    int i = threadIdx.x;
    for (int d = 32; d; d /= 2) {
        float other = __shfl_down(v, d, 64);
        v = Max ? fmaxf(v, other) : v + other;
    }
    if (!(i % 64)) lanes[i / 64] = v;
    __syncthreads();
    float r = Max ? fmaxf(fmaxf(lanes[0], lanes[1]), fmaxf(lanes[2], lanes[3]))
                  : lanes[0] + lanes[1] + lanes[2] + lanes[3];
    __syncthreads();
    return r;
}

__global__ void norm(const float *src, const uint16_t *w, const uint16_t *bias, float *dst) {
    int start = blockIdx.x * D;
    float sum = 0, var = 0;
    for (int i = threadIdx.x; i < D; i += 256) sum += src[start + i];
    float mean = reduce(sum) / D;
    for (int i = threadIdx.x; i < D; i += 256) {
        float diff = src[start + i] - mean;
        var += diff * diff;
    }
    float inv = rsqrtf(reduce(var) / D + 1e-5f);
    for (int i = threadIdx.x; i < D; i += 256)
        dst[start + i] = (src[start + i] - mean) * inv * bf(w, i) + bf(bias, i);
}

__global__ void bias_act(float *y, const uint16_t *bias, int width, bool gelu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = y[i] + (bias ? bf(bias, i % width) : 0.f);
    y[i] = gelu ? .5f * v * (1.f + erff(v * .7071067811865475f)) : v;
}

// Meta stores each head in rotate_half order. Pair channels j and j+48.
__global__ void rope(float *q, float *k, const int *order, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = i % 48, t = i / (D / 2), off = i / 48 * K + j;
    float pos = 1 + (j < 24 ? order[t] % width : order[t] / width);
    float s, c;
    sincosf(pos * powf(10000.f, -float(j % 24) / 24.f), &s, &c);
    for (int b = 0; b < 2; ++b) {
        float *p = (b ? k : q) + off;
        float a = p[0], z = p[48];
        p[0] = a * c - z * s;
        p[48] = a * s + z * c;
    }
}

__global__ void softmax(float *scores, int N) {
    float *p = scores + blockIdx.x * N;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < N; i += 256) {
        float v = p[i];
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = reduce<true>(mx);
    float sum = 0;
    for (int i = threadIdx.x; i < N; i += 256) {
        float v = p[i];
        p[i] = (isfinite(mx) && isfinite(v)) ? expf(v - mx) : 0.f;
        sum += p[i];
    }
    float total = reduce(sum);
    float inv = (total > 0.f && isfinite(total)) ? (1.f / total) : 0.f;
    for (int i = threadIdx.x; i < N; i += 256) p[i] *= inv;
}

__global__ void merge(const float *src, float *out, const int *inverse, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / (4 * D);
    int patch = (t / cols * 2 + (i / 2) % 2) * (2*cols) + (t % cols * 2 + i % 2);
    out[i] = src[inverse[patch] * D + (i / 4) % D];
}

__global__ void inject(const float *src, float *out) {
    int start = blockIdx.x * L;
    float sq = 0;
    for (int i = threadIdx.x; i < L; i += 256) {
        float v = src[start + i];
        sq += v * v;
    }
    float inv = rsqrtf(reduce(sq) / L + 1e-5f);
    for (int i = threadIdx.x; i < L; i += 256) out[start + i] = src[start + i] * inv;
}

inline void blas(rocblas_status s) {
    if (s != rocblas_status_success)
        throw std::runtime_error("vision rocBLAS status " + std::to_string(int(s)));
}

class Encoder {
    Container file;
    // Keep the first four four-layer attention cycles at reference precision.
    static constexpr int first_a8 = 16;
    bool a8, adaptive;
    Buffer weights, scratch, images, rgb;
    size_t weights_bytes = 0, scratch_bytes = 0, images_bytes = 0, mapping_bytes = 0, rgb_bytes = 0;
    rocblas_handle handle{};
    hipStream_t stream;
    struct Span { int start, count, offset; };
    std::vector<Span> spans;
    Buffer mapping;
    int reserved = 0, image_capacity = 0;

    static void allocate_buf(Buffer &b, size_t &bytes, size_t n) {
        bytes = 0;
        b.allocate(n);
        bytes = n;
    }
    static void release_buf(Buffer &b, size_t &bytes) {
        if (b.ptr) { (void)hipFree(b.ptr); b.ptr = nullptr; }
        bytes = 0;
    }

    void reserve(int tokens, int total) {
        if (total > image_capacity) {
            image_capacity = 0;
            allocate_buf(images, images_bytes, size_t(total) * L * sizeof(float));
            image_capacity = total;
        }
        if (tokens <= reserved) return;
        reserved = 0;
        size_t n = size_t(tokens) * 4;
        size_t wide = std::max<size_t>(score_capacity, n * 8960);
        size_t work = std::max<size_t>(size_t(L) * 4096, n * 8960 * 5 / 16);
        allocate_buf(scratch, scratch_bytes, sizeof(float) * (5 * n * D + wide + work));
        allocate_buf(mapping, mapping_bytes, 2 * n * sizeof(int));
        allocate_buf(rgb, rgb_bytes, size_t(tokens) * token_bytes);
        reserved = tokens;
    }

    void attention(const float *q, const float *k, const float *v, float *dst,
                   float *scores, int n) {
        float scale = 1.f / std::sqrt(float(K)), zero = 0, one = 1;
        if (adaptive && n > 1024) {
            flash<D,K><<<dim3((n+31)/32,H),256,0,stream>>>(q,k,v,dst,n,scale);
            return;
        }
        // The fixed schedule retains the reference reduction over all keys.
        int tile = std::min(n, score_capacity / (H*n));
        for (int off=0; off<n; off+=tile) {
            int m = std::min(tile,n-off);
            blas(rocblas_sgemm_strided_batched(handle,rocblas_operation_transpose,rocblas_operation_none,
                 n,m,K,&scale,k,D,K,q+off*D,D,K,&zero,scores,n,n*m,H));
            softmax<<<H*m,256,0,stream>>>(scores,n);
            blas(rocblas_sgemm_strided_batched(handle,rocblas_operation_none,rocblas_operation_none,
                 K,m,n,&one,v,D,K,scores,n,n*m,&zero,dst+off*D,D,K,H));
        }
    }

    const uint8_t *get(const std::string &name, uint8_t dtype,
                       std::initializer_list<uint64_t> shape) const {
        return weights.as<uint8_t>() + file.require(name, dtype, shape).offset;
    }
    const uint16_t *vec(const std::string &name, unsigned n) const {
        return reinterpret_cast<const uint16_t *>(get(name, DtypeBF16, {n}));
    }
    void encode(Frame frame, float *result) {
        const int M = frame.tokens(), N = M*4, A = N*D;
        const int width = frame.cols*2, height = frame.rows*2;
        std::vector<int> indices(2*N), ends;
        int index = 0;
        for (int y=0; y<height; y+=32)
            for (int x0=0; x0<width; x0+=32) {
                for (int r=y; r<std::min(height,y+32); ++r)
                    for (int c=x0; c<std::min(width,x0+32); ++c) {
                        int id = r*width+c;
                        indices[index] = id;
                        indices[N+id] = index++;
                    }
                ends.push_back(index);
            }
        auto order = mapping.as<int>();
        HIP(hipMemcpyAsync(order,indices.data(),indices.size()*sizeof(int),hipMemcpyHostToDevice,stream));
        float *x = scratch.as<float>(), *tmp = x + A, *q = tmp + A, *k = q + A, *v = k + A;
        float *wide = v + A, *w = wide + std::max(score_capacity,N*8960);
        auto ln = [&](const std::string &name, float *dst) {
            norm<<<N,256,0,stream>>>(x, vec(name+".weight",D), vec(name+".bias",D), dst);
        };
        bool fused = false;
        auto linear = [&](const std::string &name, int bits, unsigned rows, unsigned in,
                          unsigned out, float *src, float *dst, bool residual=false, bool gelu=false) {
            unsigned blocks = in * out / 256;
            if (bits == 16) {
                auto data = get(name+".weight", DtypeBF16, {out,in});
                unpack<16><<<blocks,256,0,stream>>>(data, nullptr, w);
            } else {
                auto data = get(name+".codes", DtypeU8, {out,in/32,unsigned(bits*4)});
                auto meta = reinterpret_cast<const __half *>(get(name+".meta", DtypeF16,
                                                                 {out,in/32,8u/unsigned(bits)}));
                if (fused) {
                    // Reuse the FP32 unpack scratch. Q/K/V share the same input.
                    auto codes = reinterpret_cast<unsigned *>(w);
                    auto params = reinterpret_cast<float2 *>(codes + rows * in / 4);
                    if (!name.ends_with("attn.k_proj") && !name.ends_with("attn.v_proj"))
                        quantize32<<<rows*in/1024,256,0,stream>>>(
                            reinterpret_cast<float4 *>(src), codes, params, rows, in/32);
                    auto packed = reinterpret_cast<const unsigned *>(data);
                    dim3 grid(out/64,(rows+63)/64);
                    if (bits == 4)
                        gemm_a8<4><<<grid,256,0,stream>>>(codes,params,packed,meta,rows,out,in/32,dst,residual);
                    else
                        gemm_a8<8><<<grid,256,0,stream>>>(codes,params,packed,meta,rows,out,in/32,dst,residual);
                    bias_act<<<rows*out/256,256,0,stream>>>(dst,vec(name+".bias",out),out,gelu);
                    return;
                }
                if (bits == 4) unpack<4><<<blocks,256,0,stream>>>(data,meta,w);
                else unpack<8><<<blocks,256,0,stream>>>(data,meta,w);
            }
            float one = 1, beta = residual ? 1 : 0;
            blas(rocblas_sgemm(handle,rocblas_operation_transpose,rocblas_operation_none,
                               out,rows,in,&one,w,in,src,in,&beta,dst,out));
            if (bits != 16 || gelu) {
                auto b = bits == 16 ? nullptr : vec(name+".bias",out);
                bias_act<<<rows*out/256,256,0,stream>>>(dst,b,out,gelu);
            }
        };
        const std::string base = "model.vision_tower.";
        HIP(hipMemcpyAsync(rgb.ptr,frame.data,M*token_bytes,hipMemcpyHostToDevice,stream));
        patchify<<<N,256,0,stream>>>(rgb.as<uint8_t>(),tmp,order,width);
        linear(base+"patch_embedder.patch_embedding",16,N,1176,D,tmp,x);
        auto pos = get(base+"patch_embedder.position_embedding_table.weight",DtypeBF16,{1024,D});
        add_position<<<N,256,0,stream>>>(x,reinterpret_cast<const uint16_t *>(pos),order,width,height);
        ln(base+"ln_pre",x);
        LayerTrace timing(stream, "vision", 0, N, 50);
        for (int layer = 0; layer < 50; ++layer) {
            fused = a8 && layer >= first_a8;
            auto p = base+"layers."+std::to_string(layer)+".";
            ln(p+"norm1",tmp);
            linear(p+"attn.q_proj",4,N,D,D,tmp,q);
            linear(p+"attn.k_proj",4,N,D,D,tmp,k);
            linear(p+"attn.v_proj",8,N,D,D,tmp,v);
            rope<<<A/512,256,0,stream>>>(q,k,order,width);
            if ((layer+1)%4 == 0 || layer == 49) {
                attention(q,k,v,tmp,wide,N);
            } else {
                int first = 0;
                for (int end : ends) {
                    int off = first*D;
                    attention(q+off,k+off,v+off,tmp+off,wide,end-first);
                    first = end;
                }
            }
            linear(p+"attn.proj",4,N,D,D,tmp,x,true);
            ln(p+"norm2",tmp);
            linear(p+"mlp.fc1",4,N,D,8960,tmp,wide,false,true);
            linear(p+"mlp.fc2",8,N,8960,D,wide,x,true);
            timing.completed(layer);
        }
        timing.finish();
        ln(base+"ln_post",tmp);
        merge<<<A/256,256,0,stream>>>(tmp,x,order+N,frame.cols);
        linear("model.vision_adapter.fc1",16,M,D*4,4096,x,tmp,false,true);
        linear("model.vision_adapter.fc2",16,M,4096,4096,tmp,x,false,true);
        linear("model.vision_projection",16,M,4096,L,x,result);
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(stream)); // retain the host permutation through upload
    }

public:
    Encoder(const std::string &path, hipStream_t s, bool use_a8 = false, bool use_adaptive = false)
        : file(Container::open(path)), a8(use_a8), adaptive(use_adaptive), stream(s) {
        if (file.tensor_count() != 1109) throw std::runtime_error("invalid vision section count");
        const auto &end = *std::max_element(file.entries().begin(), file.entries().end(),
            [](const auto &a, const auto &b){return a.offset < b.offset;});
        // Preserve container file offset layout so get() indexes
        // directly by entry.offset.
        allocate_buf(weights, weights_bytes, end.offset + end.nbytes);
        std::vector<uint8_t> host;
        for (const auto &entry : file.entries()) {
            host.resize(entry.nbytes);
            file.read_tensor(entry,host.data());
            HIP(hipMemcpy(weights.as<uint8_t>()+entry.offset,host.data(),entry.nbytes,hipMemcpyHostToDevice));
        }
        reserve(1,1);
        if (a8) {
            // Require the exact group layout before dispatching a bounds-free tile.
            auto transpose = [&]<int Bytes>(const TensorEntry &entry, int rows, int groups) {
                auto src = weights.as<uint8_t>() + entry.offset;
                auto buf = scratch.as<uint8_t>();
                group_major<Bytes><<<rows*groups/256,256,0,stream>>>(src,buf,rows,groups);
                HIP(hipMemcpyAsync(src,buf,entry.nbytes,hipMemcpyDeviceToDevice,stream));
            };
            for (int layer = first_a8; layer < 50; ++layer) {
                auto prefix = "model.vision_tower.layers." + std::to_string(layer) + ".";
                auto pack = [&]<int Bits>(const char *suffix, unsigned rows, unsigned in) {
                    auto name = prefix + suffix;
                    unsigned groups = in / 32;
                    const auto &c = file.require(name+".codes", DtypeU8, {rows,groups,Bits*4});
                    const auto &m = file.require(name+".meta", DtypeF16, {rows,groups,8/Bits});
                    transpose.template operator()<Bits*4>(c, rows, groups);
                    transpose.template operator()<16/Bits>(m, rows, groups);
                };
                pack.template operator()<4>("attn.q_proj", D, D);
                pack.template operator()<4>("attn.k_proj", D, D);
                pack.template operator()<8>("attn.v_proj", D, D);
                pack.template operator()<4>("attn.proj", D, D);
                pack.template operator()<4>("mlp.fc1", 8960, D);
                pack.template operator()<8>("mlp.fc2", D, 8960);
            }
            HIP(hipStreamSynchronize(stream));
        }

        blas(rocblas_create_handle(&handle));
        try {
            blas(rocblas_set_stream(handle, stream));
        } catch (...) {
            rocblas_destroy_handle(handle);
            handle = nullptr;
            throw;
        }
    }
    ~Encoder() { if (handle) rocblas_destroy_handle(handle); }
    size_t vram_bytes() const { return weights_bytes + scratch_bytes + images_bytes + mapping_bytes + rgb_bytes; }
    void clear() {
        spans.clear();
        if (scratch.ptr || images.ptr || mapping.ptr || rgb.ptr) {
            (void)hipStreamSynchronize(stream);
            release_buf(scratch, scratch_bytes);
            release_buf(images, images_bytes);
            release_buf(mapping, mapping_bytes);
            release_buf(rgb, rgb_bytes);
            reserved = 0;
            image_capacity = 0;
        }
    }
    void prepare(std::span<const int> ids, const std::vector<uint8_t> &data) {
        spans.clear();
        auto inputs = frames(data);
        int total = 0, largest = 0;
        std::vector<Span> next_spans;
        for (int i=0; i<int(ids.size()); ++i) {
            if (ids[i]!=200092) continue;
            if (next_spans.size() == inputs.size()) throw std::invalid_argument("missing image");
            int count = inputs[next_spans.size()].tokens();
            if (!i || i+count>=int(ids.size()) || ids[i-1]!=200080 || ids[i+count]!=200081 ||
                !std::all_of(ids.begin()+i, ids.begin()+i+count, [](int id){return id==200092;}))
                throw std::invalid_argument("invalid image span");
            next_spans.push_back({i,count,total});
            total += count;
            largest = std::max(largest,count);
            i+=count-1;
        }
        if (!total || next_spans.size()!=inputs.size()) throw std::invalid_argument("vision payload mismatch");
        reserve(largest,total);
        spans = std::move(next_spans);
        for (size_t i=0; i<inputs.size(); ++i) {
            encode(inputs[i],images.as<float>()+spans[i].offset*L);
        }
    }
    void apply(int pos, int count, float *x) {
        for (auto span : spans) {
            int a=std::max(pos,span.start), b=std::min(pos+count,span.start+span.count);
            if (a<b) inject<<<b-a,256,0,stream>>>(images.as<float>()+(span.offset+a-span.start)*L,x+(a-pos)*L);
        }
    }
};
} // namespace muse::vision

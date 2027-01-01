// The one-token step of the second-pass decoder (nonstream/network.py) on an NVIDIA GPU.
// It reads the 4-bit weights as they are, so each token moves 0.8 GB of memory, not 3.2 GB in half precision.
// Activations are 32-bit float, as in linux/network.cpp. network.py does the encoder and the first step.
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#ifndef RUN
#define RUN(kernel, blocks, size, ...) kernel<<<blocks, size>>>(__VA_ARGS__)
#endif
namespace {
constexpr int kDec = 1536, kFF = 8960, kLayers = 29, kCap = 4096, kVocab = 155136, kEnd = 2;
struct Linear {
    const uint32_t* w; // [out][in / 8], the first input in the lowest four bits
    const float *scale, *bias;
    int in, out;
};
struct Layer {
    const float *ln1, *qn, *kn, *ln2;
    Linear qkv, o, up, down;
};

__device__ float sum8(uint32_t v, const float4& a, const float4& b) {
    auto c = [v](int k) { return float(int(v >> (4 * k) & 15) - 8); };
    return c(0) * a.x + c(1) * a.y + c(2) * a.z + c(3) * a.w + c(4) * b.x + c(5) * b.y + c(6) * b.z + c(7) * b.w;
}
// y = weights x + bias, and the residual if there is one. A warp of 32 threads reads one output, 128 bytes at a time.
__global__ void product(const uint32_t* w, const float* scale, const float* bias, const float4* x,
                        const float* residual, float* y, int words) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    w += size_t(row) * words;
    float s = 0;
    for (int i = lane; i < words; i += 64) {
        const bool more = i + 32 < words;
        const uint32_t a = w[i], b = more ? w[i + 32] : 0; // Two reads under way at the same time.
        s += sum8(a, x[2 * i], x[2 * i + 1]);
        if (more) s += sum8(b, x[2 * i + 64], x[2 * i + 65]);
    }
    for (int d = 16; d; d /= 2) s += __shfl_down_sync(~0u, s, d);
    if (!lane) y[row] = s * scale[row] + bias[row] + (residual ? residual[row] : 0.f);
}
// One block of 256 threads.
__global__ void rms(const float* x, const float* w, float* y, int n) {
    __shared__ float part[256];
    const int t = threadIdx.x;
    float s = 0;
    for (int i = t; i < n; i += 256) s += x[i] * x[i];
    part[t] = s;
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d) part[t] += part[t + d];
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / n + 1e-6f);
    for (int i = t; i < n; i += 256) y[i] = x[i] * r * w[i];
}
__device__ float rotated(const float* z, int t, const float* c, const float* s) {
    return t < 64 ? z[t] * c[t] - z[t + 64] * s[t] : z[t] * c[t - 64] + z[t - 64] * s[t - 64];
}
// Keeps the key and the value of this token. One block of 128 threads for each of the two groups.
__global__ void keep(const float* z, const float* kn, const float* c, const float* s, float* K, float* V, int at) {
    __shared__ float part[128], k[128];
    const int t = threadIdx.x, g = blockIdx.x;
    const float a = z[kDec + g * 128 + t];
    part[t] = a * a;
    for (int d = 64; d; d /= 2) {
        __syncthreads();
        if (t < d) part[t] += part[t + d];
    }
    __syncthreads();
    k[t] = a * rsqrtf(part[0] / 128 + 1e-6f) * kn[t];
    __syncthreads();
    K[(size_t(g) * kCap + at) * 128 + t] = rotated(k, t, c, s);
    V[(size_t(g) * kCap + at) * 128 + t] = z[kDec + 256 + g * 128 + t];
}
// One block of 1024 threads for each of the 12 heads. A warp takes every 32nd position.
__global__ void attend(const float* z, const float* qn, const float* c, const float* s, const float4* K,
                       const float4* V, float4* y, int count) {
    __shared__ float part[1024], q0[128], score[kCap];
    __shared__ float4 q[32], sums[32][32];
    const int t = threadIdx.x, lane = t % 32, w = t / 32, h = blockIdx.x;
    const size_t base = size_t(h / 6) * kCap;
    const float a = t < 128 ? z[h * 128 + t] : 0;
    if (t < 128) part[t] = a * a;
    for (int d = 64; d; d /= 2) {
        __syncthreads();
        if (t < d) part[t] += part[t + d];
    }
    __syncthreads();
    if (t < 128) q0[t] = a * rsqrtf(part[0] / 128 + 1e-6f) * qn[t];
    __syncthreads();
    if (t < 128) reinterpret_cast<float*>(q)[t] = rotated(q0, t, c, s);
    __syncthreads();
    const float4 p = q[lane];
    float top = -INFINITY;
    for (int j = w; j < count; j += 32) {
        const float4 k = K[(base + j) * 32 + lane];
        float v = p.x * k.x + p.y * k.y + p.z * k.z + p.w * k.w;
        for (int d = 16; d; d /= 2) v += __shfl_down_sync(~0u, v, d);
        v *= .08838834764831845f; // 1 / sqrt(128)
        if (!lane) score[j] = v;
        top = fmaxf(top, v);
    }
    if (!lane) part[w] = top;
    for (int d = 16; d; d /= 2) {
        __syncthreads();
        if (t < d) part[t] = fmaxf(part[t], part[t + d]);
    }
    __syncthreads();
    top = part[0];
    __syncthreads();
    float total = 0;
    for (int j = t; j < count; j += 1024) total += score[j] = expf(score[j] - top);
    part[t] = total;
    for (int d = 512; d; d /= 2) {
        __syncthreads();
        if (t < d) part[t] += part[t + d];
    }
    __syncthreads();
    float4 o{0, 0, 0, 0};
    auto add = [&o](const float4& v, float f) {
        o.x += v.x * f;
        o.y += v.y * f;
        o.z += v.z * f;
        o.w += v.w * f;
    };
    for (int j = w; j < count; j += 32) add(V[(base + j) * 32 + lane], score[j]);
    sums[w][lane] = o;
    __syncthreads();
    if (w) return;
    o = {0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) add(sums[i][lane], 1 / part[0]);
    y[h * 32 + lane] = o;
}
__global__ void gate(const float* u, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = u[i] / (1 + expf(-u[i])) * u[kFF + i];
}
// The embedding of the token that the last step left on the GPU.
__global__ void embed(const uint32_t* w, const float* scale, const int* token, float* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = *token;
    x[i] = float(int(w[size_t(r) * (kDec / 8) + i / 8] >> (4 * (i % 8)) & 15) - 8) * scale[r];
}
// The best token, the first one of equals. One block of 1024 threads.
__global__ void best(const float* scores, int* token, int* host) {
    __shared__ float top[1024];
    __shared__ int which[1024];
    const int t = threadIdx.x;
    float v = scores[t];
    int k = t;
    for (int i = t + 1024; i < kVocab; i += 1024)
        if (scores[i] > v) v = scores[k = i];
    top[t] = v;
    which[t] = k;
    for (int d = 512; d; d /= 2) {
        __syncthreads();
        if (t < d && (top[t + d] > top[t] || (top[t + d] == top[t] && which[t + d] < which[t]))) {
            top[t] = top[t + d];
            which[t] = which[t + d];
        }
    }
    __syncthreads();
    if (!t) *token = *host = which[0];
}

struct Decoder {
    Layer layers[kLayers];
    Linear logit;
    const float *final, *cos, *sin;
    float *K, *V; // [layer][group][position][128]
    float *x, *y, *z, *up, *scores;
    int *token, *host;
    cudaEvent_t done[2];
};
void run(const Linear& l, const float* x, float* y, const float* residual = nullptr) {
    RUN(product, l.out / 8, 256, l.w, l.scale, l.bias, reinterpret_cast<const float4*>(x), residual, y, l.in / 8);
}
void head(Decoder& d, const float* x, int n) {
    RUN(rms, 1, 256, x, d.final, d.y, kDec);
    run(d.logit, d.y, d.scores);
    RUN(best, 1, 1024, d.scores, d.token, d.host + n);
    cudaEventRecord(d.done[n % 2]);
}
void step(Decoder& d, int at, int n) {
    RUN(embed, kDec / 256, 256, d.logit.w, d.logit.scale, d.token, d.x);
    const float *c = d.cos + size_t(at) * 64, *s = d.sin + size_t(at) * 64;
    for (int i = 0; i < kLayers; ++i) {
        const auto& l = d.layers[i];
        float *K = d.K + size_t(i) * 2 * kCap * 128, *V = d.V + size_t(i) * 2 * kCap * 128;
        RUN(rms, 1, 256, d.x, l.ln1, d.y, kDec);
        run(l.qkv, d.y, d.z);
        RUN(keep, 2, 128, d.z, l.kn, c, s, K, V, at);
        RUN(attend, 12, 1024, d.z, l.qn, c, s, reinterpret_cast<const float4*>(K), reinterpret_cast<const float4*>(V),
            reinterpret_cast<float4*>(d.y), at + 1);
        run(l.o, d.y, d.x, d.x);
        RUN(rms, 1, 256, d.x, l.ln2, d.y, kDec);
        run(l.up, d.y, d.up);
        RUN(gate, kFF / 256, 256, d.up, d.up);
        run(l.down, d.up, d.x, d.x);
    }
    head(d, d.x, n);
}
template <class T> T* room(size_t n) {
    void* p = nullptr;
    return cudaMalloc(&p, n * sizeof(T)) ? nullptr : static_cast<T*>(p);
}
} // namespace
extern "C" {
// pointers: for each layer ln1 qn kn ln2 and (weights scale bias) of qkv o up down, then final, the logit
// weights scale bias, cos, sin, keys and values. All of them are on the GPU and stay there.
void* decoder_new(const void* const* p) {
    auto* d = new Decoder{};
    auto f = [&] { return static_cast<const float*>(*p++); };
    auto linear = [&](int in, int out) {
        Linear l{static_cast<const uint32_t*>(p[0]), static_cast<const float*>(p[1]), static_cast<const float*>(p[2]), in, out};
        p += 3;
        return l;
    };
    for (auto& l : d->layers) {
        l.ln1 = f(), l.qn = f(), l.kn = f(), l.ln2 = f();
        l.qkv = linear(kDec, 2048), l.o = linear(kDec, kDec), l.up = linear(kDec, 2 * kFF), l.down = linear(kFF, kDec);
    }
    d->final = f();
    d->logit = linear(kDec, kVocab);
    d->cos = f(), d->sin = f();
    d->K = const_cast<float*>(f()), d->V = const_cast<float*>(f());
    d->x = room<float>(kDec), d->y = room<float>(kDec), d->z = room<float>(2048);
    d->up = room<float>(2 * kFF), d->scores = room<float>(kVocab), d->token = room<int>(1);
    void* h = nullptr;
    if (cudaHostAlloc(&h, 4 * kCap, cudaHostAllocMapped) || !d->token || !d->scores) return nullptr;
    d->host = static_cast<int*>(h);
    for (auto& e : d->done)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming)) return nullptr;
    return d;
}
// Goes on from `last`, the output of the last layer for the last known position, at - 1. Returns the number of
// tokens before the end token, -1 if there is none within the limit, or -2 after a CUDA error.
// first: milliseconds until the first token was known.
int decoder_run(void* p, const float* last, int at, int limit, int* out, double* first) {
    auto& d = *static_cast<Decoder*>(p);
    const auto began = std::chrono::steady_clock::now();
    if (at + limit >= kCap) return -1;
    head(d, last, 0);
    for (int n = 0;; ++n) {
        if (n < limit) step(d, at + n, n + 1); // Under way before the answer to the last step is here.
        auto e = cudaEventSynchronize(d.done[n % 2]);
        if (!e) e = cudaGetLastError();
        if (e) {
            std::fprintf(stderr, "decoder.cu: %s\n", cudaGetErrorString(e));
            return -2;
        }
        const int token = d.host[n];
        if (!n) *first = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        if (token == kEnd) return n;
        if (n == limit) return -1;
        out[n] = token;
    }
}
}

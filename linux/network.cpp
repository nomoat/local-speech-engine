// The second-pass network of nonstream/network.py for x86-64 with AVX-512, or with AVX2 and FMA.
// Same 4-bit weights. Activations stay in 32-bit float (MLX uses 16-bit).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <memory>
#include <string>
#include <time.h>
#include <vector>
using std::vector;
namespace {
int threads = 8;
double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
struct Free {
    void operator()(void* p) const { free(p); }
};

// w[output / 16][input / 8][16]: eight codes of one output in each lane.
struct Linear {
    int in, out;
    std::unique_ptr<uint32_t, Free> w;
    vector<float> scale, bias;
    Linear(int i, int o, const uint16_t* tiles, const float* s, const float* b)
        : in(i), out(o), scale(s, s + o), bias(b, b + o) {
        w.reset(static_cast<uint32_t*>(aligned_alloc(64, size_t(in) * out / 2)));
#pragma omp parallel for num_threads(threads)
        for (int t = 0; t < out / 16; ++t)
            for (int c = 0; c < in / 8; ++c)
                for (int l = 0; l < 16; ++l) {
                    // tiles[output / 4][input / 4][output % 4], the first input in the high nibble of each byte.
                    const uint16_t* p = tiles + (size_t(t) * 4 + l / 4) * in;
                    uint32_t v = p[2 * c * 4 + l % 4] | uint32_t(p[(2 * c + 1) * 4 + l % 4]) << 16;
                    w.get()[(size_t(t) * (in / 8) + c) * 16 + l] = (v >> 4 & 0x0f0f0f0f) | (v & 0x0f0f0f0f) << 4;
                }
    }
    void row(int o, float* y) const {
        for (int i = 0; i < in; ++i)
            y[i] =
                (int(w.get()[(size_t(o / 16) * (in / 8) + i / 8) * 16 + o % 16] >> (4 * (i % 8)) & 15) - 8) * scale[o];
    }
#if defined(__AVX512F__)
    template <int R> void tile(int t, const float* x, float* y) const {
        const auto codes = _mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
        const uint32_t* p = w.get() + size_t(t) * (in / 8) * 16;
        constexpr int A = R == 1 ? 4 : R == 2 ? 2 : 1; // Independent sums, for the latency of FMA.
        __m512 s[R][A];
        for (auto& a : s)
            for (auto& v : a) v = _mm512_setzero_ps();
        for (int i = 0; i < in; i += 8, p += 16) {
            auto v = _mm512_load_si512(p);
            if (R == 1) _mm_prefetch(reinterpret_cast<const char*>(p + 256), _MM_HINT_T0);
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const auto f = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4 * k), codes);
#pragma GCC unroll 8
                for (int r = 0; r < R; ++r)
                    s[r][k % A] = _mm512_fmadd_ps(f, _mm512_set1_ps(x[size_t(r) * in + i + k]), s[r][k % A]);
            }
        }
        for (int r = 0; r < R; ++r) {
            auto v = s[r][0];
            for (int a = 1; a < A; ++a) v = _mm512_add_ps(v, s[r][a]);
            _mm512_storeu_ps(y + size_t(r) * out + t * 16,
                             _mm512_fmadd_ps(v, _mm512_loadu_ps(&scale[t * 16]), _mm512_loadu_ps(&bias[t * 16])));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    // The same operations on half as many lanes.
    template <int R> void tile(int t, const float* x, float* y) const {
        constexpr int A = R == 1 ? 4 : R == 2 ? 2 : 1;
        constexpr int H = R == 8 ? 1 : 2; // Eight rows leave registers for half a tile at a time.
        // With the top bit flipped, a code at the top of a lane is the coefficient times 2^28, as a signed integer.
        const auto flip = _mm256_set1_epi32(int(0x88888888u)), top = _mm256_set1_epi32(int(0xf0000000u));
        const auto unit = _mm256_set1_ps(0x1p-28f);
        for (int first = 0; first < 2; first += H) {
            const uint32_t* p = w.get() + size_t(t) * (in / 8) * 16 + first * 8;
            __m256 s[R][A][H];
            for (auto& a : s)
                for (auto& b : a)
                    for (auto& v : b) v = _mm256_setzero_ps();
            for (int i = 0; i < in; i += 8, p += 16) {
                __m256i v[H];
                for (int h = 0; h < H; ++h)
                    v[h] = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + h * 8)), flip);
                if (R == 1) _mm_prefetch(reinterpret_cast<const char*>(p + 256), _MM_HINT_T0);
#pragma GCC unroll 8
                for (int k = 0; k < 8; ++k) {
                    __m256 f[H];
#pragma GCC unroll 2
                    for (int h = 0; h < H; ++h)
                        f[h] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_slli_epi32(v[h], 28 - 4 * k), top));
#pragma GCC unroll 8
                    for (int r = 0; r < R; ++r) {
                        const auto a = _mm256_set1_ps(x[size_t(r) * in + i + k]);
#pragma GCC unroll 2
                        for (int h = 0; h < H; ++h) s[r][k % A][h] = _mm256_fmadd_ps(f[h], a, s[r][k % A][h]);
                    }
                }
            }
            for (int r = 0; r < R; ++r)
                for (int h = 0; h < H; ++h) {
                    const int o = t * 16 + (first + h) * 8;
                    auto v = s[r][0][h];
                    for (int a = 1; a < A; ++a) v = _mm256_add_ps(v, s[r][a][h]);
                    _mm256_storeu_ps(
                        y + size_t(r) * out + o,
                        _mm256_fmadd_ps(v, _mm256_mul_ps(_mm256_loadu_ps(&scale[o]), unit), _mm256_loadu_ps(&bias[o])));
                }
        }
    }
#else
#error "The network needs AVX-512, or AVX2 with FMA."
#endif
    void operator()(const float* x, int rows, float* y) const {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int t = 0; t < out / 16; ++t) {
            int r = 0;
            auto at = [&] { return x + size_t(r) * in; };
            auto to = [&] { return y + size_t(r) * out; };
            for (; r + 8 <= rows; r += 8) tile<8>(t, at(), to());
            if (r + 4 <= rows) {
                tile<4>(t, at(), to());
                r += 4;
            }
            if (r + 2 <= rows) {
                tile<2>(t, at(), to());
                r += 2;
            }
            if (r < rows) tile<1>(t, at(), to());
        }
    }
    vector<float> operator()(const vector<float>& x) const {
        vector<float> y(x.size() / in * out);
        (*this)(x.data(), int(x.size() / in), y.data());
        return y;
    }
};
constexpr int kEnc = 1024, kDec = 1536, kEncLayers = 24, kDecLayers = 29, kFF = 8960,
              kCap = 4096; // Positions: 1,024 characters of hints, 18.5 s of audio and the answer.

template <class F> void rowsOf(int n, F f) {
#pragma omp parallel for schedule(static) num_threads(threads) if (n >= 8)
    for (int i = 0; i < n; ++i) f(i);
}
void gelu(vector<float>& x) {
    float* p = x.data();
    rowsOf(int(x.size() / 1024), [=](int b) {
        float* q = p + size_t(b) * 1024;
        for (int i = 0; i < 1024; ++i) {
            float a = q[i];
            q[i] = a * .5f * (1 + std::tanh(.79788456f * (a + .044715f * a * a * a)));
        }
    });
}
void softmax(float* s, int n) {
    float m = s[0];
    for (int i = 1; i < n; ++i) m = std::max(m, s[i]);
    float t = 0;
    for (int i = 0; i < n; ++i) {
        s[i] = std::exp(s[i] - m);
        t += s[i];
    }
    t = 1 / t;
    for (int i = 0; i < n; ++i) s[i] *= t;
}
void rotate(float* z, const float* c, const float* s) {
    for (int i = 0; i < 64; ++i) {
        float a = z[i], b = z[i + 64];
        z[i] = a * c[i] - b * s[i];
        z[i + 64] = b * c[i] + a * s[i];
    }
}
float dot(const float* a, const float* b) {
    float s = 0;
    for (int i = 0; i < 128; ++i) s += a[i] * b[i];
    return s;
}

struct Net {
    std::map<std::string, std::unique_ptr<Linear>> linear;
    std::map<std::string, vector<float>> array;
    vector<float> keys, values;
    vector<int> prefix;
    double times[4]{};
    int counts[3]{};
    const Linear& L(const std::string& k) const { return *linear.at(k); }
    const float* A(const std::string& k) const { return array.at(k).data(); }

    vector<float> norm(const std::string& key, const vector<float>& x) const {
        const float *w = A(key + ".weight"), *b = A(key + ".bias"), *in = x.data();
        vector<float> y(x.size());
        float* out = y.data();
        rowsOf(int(x.size() / kEnc), [=](int r) {
            const float* a = in + size_t(r) * kEnc;
            float* o = out + size_t(r) * kEnc;
            float m = 0, v = 0;
            for (int i = 0; i < kEnc; ++i) m += a[i];
            m /= kEnc;
            for (int i = 0; i < kEnc; ++i) v += (a[i] - m) * (a[i] - m);
            v = 1 / std::sqrt(v / kEnc + 1e-5f);
            for (int i = 0; i < kEnc; ++i) o[i] = (a[i] - m) * v * w[i] + b[i];
        });
        return y;
    }
    static void rms(const float* w, const float* a, float* o, int n) {
        float v = 0;
        for (int i = 0; i < n; ++i) v += a[i] * a[i];
        v = 1 / std::sqrt(v / n + 1e-6f);
        for (int i = 0; i < n; ++i) o[i] = a[i] * v * w[i];
    }
    vector<float> rms(const std::string& key, const vector<float>& x) const {
        const float *w = A(key + ".weight"), *in = x.data();
        vector<float> y(x.size());
        float* out = y.data();
        rowsOf(int(x.size() / kDec), [=](int r) { rms(w, in + size_t(r) * kDec, out + size_t(r) * kDec, kDec); });
        return y;
    }
    static void add(vector<float>& x, const vector<float>& y) {
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    }

    vector<float> conv(const std::string& key, const vector<float>& x, int& h, int& w, int in) const {
        const int H = (h + 1) / 2, W = (w + 1) / 2, h0 = h, w0 = w;
        const float *k = A(key + ".weight"), *b = A(key + ".bias"), *px = x.data();
        vector<float> y(size_t(H) * W * 256);
        float* py = y.data();
        rowsOf(H, [=](int r) {
            for (int c = 0; c < W; ++c)
                for (int o = 0; o < 256; ++o) {
                    float s = b[o];
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j) {
                            int rr = 2 * r + i - 1, cc = 2 * c + j - 1;
                            if (rr < 0 || rr >= h0 || cc < 0 || cc >= w0) continue;
                            const float *a = px + (size_t(rr) * w0 + cc) * in,
                                        *q = k + ((size_t(o) * 3 + i) * 3 + j) * in;
                            float t = 0;
                            for (int l = 0; l < in; ++l) t += a[l] * q[l];
                            s += t;
                        }
                    py[(size_t(r) * W + c) * 256 + o] = std::max(s, 0.f);
                }
        });
        h = H;
        w = W;
        return y;
    }
    vector<float> attention(const std::string& p, const vector<float>& x) const {
        const int n = int(x.size() / kEnc);
        auto qkv = L(p + "qkv")(x);
        vector<float> y(x.size());
        const float *c = A("enc.cos"), *s = A("enc.sin");
        float *z = qkv.data(), *out = y.data();
        rowsOf(8, [=](int h) {
            vector<float> score(n), k(size_t(n) * 128), v(size_t(n) * 128);
            for (int i = 0; i < n; ++i) {
                float* q = z + size_t(i) * 3 * kEnc + h * 128;
                rotate(q, c + i * 64, s + i * 64);
                rotate(q + kEnc, c + i * 64, s + i * 64);
                std::copy_n(q + kEnc, 128, &k[size_t(i) * 128]);
                std::copy_n(q + 2 * kEnc, 128, &v[size_t(i) * 128]);
            }
            for (int i = 0; i < n; ++i) {
                const int m = n > 96 ? std::min(n, (i / 96 + 1) * 96) : n;
                const float* q = z + size_t(i) * 3 * kEnc + h * 128;
                for (int j = 0; j < m; ++j) score[j] = dot(q, &k[size_t(j) * 128]) * float(1 / std::sqrt(128.));
                softmax(score.data(), m);
                float* o = out + size_t(i) * kEnc + h * 128;
                for (int j = 0; j < m; ++j)
                    for (int l = 0; l < 128; ++l) o[l] += score[j] * v[size_t(j) * 128 + l];
            }
        });
        return L(p + "o")(y);
    }
    vector<float> convolve(const std::string& p, const vector<float>& x) const {
        const int n = int(x.size() / kEnc);
        auto g = L(p + "gate")(x);
        vector<float> a(size_t(n + 4) * kEnc), y(x.size());
        const float *taps = A(p + "dw.weight"), *b = A(p + "dw.bias"), *pg = g.data();
        float *pa = a.data(), *py = y.data();
        rowsOf(n, [=](int i) {
            const float* q = pg + size_t(i) * 2 * kEnc;
            float* o = pa + size_t(i + 2) * kEnc;
            for (int c = 0; c < kEnc; ++c) o[c] = q[c] / (1 + std::exp(-q[kEnc + c]));
        });
        rowsOf(n, [=](int i) {
            float* o = py + size_t(i) * kEnc;
            std::copy_n(b, kEnc, o);
            for (int t = 0; t < 5; ++t)
                for (int c = 0; c < kEnc; ++c) o[c] += pa[size_t(i + t) * kEnc + c] * taps[t * kEnc + c];
        });
        y = norm(p + "nn", y);
        gelu(y);
        return L(p + "out")(y);
    }
    vector<float> encode(const float* f, int frames) const {
        int h = frames, w = 80;
        auto x = conv("conv1", vector<float>(f, f + size_t(frames) * 80), h, w, 1);
        x = conv("conv2", x, h, w, 256);
        vector<float> flat(size_t(h) * 5120);
        for (int t = 0; t < h; ++t)
            for (int c = 0; c < 256; ++c)
                for (int q = 0; q < 20; ++q) flat[(size_t(t) * 256 + c) * 20 + q] = x[(size_t(t) * 20 + q) * 256 + c];
        x = L("cin")(flat);
        auto ff = [&](const std::string& p, const char* n, const char* a, const char* b) {
            auto z = L(p + a)(norm(p + n, x));
            gelu(z);
            add(x, L(p + b)(z));
        };
        for (int i = 0; i < kEncLayers; ++i) {
            const auto p = "enc." + std::to_string(i) + ".";
            ff(p, "n1", "ff1", "ff2");
            add(x, attention(p, norm(p + "n2", x)));
            add(x, convolve(p, norm(p + "n3", x)));
            ff(p, "n4", "ff3", "ff4");
            x = norm(p + "n5", x);
        }
        return L("proj")(norm("enc.final", x));
    }
    // Reads n rows at `offset` and returns the best next token (or -1 to skip the head).
    int step(vector<float> x, int offset, bool head) {
        const int n = int(x.size() / kDec);
        const float *cs = A("dec.cos") + size_t(offset) * 64, *sn = A("dec.sin") + size_t(offset) * 64;
        for (int i = 0; i < kDecLayers; ++i) {
            const auto p = "dec." + std::to_string(i) + ".";
            auto qkv = L(p + "qkv")(rms(p + "ln1", x));
            const float *qn = A(p + "qn.weight"), *kn = A(p + "kn.weight");
            float *K = &keys[size_t(i) * 2 * kCap * 128], *V = &values[size_t(i) * 2 * kCap * 128], *z = qkv.data();
            vector<float> y(x.size());
            float* out = y.data();
            for (int r = 0; r < n; ++r)
                for (int g = 0; g < 2; ++g) {
                    float *k = z + size_t(r) * 2048 + kDec + g * 128, *d = K + (size_t(g) * kCap + offset + r) * 128;
                    rms(kn, k, d, 128);
                    rotate(d, cs + r * 64, sn + r * 64);
                    std::copy_n(k + 256, 128, V + (size_t(g) * kCap + offset + r) * 128);
                }
#pragma omp parallel for schedule(static) num_threads(threads) if (n > 1)
            for (int h = 0; h < 12; ++h) {
                vector<float> score(offset + n);
                const float *k = K + size_t(h / 6) * kCap * 128, *v = V + size_t(h / 6) * kCap * 128;
                for (int r = 0; r < n; ++r) {
                    float q[128];
                    rms(qn, z + size_t(r) * 2048 + h * 128, q, 128);
                    rotate(q, cs + r * 64, sn + r * 64);
                    const int m = offset + r + 1;
                    for (int j = 0; j < m; ++j) score[j] = dot(q, k + size_t(j) * 128) * float(1 / std::sqrt(128.));
                    softmax(score.data(), m);
                    float* o = out + size_t(r) * kDec + h * 128;
                    for (int j = 0; j < m; ++j)
                        for (int l = 0; l < 128; ++l) o[l] += score[j] * v[size_t(j) * 128 + l];
                }
            }
            add(x, L(p + "o")(y));
            auto up = L(p + "up")(rms(p + "ln2", x));
            vector<float> gated(size_t(n) * kFF);
            float *u = up.data(), *d = gated.data();
            rowsOf(n, [=](int r) {
                const float* a = u + size_t(r) * 2 * kFF;
                float* o = d + size_t(r) * kFF;
                for (int c = 0; c < kFF; ++c) o[c] = a[c] / (1 + std::exp(-a[c])) * a[kFF + c];
            });
            add(x, L(p + "down")(gated));
        }
        if (!head) return -1;
        auto scores = L("logit")(rms("final", vector<float>(x.end() - kDec, x.end())));
        return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }
    vector<float> rows(const int* ids, int n) const {
        vector<float> x(size_t(n) * kDec);
        for (int i = 0; i < n; ++i) L("logit").row(ids[i], &x[size_t(i) * kDec]);
        return x;
    }
    int generate(const float* feat, int frames, const int* pre, int np, const int* suf, int ns, int limit, int* out) {
        double t0 = now();
        auto x = encode(feat, frames);
        double t1 = now();
        auto tail = rows(suf, ns);
        x.insert(x.end(), tail.begin(), tail.end());
        // Keys and values of the fixed instruction do not depend on the audio. Keep them between sentences.
        const bool warm = prefix.size() == size_t(np) && std::equal(pre, pre + np, prefix.begin());
        if (!warm) {
            prefix.clear();
            step(rows(pre, np), 0, false);
            prefix.assign(pre, pre + np);
        }
        double t2 = now();
        int at = np, n = 0;
        if (at + int(x.size() / kDec) + limit > kCap) return -2;
        int token = step(x, at, true);
        at += int(x.size() / kDec);
        double t3 = now();
        while (token != 2 && n < limit) {
            out[n++] = token;
            token = step(rows(&token, 1), at++, true);
        }
        double t4 = now();
        times[0] = t1 - t0;
        times[1] = t2 - t1;
        times[2] = t3 - t2;
        times[3] = t4 - t3;
        counts[0] = int(x.size() / kDec);
        counts[1] = n;
        counts[2] = warm;
        return token == 2 ? n : -1;
    }
};
} // namespace
extern "C" {
void* net_new(int t) {
    threads = t;
    auto* n = new Net;
    n->keys.resize(size_t(kDecLayers) * 2 * kCap * 128);
    n->values.resize(n->keys.size());
    return n;
}
void net_linear(void* n, const char* k, int in, int out, const uint16_t* t, const float* s, const float* b) {
    static_cast<Net*>(n)->linear[k] = std::make_unique<Linear>(in, out, t, s, b);
}
void net_array(void* n, const char* k, const float* p, size_t c) {
    static_cast<Net*>(n)->array[k].assign(p, p + c);
}
void net_threads(int t) {
    threads = t;
}
int net_generate(void* n, const float* f, int frames, const int* p, int np, const int* s, int ns, int limit, int* out) {
    return static_cast<Net*>(n)->generate(f, frames, p, np, s, ns, limit, out);
}
void net_stats(void* n, double* t, int* c) {
    std::copy_n(static_cast<Net*>(n)->times, 4, t);
    std::copy_n(static_cast<Net*>(n)->counts, 3, c);
}
}

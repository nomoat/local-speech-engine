// Compiled with -ffast-math so that GCC vectorizes the reductions and uses
// libmvec for exp, log and tanh. Strides are always one in this engine.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>
#define R __restrict
struct FFTTables {
    int n;
    std::vector<float> c, s;
    std::vector<int> rev;
};
FFTSetup vDSP_create_fftsetup(vDSP_Length lg, int) {
    auto* t = new FFTTables;
    int n = t->n = 1 << lg;
    t->c.resize(n);
    t->s.resize(n);
    t->rev.resize(n);
    // Twiddles of each stage are contiguous: stage of half-length h starts at h.
    for (int h = 1; h < n; h *= 2)
        for (int k = 0; k < h; ++k) {
            double p = -M_PI * k / h;
            t->c[h + k] = float(std::cos(p));
            t->s[h + k] = float(std::sin(p));
        }
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < int(lg); ++b)
            if (i >> b & 1) r |= 1 << (int(lg) - 1 - b);
        t->rev[i] = r;
    }
    return t;
}
void vDSP_destroy_fftsetup(FFTSetup t) {
    delete t;
}
void vDSP_fft_zip(FFTSetup t, const DSPSplitComplex* z, vDSP_Stride, vDSP_Length, int) {
    float *R re = z->realp, *R im = z->imagp;
    const int n = t->n;
    for (int i = 0; i < n; ++i)
        if (int r = t->rev[i]; r > i) {
            std::swap(re[i], re[r]);
            std::swap(im[i], im[r]);
        }
    for (int h = 1; h < n; h *= 2) {
        const float *R c = &t->c[h], *R s = &t->s[h];
        for (int b = 0; b < n; b += 2 * h) {
            float *R ar = re + b, *R ai = im + b, *R br = ar + h, *R bi = ai + h;
#pragma GCC ivdep
            for (int k = 0; k < h; ++k) {
                float x = br[k] * c[k] - bi[k] * s[k], y = br[k] * s[k] + bi[k] * c[k];
                br[k] = ar[k] - x;
                bi[k] = ai[k] - y;
                ar[k] += x;
                ai[k] += y;
            }
        }
    }
}
void vDSP_zvmags(const DSPSplitComplex* z, vDSP_Stride, float* o, vDSP_Stride, vDSP_Length n) {
    for (size_t i = 0; i < n; ++i) o[i] = z->realp[i] * z->realp[i] + z->imagp[i] * z->imagp[i];
}
void vDSP_dotpr(const float* R a, vDSP_Stride, const float* R b, vDSP_Stride, float* o, vDSP_Length n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    *o = s;
}
void vDSP_meanv(const float* a, vDSP_Stride, float* o, vDSP_Length n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i];
    *o = s / n;
}
void vDSP_measqv(const float* a, vDSP_Stride, float* o, vDSP_Length n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i] * a[i];
    *o = s / n;
}
void vDSP_sve(const float* a, vDSP_Stride, float* o, vDSP_Length n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i];
    *o = s;
}
void vDSP_vsadd(const float* a, vDSP_Stride, const float* b, float* o, vDSP_Stride, vDSP_Length n) {
    const float v = *b;
    for (size_t i = 0; i < n; ++i) o[i] = a[i] + v;
}
void vDSP_vsmul(const float* a, vDSP_Stride, const float* b, float* o, vDSP_Stride, vDSP_Length n) {
    const float v = *b;
    for (size_t i = 0; i < n; ++i) o[i] = a[i] * v;
}
void vDSP_vadd(const float* a, vDSP_Stride, const float* b, vDSP_Stride, float* o, vDSP_Stride, vDSP_Length n) {
    for (size_t i = 0; i < n; ++i) o[i] = a[i] + b[i];
}
void vDSP_vneg(const float* a, vDSP_Stride, float* o, vDSP_Stride, vDSP_Length n) {
    for (size_t i = 0; i < n; ++i) o[i] = -a[i];
}
void vDSP_vthr(const float* a, vDSP_Stride, const float* b, float* o, vDSP_Stride, vDSP_Length n) {
    const float v = *b;
    for (size_t i = 0; i < n; ++i) o[i] = a[i] >= v ? a[i] : v;
}
void vDSP_mtrans(const float* R a, vDSP_Stride, float* R c, vDSP_Stride, vDSP_Length m, vDSP_Length n) {
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j) c[i * n + j] = a[j * m + i];
}
void vDSP_maxv(const float* a, vDSP_Stride, float* o, vDSP_Length n) {
    float v = a[0];
    for (size_t i = 1; i < n; ++i) v = std::max(v, a[i]);
    *o = v;
}
void vDSP_minv(const float* a, vDSP_Stride, float* o, vDSP_Length n) {
    float v = a[0];
    for (size_t i = 1; i < n; ++i) v = std::min(v, a[i]);
    *o = v;
}
void vDSP_maxmgv(const float* a, vDSP_Stride, float* o, vDSP_Length n) {
    float v = 0;
    for (size_t i = 0; i < n; ++i) v = std::max(v, std::fabs(a[i]));
    *o = v;
}
void vvexpf(float* o, const float* a, const int* n) {
    for (int i = 0; i < *n; ++i) o[i] = std::exp(a[i]);
}
void vvlogf(float* o, const float* a, const int* n) {
    for (int i = 0; i < *n; ++i) o[i] = std::log(a[i]);
}
void vvtanhf(float* o, const float* a, const int* n) {
    for (int i = 0; i < *n; ++i) o[i] = std::tanh(a[i]);
}
static inline float dot(const float* R a, const float* R b, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
static inline void axpy(float v, const float* R a, float* R y, int n) {
    for (int i = 0; i < n; ++i) y[i] += v * a[i];
}
void cblas_sgemv(CBLAS_ORDER, CBLAS_TRANSPOSE t, int m, int n, float alpha, const float* a, int lda, const float* x,
                 int, float beta, float* y, int) {
    if (t == CblasNoTrans) {
        for (int i = 0; i < m; ++i) {
            float s = alpha * dot(a + size_t(i) * lda, x, n);
            y[i] = beta ? s + beta * y[i] : s;
        }
        return;
    }
    for (int j = 0; j < n; ++j) y[j] = beta ? beta * y[j] : 0;
    for (int i = 0; i < m; ++i) axpy(alpha * x[i], a + size_t(i) * lda, y, n);
}
void cblas_sgemm(CBLAS_ORDER, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE tb, int m, int n, int k, float alpha, const float* a,
                 int lda, const float* b, int ldb, float beta, float* c, int ldc) {
    for (int i = 0; i < m; ++i) {
        const float* ai = a + size_t(i) * lda;
        float* ci = c + size_t(i) * ldc;
        if (tb == CblasTrans) {
            for (int j = 0; j < n; ++j) {
                float s = alpha * dot(ai, b + size_t(j) * ldb, k);
                ci[j] = beta ? s + beta * ci[j] : s;
            }
        } else {
            for (int j = 0; j < n; ++j) ci[j] = beta ? beta * ci[j] : 0;
            for (int l = 0; l < k; ++l) axpy(alpha * ai[l], b + size_t(l) * ldb, ci, n);
        }
    }
}

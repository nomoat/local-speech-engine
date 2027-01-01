// The few Accelerate calls that the streaming engine uses. See accel.cpp.
#pragma once
#include <cstddef>
typedef unsigned long vDSP_Length;
typedef long vDSP_Stride;
struct DSPSplitComplex {
    float *realp, *imagp;
};
struct FFTTables;
typedef FFTTables* FFTSetup;
enum { kFFTRadix2 = 0, kFFTDirection_Forward = 1 };
enum CBLAS_ORDER { CblasRowMajor = 101 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112 };
FFTSetup vDSP_create_fftsetup(vDSP_Length log2n, int radix);
void vDSP_destroy_fftsetup(FFTSetup);
void vDSP_fft_zip(FFTSetup, const DSPSplitComplex*, vDSP_Stride, vDSP_Length log2n, int direction);
void vDSP_zvmags(const DSPSplitComplex*, vDSP_Stride, float*, vDSP_Stride, vDSP_Length);
void vDSP_dotpr(const float*, vDSP_Stride, const float*, vDSP_Stride, float*, vDSP_Length);
void vDSP_meanv(const float*, vDSP_Stride, float*, vDSP_Length);
void vDSP_measqv(const float*, vDSP_Stride, float*, vDSP_Length);
void vDSP_vsadd(const float*, vDSP_Stride, const float*, float*, vDSP_Stride, vDSP_Length);
void vDSP_vsmul(const float*, vDSP_Stride, const float*, float*, vDSP_Stride, vDSP_Length);
void vDSP_vadd(const float*, vDSP_Stride, const float*, vDSP_Stride, float*, vDSP_Stride, vDSP_Length);
void vDSP_vneg(const float*, vDSP_Stride, float*, vDSP_Stride, vDSP_Length);
void vDSP_vthr(const float*, vDSP_Stride, const float*, float*, vDSP_Stride, vDSP_Length);
void vDSP_mtrans(const float*, vDSP_Stride, float*, vDSP_Stride, vDSP_Length m, vDSP_Length n);
void vDSP_maxv(const float*, vDSP_Stride, float*, vDSP_Length);
void vDSP_minv(const float*, vDSP_Stride, float*, vDSP_Length);
void vDSP_maxmgv(const float*, vDSP_Stride, float*, vDSP_Length);
void vDSP_sve(const float*, vDSP_Stride, float*, vDSP_Length);
void vvexpf(float*, const float*, const int*);
void vvlogf(float*, const float*, const int*);
void vvtanhf(float*, const float*, const int*);
void cblas_sgemv(CBLAS_ORDER, CBLAS_TRANSPOSE, int m, int n, float alpha, const float* a, int lda, const float* x,
                 int incx, float beta, float* y, int incy);
void cblas_sgemm(CBLAS_ORDER, CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k, float alpha, const float* a,
                 int lda, const float* b, int ldb, float beta, float* c, int ldc);

// Only what model.cpp (expand) and math.cpp (quantize) use, in whole-file mode.
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
typedef float float32x4_t __attribute__((vector_size(16)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
struct int8x8_t {
    int8_t v[8];
};
struct int16x8_t {
    int16_t v[8];
};
struct int16x4_t {
    int16_t v[4];
};
struct int32x2_t {
    int32_t v[2];
};
inline int32x4_t vdupq_n_s32(int32_t v) {
    int32x4_t r = {v, v, v, v};
    return r;
}
inline float32x4_t vdupq_n_f32(float v) {
    return _mm_set1_ps(v);
}
inline int32x4_t vandq_s32(int32x4_t a, int32x4_t b) {
    return a & b;
}
inline int32x4_t vshlq_s32(int32x4_t a, int32x4_t s) {
    for (int i = 0; i < 4; ++i) a[i] = s[i] < 0 ? a[i] >> -s[i] : a[i] << s[i];
    return a;
}
inline int32x2_t vdup_n_s32(int32_t v) {
    return {{v, v}};
}
inline int8x8_t vreinterpret_s8_s32(int32x2_t a) {
    int8x8_t r;
    std::memcpy(&r, &a, 8);
    return r;
}
inline int16x8_t vmovl_s8(int8x8_t a) {
    int16x8_t r;
    for (int i = 0; i < 8; ++i) r.v[i] = a.v[i];
    return r;
}
inline int16x4_t vget_low_s16(int16x8_t a) {
    return {{a.v[0], a.v[1], a.v[2], a.v[3]}};
}
inline int32x4_t vmovl_s16(int16x4_t a) {
    int32x4_t r = {a.v[0], a.v[1], a.v[2], a.v[3]};
    return r;
}
inline float32x4_t vcvtq_f32_s32(int32x4_t a) {
    return _mm_cvtepi32_ps((__m128i)a);
}
inline float32x4_t vfmaq_n_f32(float32x4_t a, float32x4_t b, float c) {
    return _mm_fmadd_ps(b, _mm_set1_ps(c), a);
}
inline float32x4_t vld1q_f32(const float* p) {
    return _mm_loadu_ps(p);
}
inline void vst1q_f32(float* p, float32x4_t a) {
    _mm_storeu_ps(p, a);
}
inline float32x4_t vmulq_n_f32(float32x4_t a, float b) {
    return a * b;
}
inline float32x4_t vrndnq_f32(float32x4_t a) {
    return _mm_round_ps(a, 0); // To the nearest, ties to even.
}
inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) {
    return _mm_max_ps(a, b);
}
inline float32x4_t vminq_f32(float32x4_t a, float32x4_t b) {
    return _mm_min_ps(a, b);
}

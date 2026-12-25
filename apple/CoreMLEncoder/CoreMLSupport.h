#pragma once
#include "CoreMLEngine.h"
#include "Step.h"
#include "engine.h"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <arm_neon.h>

#include <time.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

// Parts that the Core ML experiments share. Internal to them.
namespace coreml {

using Clock = std::chrono::steady_clock;
constexpr int kRows = 4; // Time steps in one 160 ms group.

inline double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// CPU time of the calling thread, in milliseconds.
inline double threadCPUMs() { return double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)) / 1e6; }

std::string text(NSError* error);
NSURL* fileURL(const std::string& path);
MLModelConfiguration* configuration(Units units);

// Reads and checks manifest.json. count is the expected value of "segments".
NSDictionary* readManifest(const std::string& folder, int count);
// Throws unless the manifest names these files, given as "name:sha256".
void checkSources(NSDictionary* manifest, const std::vector<std::string>& sources);
std::string settingsText(NSDictionary* manifest);

MLModel* loadModel(const std::string& folder, const std::string& name, Units units);
// Compiles <name>.mlpackage for every name and copies the manifest.
std::vector<double> compileModels(const std::string& packages, const std::string& output,
                                  const std::vector<std::string>& names, const Step& step);
std::string planModels(const std::string& folder, const std::vector<std::string>& names, Units units);

// A Float16 array on an IOSurface, which Core ML can use in place. Each padded
// row holds the last dimension.
class Buffer {
    CVPixelBufferRef pixels = nullptr;

public:
    const int channels;
    MLMultiArray* array = nil;

    // 1 x C x 1 x 4: one row for each channel, with its four time steps.
    explicit Buffer(int count) : Buffer(kRows, count, @[ @1, @(count), @1, @(kRows) ]) {}
    Buffer(int width, int height, NSArray<NSNumber*>* shape) : channels(height) {
        NSDictionary* attributes = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
        const auto status = CVPixelBufferCreate(kCFAllocatorDefault, size_t(width), size_t(height), kCVPixelFormatType_OneComponent16Half,
                                                (__bridge CFDictionaryRef)attributes, &pixels);
        if (status != kCVReturnSuccess) throw std::runtime_error("cannot allocate a Core ML buffer");
        array = [[MLMultiArray alloc] initWithPixelBuffer:pixels shape:shape];
        // A row can be longer than its values. Everything here uses the real length.
        const bool usable = array && array.dataType == MLMultiArrayDataTypeFloat16 && [array.shape isEqual:shape] &&
                            CVPixelBufferGetIOSurface(pixels) && CVPixelBufferGetBytesPerRow(pixels) >= size_t(width) * 2;
        if (!usable) {
            array = nil;
            CVPixelBufferRelease(pixels);
            throw std::runtime_error("Core ML does not take a buffer of " + std::to_string(width) + " x " + std::to_string(height));
        }
    }
    ~Buffer() {
        array = nil;
        CVPixelBufferRelease(pixels);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // The engine keeps one row for each time step. Throws, and leaves zeros, if
    // a value is infinite, not a number, or too large for Float16. A model can
    // turn such a value into an output that looks valid, so it never gets one.
    void write(const asr::Matrix& x) {
        check(x);
        const Lock lock(pixels, 0);
        // All five exponent bits of a Float16 are set for infinity and for "not a
        // number". The conversion gives infinity for a value that does not fit.
        const auto exponent = vdup_n_u16(0x7C00);
        auto bad = vdup_n_u16(0);
        for (int c = 0; c < channels; c += 4) {
            const float32x4_t row[4] = {vld1q_f32(x[0] + c), vld1q_f32(x[1] + c), vld1q_f32(x[2] + c), vld1q_f32(x[3] + c)};
            float32x4_t column[4];
            transpose(row, column);
            for (int i = 0; i < 4; ++i) {
                const auto half = vreinterpret_u16_f16(vcvt_f16_f32(column[i]));
                bad = vorr_u16(bad, vceq_u16(vand_u16(half, exponent), exponent));
                vst1_u8(lock.base + size_t(c + i) * lock.stride, vreinterpret_u8_u16(half));
            }
        }
        if (vget_lane_u64(vreinterpret_u64_u16(bad), 0) == 0) return;
        for (int c = 0; c < channels; ++c) vst1_u8(lock.base + size_t(c) * lock.stride, vdup_n_u8(0));
        throw std::runtime_error("an input of Core ML is not finite, or too large for Float16");
    }
    // Calls body(first byte, bytes in a row) while the memory is locked.
    template <typename Body> void edit(Body body) {
        const Lock lock(pixels, 0);
        body(lock.base, lock.stride);
    }
    // The same for reading only.
    template <typename Body> void inspect(Body body) const {
        const Lock lock(pixels, kCVPixelBufferLock_ReadOnly);
        body(static_cast<const uint8_t*>(lock.base), lock.stride);
    }
    size_t bytesPerRow() const { return CVPixelBufferGetBytesPerRow(pixels); }
    size_t bytes() const { return CVPixelBufferGetDataSize(pixels); }
    void read(asr::Matrix& x) const {
        check(x);
        const Lock lock(pixels, kCVPixelBufferLock_ReadOnly);
        auto finite = vdupq_n_f32(0);
        for (int c = 0; c < channels; c += 4) {
            float32x4_t column[4], row[4];
            for (int i = 0; i < 4; ++i) {
                column[i] = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(lock.base + size_t(c + i) * lock.stride)));
                // Stays zero unless a value is infinite or not a number.
                finite = vfmaq_n_f32(finite, column[i], 0.f);
            }
            transpose(column, row);
            for (int i = 0; i < 4; ++i) vst1q_f32(x[i] + c, row[i]);
        }
        if (!(vaddvq_f32(finite) == 0)) throw std::runtime_error("Core ML output is not finite");
    }

private:
    struct Lock {
        CVPixelBufferRef target;
        CVOptionFlags flags;
        uint8_t* base;
        size_t stride;
        Lock(CVPixelBufferRef p, CVOptionFlags f) : target(p), flags(f) {
            if (CVPixelBufferLockBaseAddress(p, f) != kCVReturnSuccess) throw std::runtime_error("cannot lock a Core ML buffer");
            base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(p));
            stride = CVPixelBufferGetBytesPerRow(p);
        }
        ~Lock() { CVPixelBufferUnlockBaseAddress(target, flags); }
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
    };
    void check(const asr::Matrix& x) const {
        if (x.rows != kRows || x.cols != channels || channels % 4) throw std::logic_error("wrong segment shape");
    }
    static void transpose(const float32x4_t (&in)[4], float32x4_t (&out)[4]) {
        const auto a = vzip1q_f32(in[0], in[2]), b = vzip2q_f32(in[0], in[2]);
        const auto c = vzip1q_f32(in[1], in[3]), d = vzip2q_f32(in[1], in[3]);
        out[0] = vzip1q_f32(a, c);
        out[1] = vzip2q_f32(a, c);
        out[2] = vzip1q_f32(b, d);
        out[3] = vzip2q_f32(b, d);
    }
};

inline MLFeatureValue* value(const Buffer& buffer) { return [MLFeatureValue featureValueWithMultiArray:buffer.array]; }

} // namespace coreml

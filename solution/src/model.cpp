#include "engine.h"
#ifndef ASR_EXTERNAL_DATA
#include "cmvn.h"
#include "scales.h"
#endif

#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace asr {
namespace {

constexpr size_t kShard = 64u << 20;
#ifndef ASR_EXTERNAL_DATA
constexpr auto kCache = "cpu";
#endif
#if !defined(ASR_EXTERNAL_DATA) || defined(ASR_DESKTOP_DATA)

// The static files have no tensor names, shapes or version header. Check their
// identity before using this particular model's layout. These cover weights only.
constexpr std::string_view kDigests[] = {
    "12fab8fc44e716d731fef95672bfc11fad914e37c0ff769801236937f5d900fe",
    "fbd938241236dc973553f8602f7d1359d7ef0454cfd155199755d02a4192c01b",
    "2049aa0a4366a46865ff8850ab634652d22c91e805e1ee0e8308ce52cd8979b3",
    "68deb9b67c02641f89364d227ba2356592ea4cdd8abe7f18be80c541296af808",
    "b5552ef1bbb87641e8f80240cdcab95e99b798af61ca14e56aa651cde171258a",
};

std::shared_ptr<const uint8_t> mapShard(const std::filesystem::path& folder, int index) {
    return mapVerified(folder / ("0_0_0_0_" + std::to_string(index) + ".static"), kShard, kDigests[index]);
}

#endif
#ifndef ASR_EXTERNAL_DATA
Parameters embeddedParameters() {
    Parameters p;
    std::copy_n(cmvn::mean, kBands, p.mean);
    std::copy_n(cmvn::invstd, kBands, p.inverseDeviation);
    std::memcpy(p.decoderScale, kDecoderScale, sizeof(p.decoderScale));
    p.frontScale = kFrontScale;
    p.audioScale = kAudioScale;
    std::memcpy(p.acousticScale, kAcousticScale, sizeof(p.acousticScale));
    return p;
}
#endif

// A tile contains 32 output channels. Each group of four inputs stores
// four coefficients for output 0, then four for output 1, and so on.
// A pair of 32-float vectors at the end supplies per-output scale and offset.
template <int bits> void unpack(const Linear& layer, float* weights) {
    const uint8_t* tile = layer.tiles;
    const int bytes = layer.in * 32 * bits / 8;
    for (int out = 0; out < layer.out; out += 32, tile += bytes + 256) {
        const auto* scale = reinterpret_cast<const float*>(tile + bytes);
        const auto* offset = scale + 32;
        for (int r = 0; r < std::min(32, layer.out - out); ++r) {
            auto* dst = weights + size_t(out + r) * layer.in;
            for (int col = 0; col < layer.in; col += 4) {
                const auto* p = tile + (col / 4 * 32 + r) * (bits / 2);
                int32x4_t q;
                if constexpr (bits == 4) {
                    // Low nibble first in each packed byte.
                    uint16_t pair;
                    std::memcpy(&pair, p, 2);
                    const int32x4_t shifts = {0, -4, -8, -12};
                    q = vandq_s32(vshlq_s32(vdupq_n_s32(pair), shifts), vdupq_n_s32(15));
                } else {
                    int32_t group;
                    std::memcpy(&group, p, 4);
                    auto lanes = vreinterpret_s8_s32(vdup_n_s32(group));
                    q = vmovl_s16(vget_low_s16(vmovl_s8(lanes)));
                }
                auto w = vfmaq_n_f32(vdupq_n_f32(offset[r]), vcvtq_f32_s32(q), scale[r]);
                vst1q_f32(dst + col, w);
            }
        }
    }
}

// Static tensors are placed, in graph construction order, into the first
// shard with sufficient remaining space. Small tensors fill earlier gaps.
struct Layout {
    const Model& model;
    std::array<size_t, 5> cursor{};

    const uint8_t* take(size_t size) {
        for (size_t i = 0; i < cursor.size(); ++i) {
            if (kShard - cursor[i] < size) continue;
            auto* start = model.files[i].get() + cursor[i];
            cursor[i] += size;
            return start;
        }
        throw std::runtime_error("invalid CPU weight layout");
    }

    const float* floats(int count) {
        return reinterpret_cast<const float*>(take(sizeof(float) * count));
    }

    Norm norm(int width) { return {width, floats(width), floats(width)}; }

    PackedLinear packed(int in, int out, float step) {
        // All decoder widths are multiples of one whole output tile.
        return {in, out, floats(out), floats(out), take(size_t(out) * (in / 2 + 8)), step};
    }

    Linear linear(int in, int out, float step, int bits = 4) {
        int padded = (out + 31) / 32 * 32;
        const float* bias = floats(out);
        const float* sums = floats(padded);
        const auto* tile = take(size_t(padded) * (in * bits / 8 + 8));
        return {in, out, bits, bias, sums, tile, step};
    }
};

} // namespace

#ifdef ASR_DESKTOP_DATA
std::shared_ptr<const uint8_t> desktopShard(const std::filesystem::path& folder, size_t index) {
    return mapShard(folder, static_cast<int>(index));
}
#endif

std::shared_ptr<const uint8_t> mapVerified(const std::filesystem::path& path, size_t bytes,
                                           std::string_view sha256) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw DataError(true, "missing model data: " + path.string());
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || size_t(st.st_size) != bytes) {
        close(fd);
        throw DataError(false, "incorrect model data size: " + path.string());
    }
    void* p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path.string());
    std::shared_ptr<const uint8_t> file(static_cast<uint8_t*>(p),
                                        [p, bytes](const uint8_t*) { munmap(p, bytes); });

    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(p, CC_LONG(bytes), digest);
    std::string hex;
    for (auto v : digest) {
        constexpr char digits[] = "0123456789abcdef";
        hex += digits[v >> 4];
        hex += digits[v & 15];
    }
    if (hex != sha256) throw DataError(false, "unsupported or corrupt model data: " + path.string());
    return file;
}

void Linear::expand(float* dst) const {
    if (bits == 4)
        unpack<4>(*this, dst);
    else
        unpack<8>(*this, dst);
}

#ifndef ASR_EXTERNAL_DATA
Model::Model(const std::filesystem::path& directory)
    : Model(ShardDirectory{directory / kCache}) {}

Model::Model(const ShardDirectory& shards) : parameters(embeddedParameters()) {
    for (size_t i = 0; i < files.size(); ++i) files[i] = mapShard(shards.path, i);
    bind();
}
#else
Model::Model(Data data)
    : vocabularyFile(std::move(data.vocabulary)),
      pieces(readVocabulary({vocabularyFile.get(), data.vocabularyBytes})), parameters(data.parameters),
      files(std::move(data.shards)) {
    bind();
}
#endif

void Model::bind() {
    Layout data{*this};
    position = reinterpret_cast<const int8_t*>(data.take(kPositions * kHidden));
    data.take(32);
    positionScale = data.floats(kPositions);
    positionBias = data.floats(kPositions);
    data.take(64);
    for (size_t i = 0; i < decoder.size(); ++i) {
        auto& b = decoder[i];
        auto& step = parameters.decoderScale[i];
        b.beforeAttention = data.norm(kHidden);
        b.qkv = data.packed(kHidden, 3 * kHidden, step[0]);
        b.attentionOut = data.packed(kHidden, kHidden, step[1]);
        b.beforeFF = data.norm(kHidden);
        b.up = data.packed(kHidden, 4096, step[2]);
        b.down = data.packed(4096, kHidden, step[3]);
    }
    decoderNorm = data.norm(kHidden);
    // Scalar constants are each allocated one 32-byte slot.
    for (int i = 0; i < 19; ++i) data.take(32);
    rotary = data.floats(2 * 8192 * 55);
    conv1 = data.linear(9 * 4, 256, 0, 8);
    conv2 = data.linear(9 * 256, 256, 0, 8);
    convOut = data.linear(20 * 256, kAcoustic, parameters.frontScale, 8);
    for (size_t i = 0; i < encoder.size(); ++i) {
        auto& b = encoder[i];
        const auto& step = parameters.acousticScale[i];
        b.beforeFF = data.norm(kAcoustic);
        b.up = data.linear(kAcoustic, 3072, step[0]);
        b.down = data.linear(3072, kAcoustic, step[1]);
        b.beforeAttention = data.norm(kAcoustic);
        b.qkv = data.linear(kAcoustic, 3 * kHidden, step[2]);
        b.attentionOut = data.linear(kHidden, kAcoustic, step[3]);
        b.beforeConv = data.norm(kAcoustic);
        b.gate = data.linear(kAcoustic, 2 * kAcoustic, step[4]);
        b.kernel = data.floats(5 * kAcoustic);
        b.bias = data.floats(kAcoustic);
        b.afterDepthwise = data.norm(kAcoustic);
        b.pointwise = data.linear(kAcoustic, kAcoustic, step[5]);
        b.beforeFF2 = data.norm(kAcoustic);
        b.up2 = data.linear(kAcoustic, 3072, step[6]);
        b.down2 = data.linear(3072, kAcoustic, step[7]);
        b.final = data.norm(kAcoustic);
    }
    encoderNorm = data.norm(kAcoustic);
    audio = data.linear(4 * kAcoustic, kHidden, parameters.audioScale, 8);
    tokens = data.packed(kHidden, kVocab, 0);
    constexpr std::array<size_t, 5> end{67106944, 67106688, 67107712, 67106496, 66935744};
    if (data.cursor != end) throw std::runtime_error("inconsistent CPU model layout");
}

} // namespace asr

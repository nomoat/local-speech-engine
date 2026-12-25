#include "PackageRestore.h"

#include "LocalSpeechTrial.h"
#include "StagedFolder.h"
#include "streaming.h"

#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <TargetConditionals.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

constexpr char kMagic[] = "ASRSEGS1";
constexpr size_t kPrefix = 12; // Magic and header length.
constexpr int64_t kMaxWeights = 16 << 20;
constexpr int64_t kMaxOther = 1 << 20;
constexpr int64_t kMaxSide = 4096; // Inputs or outputs of one matrix.
constexpr int kSegments = asr::EncoderSegments::kCount;
constexpr int kShards = 5;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
double since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

class File {
    int fd;

public:
    int64_t size = 0;

    explicit File(const std::string& path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)) {
        struct stat info;
        const bool ok = fd >= 0 && fstat(fd, &info) == 0 && S_ISREG(info.st_mode);
        if (!ok) {
            if (fd >= 0) close(fd);
            throw std::runtime_error("cannot open the file");
        }
        size = info.st_size;
    }
    ~File() { close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    void read(uint8_t* to, size_t count, int64_t offset) const {
        while (count) {
            const auto n = pread(fd, to, count, offset);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "cannot read the file");
            to += n;
            offset += n;
            count -= size_t(n);
        }
    }
};

class Digest {
    CC_SHA256_CTX context;

public:
    Digest() { CC_SHA256_Init(&context); }
    void add(const uint8_t* data, size_t count) { CC_SHA256_Update(&context, data, CC_LONG(count)); }
    std::string hex() {
        uint8_t value[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(value, &context);
        std::string result;
        for (uint8_t byte : value) {
            result += "0123456789abcdef"[byte >> 4];
            result += "0123456789abcdef"[byte & 15];
        }
        return result;
    }
};
std::string digest(const Bytes& data) {
    Digest result;
    result.add(data.data(), data.size());
    return result.hex();
}

void writeNew(const std::string& path, const Bytes& data) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    require(fd >= 0, std::string("cannot create a package file: ") + strerror(errno));
    size_t done = 0;
    int error = 0;
    while (done < data.size() && !error) {
        const auto n = write(fd, data.data() + done, data.size() - done);
        if (n > 0) done += size_t(n);
        else if (n == 0 || errno != EINTR) error = n == 0 ? EIO : errno;
    }
    if (!error && fsync(fd) != 0) error = errno;
    if (close(fd) != 0 && !error) error = errno;
    require(!error, std::string("cannot write a package file: ") + strerror(error));
}

// Checked access to the JSON header.
template <typename T> T* as(id value, const char* what) {
    require([value isKindOfClass:[T class]], std::string("damaged supplement: ") + what);
    return value;
}
int64_t integer(id value, int64_t low, int64_t high, const char* what) {
    NSNumber* number = as<NSNumber>(value, what);
    const bool ok = CFGetTypeID((__bridge CFTypeRef)number) != CFBooleanGetTypeID() && !CFNumberIsFloatType((__bridge CFNumberRef)number) &&
                    [number compare:@(low)] != NSOrderedAscending && [number compare:@(high)] != NSOrderedDescending;
    require(ok, std::string("damaged supplement: ") + what);
    return number.longLongValue;
}

// The only paths that are ever written, in the order of the supplement.
std::vector<std::string> expectedPaths() {
    std::vector<std::string> result;
    for (int i = 0; i < kSegments; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "segment_%02d.mlpackage/", i);
        for (const char* file : {"Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"})
            result.push_back(std::string(name) + file);
    }
    result.push_back("manifest.json");
    return result;
}

struct MatrixSource {
    int64_t at, offset, inputs, outputs;
    int shard;

    int64_t denseBytes() const { return inputs / 2 * outputs; }
    int64_t tiles() const { return (outputs + 31) / 32; }
    int64_t tileBytes() const { return 16 * inputs + 256; } // Codes, then 32 scales and 32 offsets.
};

struct Entry {
    std::string path, sha256;
    int64_t bytes, rest;
    std::vector<MatrixSource> matrices;
};

struct Supplement {
    Bytes content;
    size_t payload; // Where the remaining bytes start.
    std::vector<Entry> entries;
    int matrices = 0;
};

Bytes readTrusted(const std::string& path, const std::string& expected) {
    const File file(path);
    require(file.size > int64_t(kPrefix) && file.size <= kMaxSupplementBytes, "the supplement has an invalid size");
    Bytes content(size_t(file.size));
    file.read(content.data(), content.size(), 0);
    require(digest(content) == expected, "the supplement does not have the expected SHA-256");
    return content;
}

Supplement readSupplement(const std::string& path, const std::string& expected) {
    Supplement result;
    result.content = readTrusted(path, expected);
    const auto& content = result.content;
    require(memcmp(content.data(), kMagic, 8) == 0, "unsupported supplement format");
    const size_t length = size_t(content[8]) | size_t(content[9]) << 8 | size_t(content[10]) << 16 | size_t(content[11]) << 24;
    require(length <= content.size() - kPrefix, "damaged supplement: header length");
    result.payload = kPrefix + length;

    NSData* json = [NSData dataWithBytes:content.data() + kPrefix length:length];
    auto* header = as<NSDictionary>([NSJSONSerialization JSONObjectWithData:json options:0 error:nil], "header");
    integer(header[@"schema"], 1, 1, "unsupported schema");
    auto* sources = as<NSDictionary>(header[@"sources"], "sources");
    require(sources.count == NSUInteger(lst_file_count()), "the supplement was made from different data");
    for (int i = 0; i < lst_file_count(); ++i)
        require([sources[@(lst_file(i)->name)] isEqual:@(lst_file(i)->sha256)], "the supplement was made from different data");
    require([as<NSDictionary>(header[@"settings"], "settings")[@"weights"] isEqual:@"int4"], "unsupported weight type");

    const auto paths = expectedPaths();
    auto* files = as<NSArray>(header[@"files"], "files");
    require(files.count == paths.size(), "damaged supplement: file count");
    int64_t payload = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        auto* file = as<NSDictionary>(files[i], "file");
        require([file[@"path"] isEqual:@(paths[i].c_str())], "damaged supplement: file path");
        const bool weights = paths[i].ends_with("/weight.bin");
        Entry entry{paths[i], as<NSString>(file[@"sha256"], "digest").UTF8String ?: "",
                    integer(file[@"bytes"], 1, weights ? kMaxWeights : kMaxOther, "file size"), 0, {}};
        auto* matrices = as<NSArray>(file[@"matrices"], "matrices");
        const int segment = int(i / 3);
        const size_t count = weights ? (segment ? 5 : 0) + (segment < kSegments - 1 ? 3 : 0) : 0;
        require(matrices.count == count, "damaged supplement: matrix count");
        int64_t end = 0;
        entry.rest = entry.bytes;
        for (id value in matrices) {
            auto* item = as<NSDictionary>(value, "matrix");
            MatrixSource m;
            m.inputs = integer(item[@"inputs"], 4, kMaxSide, "matrix inputs");
            m.outputs = integer(item[@"outputs"], 1, kMaxSide, "matrix outputs");
            require(m.inputs % 4 == 0, "damaged supplement: matrix inputs");
            m.shard = int(integer(item[@"shard"], 0, kShards - 1, "matrix shard"));
            // The upper bound against the shard size follows when it is open.
            m.offset = integer(item[@"offset"], 0, INT32_MAX, "matrix offset");
            m.at = integer(item[@"at"], end, entry.bytes, "matrix position");
            require(m.denseBytes() <= entry.bytes - m.at, "damaged supplement: matrix size");
            end = m.at + m.denseBytes();
            entry.rest -= m.denseBytes();
            entry.matrices.push_back(m);
            ++result.matrices;
        }
        payload += entry.rest;
        result.entries.push_back(std::move(entry));
    }
    require(uint64_t(payload) == content.size() - result.payload, "damaged supplement: length");
    return result;
}

// Opens and verifies all eight files. Keeps only the weight shards open.
std::vector<std::unique_ptr<File>> openShards(const std::string& folder, const Step& step) {
    std::vector<std::unique_ptr<File>> shards(kShards);
    Bytes buffer(1 << 20);
    for (int i = 0; i < lst_file_count(); ++i) {
        if (step) step("restore", 0);
        const LSTFile& expected = *lst_file(i);
        try {
            auto file = std::make_unique<File>(folder + "/" + expected.name);
            require(file->size == expected.bytes, "wrong size");
            Digest hash;
            for (int64_t at = 0; at < file->size;) {
                const auto count = size_t(std::min<int64_t>(file->size - at, int64_t(buffer.size())));
                file->read(buffer.data(), count, at);
                hash.add(buffer.data(), count);
                at += int64_t(count);
            }
            require(hash.hex() == expected.sha256, "wrong SHA-256");
            for (int s = 0; s < kShards; ++s)
                if (expected.name == "0_0_0_0_" + std::to_string(s) + ".static") shards[size_t(s)] = std::move(file);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("data file ") + expected.name + ": " + error.what());
        }
    }
    for (const auto& shard : shards) require(bool(shard), "a weight shard is missing");
    return shards;
}

// Tiles hold 32 outputs, and two bytes with four inputs for each. The package
// has plain rows. Flipping the top bit of a code subtracts its offset of eight.
void copyMatrix(const MatrixSource& m, const File& shard, Bytes& tile, uint8_t* to) {
    require(m.tiles() * m.tileBytes() <= shard.size - m.offset, "damaged supplement: matrix offset");
    tile.resize(size_t(m.tileBytes()));
    const auto stride = size_t(m.inputs / 2);
    for (int64_t t = 0; t < m.tiles(); ++t) {
        shard.read(tile.data(), tile.size(), m.offset + t * m.tileBytes());
        const auto rows = size_t(std::min<int64_t>(32, m.outputs - 32 * t));
        for (size_t group = 0; group < size_t(m.inputs / 4); ++group) {
            for (size_t row = 0; row < rows; ++row) {
                const uint8_t* from = tile.data() + 64 * group + 2 * row;
                uint8_t* target = to + row * stride + 2 * group;
                target[0] = from[0] ^ 0x88;
                target[1] = from[1] ^ 0x88;
            }
        }
        to += rows * stride;
    }
}

} // namespace

void verifySupplement(const std::string& path, const std::string& expected) { readTrusted(path, expected); }

RestoreReport restorePackages(const std::string& data, const std::string& path, const std::string& expected, const std::string& output,
                              const Step& step) {
    @autoreleasepool {
#if TARGET_OS_IPHONE
        require(!NSThread.isMainThread, "restore packages on a background thread");
#endif
        RestoreReport report;
        auto start = Clock::now();
        const auto supplement = readSupplement(path, expected);
        const auto shards = openShards(data, step);
        report.supplementBytes = int64_t(supplement.content.size());
        report.files = int(supplement.entries.size());
        report.matrices = supplement.matrices;
        report.verifyMs = since(start);

        StagedFolder folder(output);
        const uint8_t* rest = supplement.content.data() + supplement.payload;
        Bytes content, tile;
        int64_t total = 0;
        for (const auto& entry : supplement.entries) total += entry.bytes;
        for (const auto& entry : supplement.entries) {
            if (step) step("restore", double(report.restoredBytes) / double(total));
            start = Clock::now();
            content.resize(size_t(entry.bytes));
            int64_t done = 0;
            const auto copyRest = [&](int64_t until) {
                std::copy(rest, rest + (until - done), content.data() + done);
                rest += until - done;
            };
            for (const auto& m : entry.matrices) {
                copyRest(m.at);
                copyMatrix(m, *shards[size_t(m.shard)], tile, content.data() + m.at);
                done = m.at + m.denseBytes();
                report.reusedBytes += m.denseBytes();
            }
            copyRest(entry.bytes);
            require(digest(content) == entry.sha256, "a restored file is different: " + entry.path);
            report.assembleMs += since(start);

            start = Clock::now();
            const std::string target = folder.path() + "/" + entry.path;
            NSString* parent = @(target.c_str()).stringByDeletingLastPathComponent;
            require([NSFileManager.defaultManager createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:nil],
                    "cannot create a package folder");
            writeNew(target, content);
            report.restoredBytes += entry.bytes;
            report.writeMs += since(start);
        }
        folder.commit();
        return report;
    }
}

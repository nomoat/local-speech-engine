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
#include <utility>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

constexpr size_t kPrefix = 12; // Magic and header length.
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

// Writes a new file from the start to the end.
class NewFile {
    int fd;
    Digest hash;

    static void check(bool ok) { require(ok, std::string("cannot write a package file: ") + strerror(errno)); }

public:
    double ms = 0;

    explicit NewFile(const std::string& path) : fd(open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600)) {
        check(fd >= 0);
    }
    ~NewFile() {
        if (fd >= 0) close(fd);
    }
    NewFile(const NewFile&) = delete;
    NewFile& operator=(const NewFile&) = delete;

    void add(const uint8_t* data, size_t count) {
        hash.add(data, count);
        const auto start = Clock::now();
        while (count) {
            const auto n = write(fd, data, count);
            if (n < 0 && errno == EINTR) continue;
            if (n == 0) errno = EIO;
            check(n > 0);
            data += n;
            count -= size_t(n);
        }
        ms += since(start);
    }
    // Returns the digest of everything that was written.
    std::string finish() {
        const auto start = Clock::now();
        check(fsync(fd) == 0);
        check(close(std::exchange(fd, -1)) == 0);
        ms += since(start);
        return hash.hex();
    }
};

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

struct Format {
    const char* magic;
    int64_t maxWeights;
    // The only paths that are ever written, in the order of the supplement.
    std::vector<std::string> paths;
    // Matrices in the weights of each package.
    std::vector<size_t> matrices;
};
Format format(SupplementKind kind) {
    const bool state = kind == SupplementKind::state;
    Format result{state ? "ASRSTAT1" : "ASRSEGS1", (state ? 256 : 16) << 20, {}, {}};
    for (int i = 0; i < (state ? 1 : kSegments); ++i) {
        char name[32] = "encoder.mlpackage/";
        if (!state) snprintf(name, sizeof(name), "segment_%02d.mlpackage/", i);
        for (const char* file : {"Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"})
            result.paths.push_back(std::string(name) + file);
        result.matrices.push_back(state ? 24 * 8 : (i ? 5 : 0) + (i < kSegments - 1 ? 3 : 0));
    }
    result.paths.push_back("manifest.json");
    return result;
}

// The attention projection of the stateful model has its rows in another order,
// without the padding of queries and keys. As query_order in export_state.py.
constexpr int64_t kQueryInputs = asr::kAcoustic, kQueryOutputs = 3 * asr::kHidden;
std::vector<int> queryOrder() {
    std::vector<int> result;
    for (int part = 0; part < 2; ++part)
        for (int half : {0, 64})
            for (int head = 0; head < 8; ++head)
                for (int i = 0; i < 55; ++i) result.push_back(part * asr::kHidden + head * 128 + half + i);
    for (int i = 2 * asr::kHidden; i < 3 * asr::kHidden; ++i) result.push_back(i);
    return result;
}
constexpr int64_t kQueryRows = 2 * 2 * 8 * 55 + asr::kHidden;

struct MatrixSource {
    int64_t at, offset, inputs, outputs; // As stored in the shard.
    int shard;
    bool query = false; // Written in the query order.

    int64_t denseBytes() const { return inputs / 2 * (query ? kQueryRows : outputs); }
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

Supplement readSupplement(const std::string& path, const std::string& expected, SupplementKind kind) {
    const auto format = ::format(kind);
    Supplement result;
    result.content = readTrusted(path, expected);
    const auto& content = result.content;
    require(memcmp(content.data(), format.magic, 8) == 0, "unsupported supplement format");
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
    auto* settings = as<NSDictionary>(header[@"settings"], "settings");
    require([settings[@"weights"] isEqual:@"int4"], "unsupported weight type");
    if (kind == SupplementKind::state)
        require([settings[@"blocks"] isEqual:@"24"] && [settings[@"cache"] isEqual:@"shift"] && [@[ @"800", @"1280" ] containsObject:settings[@"rows"] ?: @""],
                "unsupported stateful model in the supplement");

    const auto& paths = format.paths;
    auto* files = as<NSArray>(header[@"files"], "files");
    require(files.count == paths.size(), "damaged supplement: file count");
    int64_t payload = 0;
    int queries = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        auto* file = as<NSDictionary>(files[i], "file");
        require([file[@"path"] isEqual:@(paths[i].c_str())], "damaged supplement: file path");
        const bool weights = paths[i].ends_with("/weight.bin");
        Entry entry{paths[i], as<NSString>(file[@"sha256"], "digest").UTF8String ?: "",
                    integer(file[@"bytes"], 1, weights ? format.maxWeights : kMaxOther, "file size"), 0, {}};
        auto* matrices = as<NSArray>(file[@"matrices"], "matrices");
        require(matrices.count == (weights ? format.matrices[i / 3] : 0), "damaged supplement: matrix count");
        int64_t end = 0;
        entry.rest = entry.bytes;
        for (id value in matrices) {
            auto* item = as<NSDictionary>(value, "matrix");
            MatrixSource m;
            m.inputs = integer(item[@"inputs"], 4, kMaxSide, "matrix inputs");
            m.outputs = integer(item[@"outputs"], 1, kMaxSide, "matrix outputs");
            require(m.inputs % 4 == 0, "damaged supplement: matrix inputs");
            if (kind == SupplementKind::state) {
                NSString* order = as<NSString>(item[@"order"], "matrix order");
                m.query = [order isEqual:@"query"];
                require(m.query || [order isEqual:@"stored"], "damaged supplement: matrix order");
                require(!m.query || (m.inputs == kQueryInputs && m.outputs == kQueryOutputs), "damaged supplement: matrix order");
                queries += m.query;
            }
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
    require(queries == (kind == SupplementKind::state ? 24 : 0), "damaged supplement: matrix order");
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
void readMatrix(const MatrixSource& m, const File& shard, Bytes& tile, Bytes& result) {
    tile.resize(size_t(m.tileBytes()));
    result.resize(size_t(m.inputs / 2 * m.outputs));
    uint8_t* to = result.data();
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
                              const Step& step, SupplementKind kind) {
    @autoreleasepool {
#if TARGET_OS_IPHONE
        require(!NSThread.isMainThread, "restore packages on a background thread");
#endif
        RestoreReport report;
        auto start = Clock::now();
        const auto supplement = readSupplement(path, expected, kind);
        const auto shards = openShards(data, step);
        for (const auto& entry : supplement.entries)
            for (const auto& m : entry.matrices)
                require(m.tiles() * m.tileBytes() <= shards[size_t(m.shard)]->size - m.offset, "damaged supplement: matrix offset");
        report.supplementBytes = int64_t(supplement.content.size());
        report.files = int(supplement.entries.size());
        report.matrices = supplement.matrices;
        report.verifyMs = since(start);

        StagedFolder folder(output);
        const uint8_t* rest = supplement.content.data() + supplement.payload;
        const auto order = queryOrder();
        Bytes tile, stored, ordered;
        int64_t total = 0;
        for (const auto& entry : supplement.entries) total += entry.bytes;
        for (const auto& entry : supplement.entries) {
            start = Clock::now();
            const std::string target = folder.path() + "/" + entry.path;
            NSString* parent = @(target.c_str()).stringByDeletingLastPathComponent;
            require([NSFileManager.defaultManager createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:nil],
                    "cannot create a package folder");
            NewFile file(target);
            int64_t done = 0;
            const auto copyRest = [&](int64_t until) {
                if (step) step("restore", double(report.restoredBytes + done) / double(total));
                file.add(rest, size_t(until - done));
                rest += until - done;
            };
            for (const auto& m : entry.matrices) {
                copyRest(m.at);
                readMatrix(m, *shards[size_t(m.shard)], tile, stored);
                const Bytes* dense = &stored;
                if (m.query) {
                    const auto stride = size_t(m.inputs / 2);
                    ordered.resize(order.size() * stride);
                    for (size_t row = 0; row < order.size(); ++row)
                        std::copy_n(stored.data() + size_t(order[row]) * stride, stride, ordered.data() + row * stride);
                    dense = &ordered;
                }
                file.add(dense->data(), dense->size());
                done = m.at + m.denseBytes();
                report.reusedBytes += m.denseBytes();
            }
            copyRest(entry.bytes);
            require(file.finish() == entry.sha256, "a restored file is different: " + entry.path);
            report.restoredBytes += entry.bytes;
            report.writeMs += file.ms;
            report.assembleMs += since(start) - file.ms;
        }
        folder.commit();
        return report;
    }
}

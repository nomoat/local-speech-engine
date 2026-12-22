#include "engine.h"

#include <mach-o/dyld.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace fs = std::filesystem;
namespace {

#ifdef VOXT_LOCAL
asr::Model::ShardDirectory modelDirectory() {
#else
fs::path modelDirectory() {
    if (auto* model = std::getenv("ASR_MODEL"); model && *model) return model;
    if (auto* root = std::getenv("ASR_ASSETS"); root && *root)
        return fs::path(root) / "model";
#endif
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::vector<char> name(n);
    if (_NSGetExecutablePath(name.data(), &n)) throw std::runtime_error("cannot locate executable");
    const auto root = fs::canonical(name.data()).parent_path().parent_path();
#ifdef VOXT_LOCAL
    return {root / "Resources/cpu"};
#else
    return root / "assets/model";
#endif
}

std::vector<int16_t> readPCM(const fs::path& file) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("cannot open input: " + file.string());
    std::streamoff size = stream.tellg();
    if (size < 2 * asr::kRate / 10 || size > 2 * asr::kRate * 60 || size % 2)
        throw std::runtime_error("expected 0.1 to 60 s of 16 kHz mono signed 16-bit PCM");
    std::vector<int16_t> audio(size / 2);
    auto* data = reinterpret_cast<char*>(audio.data());
    if (!stream.seekg(0).read(data, size)) throw std::runtime_error("cannot read input");
    std::string_view header(data, 12);
    if ((header.starts_with("RIFF") && header.ends_with("WAVE")) ||
        (header.starts_with("FORM") && (header.ends_with("AIFF") || header.ends_with("AIFC"))))
        throw std::runtime_error("expected headerless PCM");
    return audio;
}

// A partial token at a segment boundary must not produce malformed stdout.
std::string oneLine(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char a = s[i];
        if (a < 128) {
            if (a >= 32 && a != 127)
                out += s[i];
            else if (!out.empty() && out.back() != ' ')
                out += ' ';
            ++i;
            continue;
        }
        if (a < 0xc2 || a > 0xf4) {
            ++i;
            continue;
        }
        size_t width = a < 0xe0 ? 2 : a < 0xf0 ? 3 : 4;
        bool valid = i + width <= s.size();
        for (size_t j = 1; valid && j < width; ++j) valid = (s[i + j] & 0xc0) == 0x80;
        if (valid) {
            // Reject overlong sequences, surrogates and code points above U+10FFFF.
            unsigned char b = s[i + 1];
            valid = !(a == 0xe0 && b < 0xa0) && !(a == 0xed && b >= 0xa0) &&
                    !(a == 0xf0 && b < 0x90) && !(a == 0xf4 && b >= 0x90);
        }
        if (valid) {
            auto ch = s.substr(i, width);
            if (ch == "\u0085" || ch == "\u2028" || ch == "\u2029")
                out += ' ';
            else
                out.append(ch);
        }
        i += valid ? width : 1;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: asr-engine <input.pcm>\n";
        return 2;
    }
    try {
        auto samples = readPCM(argv[1]);
        asr::Model model(modelDirectory());
        std::cout << oneLine(asr::transcribe(model, samples)) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "asr-engine: " << e.what() << '\n';
        return 1;
    }
}

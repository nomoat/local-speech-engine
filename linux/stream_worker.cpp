// Keeps the streaming recognizer loaded and runs it for one client at a time.
// stdin: frames of one type byte, a little-endian uint32 length and a payload.
//   P <pcm>        append audio
//   R <u32 keep>   start again with only the last `keep` samples of the audio
//   T <u32 keep>   forget all but the last `keep` samples, without starting again
//   F              flush the delayed text and start again
//   Z              forget everything, for a new client. The answer is {"stream":"fresh"}.
// stdout: JSON lines. `gen` counts the starts, `at` the samples read since then.
#include "desktop_data.h"
#include "streaming.h"
#include "text.h"
#include <chrono>
#include <cstdio>
#include <unistd.h>
using Clock = std::chrono::steady_clock;
static std::string jsonText(std::string_view t) {
    std::string o = "\"";
    for (unsigned char c : t) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += char(c);
        } else if (c < 32) {
            char e[8];
            std::snprintf(e, 8, "\\u%04x", c);
            o += e;
        } else
            o += char(c);
    }
    return o + '"';
}
static bool exactly(void* p, size_t n) {
    auto* b = static_cast<char*>(p);
    while (n) {
        ssize_t k = read(0, b, n);
        if (k <= 0) return false;
        b += k;
        n -= size_t(k);
    }
    return true;
}
int main(int, char** argv) try {
    asr::Model model(asr::desktopData(argv[1]));
    asr::Stream stream(model);
    std::vector<int16_t> audio;
    size_t at = 0;
    long gen = 0;
    std::string shown;
    double busy = 0;
    auto say = [&](const char* kind, const std::string& text, double ms) {
        std::printf("{\"stream\":\"%s\",\"gen\":%ld,\"at\":%zu,\"text\":%s,\"ms\":%.1f}\n", kind, gen, at,
                    jsonText(text).c_str(), ms);
        std::fflush(stdout);
    };
    // Hops of 10 ms, as in asr-live, so `at` is where the text really changed.
    auto push = [&](const int16_t* p, size_t n) {
        for (size_t i = 0; i < n; i += 160) {
            const size_t k = std::min<size_t>(160, n - i);
            const auto t = Clock::now();
            auto text = asr::oneLine(stream.push({p + i, k}));
            at += k;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            busy += ms;
            if (!text.empty() && text != shown) {
                shown = text;
                say("partial", text, ms);
            }
        }
    };
    std::printf("{\"ready\":true}\n");
    std::fflush(stdout);
    char kind;
    uint32_t size;
    std::vector<char> body;
    while (exactly(&kind, 1) && exactly(&size, 4) && size <= 4000000) {
        body.resize(size);
        if (size && !exactly(body.data(), size)) break;
        if (kind == 'P') {
            auto* p = reinterpret_cast<const int16_t*>(body.data());
            audio.insert(audio.end(), p, p + size / 2);
            push(p, size / 2);
        } else if ((kind == 'R' || kind == 'T') && size == 4) {
            uint32_t keep;
            std::memcpy(&keep, body.data(), 4);
            if (keep < audio.size()) audio.erase(audio.begin(), audio.end() - keep);
            if (kind == 'R') {
                stream.reset();
                ++gen;
                at = 0;
                shown.clear();
                push(audio.data(), audio.size());
            }
        } else if (kind == 'F') {
            const auto t = Clock::now();
            auto text = asr::oneLine(stream.finish());
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            busy += ms;
            say("final", text, ms);
            std::printf("{\"stream\":\"busy\",\"gen\":%ld,\"audio\":%zu,\"ms\":%.1f}\n", gen, at, busy);
            std::fflush(stdout);
            ++gen;
            at = 0;
            busy = 0;
            shown.clear();
            audio.clear();
        } else if (kind == 'Z') {
            stream.reset();
            gen = 0;
            at = 0;
            busy = 0;
            shown.clear();
            audio.clear();
            std::printf("{\"stream\":\"fresh\"}\n");
            std::fflush(stdout);
        }
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "stream-worker: %s\n", e.what());
    return 1;
}

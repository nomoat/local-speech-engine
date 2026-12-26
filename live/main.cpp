// asr-live drives the three models from one loop. It reads 16 kHz mono PCM as
// it arrives. The VAD scores every 10 ms and decides where an utterance begins
// and ends. While the utterance lasts, the streaming model writes its text. At
// its end, the second pass reads the same audio in a process of its own and
// gives the final text. The streaming text stays when the second pass is off,
// fails, takes too long or answers with a very different amount of text.
//
// The VAD never decides alone that nothing was said. The streaming model
// reads all audio, also while the VAD hears no speech. Text that it writes
// there opens an utterance too.
#include "streaming.h"
#include "desktop_data.h"
#include "text.h"
#include "vad.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern char** environ;

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kHop = vad::kHop;
// The onset rule looks at 48 scores. Start the utterance that far back, plus
// 200 ms, so the first syllable is in it.
constexpr size_t kLookback = (48 + 20) * kHop;
// The streaming model takes at most 48 seconds in one utterance. Speech with
// no long pause is cut earlier: after 30 seconds at the next 200 ms without
// speech, and at 47 seconds in any case.
constexpr size_t kLong = 30 * asr::kRate, kLongest = 47 * asr::kRate;
constexpr int kShortPause = 20;
// Outside an utterance the streaming model starts again after 8 seconds
// without text. It keeps the last 2 seconds: its text follows the speech by
// about one second, so a word that just began is in them.
constexpr size_t kIdle = 8 * asr::kRate, kKeep = 2 * asr::kRate;
// An utterance that the VAD does not hear ends when its text has not changed
// for 2 seconds. Past 30 seconds, 0.6 seconds are enough.
constexpr size_t kStill = 2 * asr::kRate, kShortStill = asr::kRate * 6 / 10;
constexpr char kDetectorDigest[] = "c00d039c310db7861994268c8349486d2a872ad5751376a959b75f3c3899b4b9";

// The repository. In the Voxt Local build: the Contents folder of the application.
fs::path home() {
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::vector<char> name(n);
    if (_NSGetExecutablePath(name.data(), &n)) throw std::runtime_error("cannot locate executable");
    return fs::canonical(name.data()).parent_path().parent_path();
}

#ifdef VOXT_LOCAL
// Only the model directory crosses the boundary from the app to its helper.
fs::path modelDirectory(const fs::path&) {
    if (auto* model = std::getenv("ASR_MODEL"); model && *model) return model;
    throw std::runtime_error("missing model directory. Run the Voxt Local installer");
}
fs::path detectorPath(const fs::path& root) {
    return modelDirectory(root) / "vad/model.safetensors";
}
std::vector<std::string> recognizer(const fs::path& root) {
    const auto folder = root / "Resources/SecondPass";
    return {(folder / "python/bin/voxt-second-pass").string(), "-I", "-B", (folder / "nonstream/serve.py").string()};
}
#else
fs::path modelDirectory(const fs::path& root) {
    if (auto* model = std::getenv("ASR_MODEL"); model && *model) return model;
    if (auto* assets = std::getenv("ASR_ASSETS"); assets && *assets)
        return fs::path(assets) / "model";
    return root / "assets/model";
}
fs::path detectorPath(const fs::path& root) {
    if (auto* file = std::getenv("ASR_VAD_WEIGHTS"); file && *file) return file;
    return root / "vad/weights/model.safetensors";
}
std::vector<std::string> recognizer(const fs::path& root) {
    return {(root / "nonstream/.venv/bin/python").string(), "-P", (root / "nonstream/serve.py").string()};
}
#endif

// vad.cpp reads tensors at fixed offsets, so accept only the file it was written for.
std::shared_ptr<const uint8_t> detectorWeights(const fs::path& file) {
    std::shared_ptr<uint8_t[]> data(new uint8_t[vad::kWeightBytes + 1]);
    std::ifstream stream(file, std::ios::binary);
    stream.read(reinterpret_cast<char*>(data.get()), vad::kWeightBytes + 1);
    if (!stream.eof() || size_t(stream.gcount()) != vad::kWeightBytes)
        throw std::runtime_error("cannot read the VAD weights: " + file.string());
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.get(), CC_LONG(vad::kWeightBytes), digest);
    char text[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) std::snprintf(text + 2 * i, 3, "%02x", digest[i]);
    if (std::string_view(text) != kDetectorDigest)
        throw std::runtime_error("unexpected VAD weights: " + file.string());
    return {data, data.get()};
}

// The main speech and silence windows. Speech begins when half of the
// last 48 scores are speech. It ends when 92.5% of the last 208 are not.
class Decisions {
    std::deque<bool> flags;
    int matches = 0;

public:
    bool active = false;

    // True when this score changes the state.
    bool push(float probability) {
        const int length = active ? 208 : 48;
        const int needed = int(std::ceil(length * (active ? .925 : .5)));
        const bool match = (probability >= .5f) != active;
        flags.push_back(match);
        matches += match;
        if (int(flags.size()) > length) {
            matches -= flags.front();
            flags.pop_front();
        }
        if (int(flags.size()) < length || matches < needed) return false;
        active = !active;
        flags.clear();
        matches = 0;
        return true;
    }
};

std::string jsonText(std::string_view text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += char(c);
        } else if (c < 0x20) {
            char escape[8];
            std::snprintf(escape, sizeof escape, "\\u%04x", c);
            out += escape;
        } else {
            out += char(c);
        }
    }
    return out + '"';
}

// One answer of the second pass: a JSON object on one line.
struct Answer {
    bool ready = false;
    std::optional<long> id;
    std::optional<std::string> text, error;
};

class Reader {
    std::string_view s;
    size_t i = 0;

    void space() {
        while (i < s.size() && std::strchr(" \t\r\n", s[i])) ++i;
    }
    bool take(char c) {
        space();
        if (i >= s.size() || s[i] != c) return false;
        ++i;
        return true;
    }
    bool hex(uint32_t& value) {
        if (i + 4 > s.size()) return false;
        value = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (digit < 0) return false;
            value = value * 16 + uint32_t(digit);
        }
        return true;
    }
    static void append(std::string& out, uint32_t c) {
        if (c < 0x80) {
            out += char(c);
        } else if (c < 0x800) {
            out += char(0xc0 | c >> 6);
            out += char(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            out += char(0xe0 | c >> 12);
            out += char(0x80 | (c >> 6 & 0x3f));
            out += char(0x80 | (c & 0x3f));
        } else {
            out += char(0xf0 | c >> 18);
            out += char(0x80 | (c >> 12 & 0x3f));
            out += char(0x80 | (c >> 6 & 0x3f));
            out += char(0x80 | (c & 0x3f));
        }
    }
    bool string(std::string& out) {
        if (!take('"')) return false;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i >= s.size()) return false;
            switch (char escape = s[i++]) {
            case 'n': out += '\n'; break;
            case 't': out += '\t'; break;
            case 'r': out += '\r'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'u': {
                uint32_t high, low;
                if (!hex(high)) return false;
                if (high >= 0xd800 && high < 0xdc00) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
                    i += 2;
                    if (!hex(low) || low < 0xdc00 || low > 0xdfff) return false;
                    high = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
                }
                append(out, high);
                break;
            }
            default: out += escape;
            }
        }
        return false;
    }
    // Any value that this program does not read.
    bool skip() {
        space();
        if (i >= s.size()) return false;
        std::string ignored;
        if (s[i] == '"') return string(ignored);
        if (s[i] != '{' && s[i] != '[') {
            while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
            return true;
        }
        for (int depth = 0; i < s.size();) {
            char c = s[i];
            if (c == '"') {
                if (!string(ignored)) return false;
                continue;
            }
            ++i;
            if (c == '{' || c == '[') ++depth;
            if ((c == '}' || c == ']') && --depth == 0) return true;
        }
        return false;
    }

public:
    explicit Reader(std::string_view line) : s(line) {}

    std::optional<Answer> answer() {
        Answer result;
        if (!take('{')) return {};
        if (take('}')) return result;
        do {
            std::string key, value;
            if (!string(key) || !take(':')) return {};
            if (key == "text" || key == "error") {
                if (!string(value)) return {};
                (key == "text" ? result.text : result.error) = std::move(value);
            } else {
                space();
                size_t begin = i;
                if (!skip()) return {};
                auto token = s.substr(begin, i - begin);
                if (key == "ready") result.ready = token.starts_with("true");
                if (key == "id") result.id = std::strtol(std::string(token).c_str(), nullptr, 10);
            }
        } while (take(','));
        if (!take('}')) return {};
        return result;
    }
};

// Letters and digits, as the app counts them: everything but spaces, controls
// and punctuation.
int letters(std::string_view text) {
    int count = 0;
    for (size_t i = 0; i < text.size();) {
        unsigned char a = text[i];
        size_t width = a < 0x80 ? 1 : a < 0xe0 ? 2 : a < 0xf0 ? 3 : 4;
        uint32_t c = a < 0x80 ? a : a & (0xff >> (width + 1));
        for (size_t j = 1; j < width && i + j < text.size(); ++j) c = c << 6 | (text[i + j] & 0x3f);
        i += width;
        if (c < 0x80)
            count += std::isalnum(int(c)) != 0;
        else if (!(c <= 0xbf || c == 0xd7 || c == 0xf7 || (c >= 0x2000 && c <= 0x206f) ||
                   (c >= 0x3000 && c <= 0x303f) || (c >= 0xfe30 && c <= 0xfe6f) || (c >= 0xff00 && c <= 0xff0f) ||
                   (c >= 0xff1a && c <= 0xff20) || (c >= 0xff3b && c <= 0xff40) || (c >= 0xff5b && c <= 0xff65)))
            ++count;
    }
    return count;
}

// The second pass can leave out or invent text. Take its answer only when it
// has about as much text as the streaming model heard.
bool comparable(std::string_view streaming, std::string_view polished) {
    int before = letters(streaming), after = letters(polished);
    return before > 0 && after > 0 && after <= 2 * before + 4 && before <= 2 * after + 4;
}

// nonstream/serve.py as a child process. Only anonymous pipes carry audio and
// text. Nothing here blocks: frames wait in a buffer until the pipe takes them.
class SecondPass {
    std::vector<std::string> command; // The program and its arguments.
    pid_t pid = -1;
    int in = -1, out = -1;
    std::string outbound, inbound;
    size_t sent = 0;

    void close() {
        if (in >= 0) ::close(in);
        if (out >= 0) ::close(out);
        in = out = -1;
        outbound.clear();
        inbound.clear();
        sent = 0;
        ready = false;
    }

public:
    bool ready = false;
    bool usable; // False once it failed before it was ready.
    Clock::time_point started;

    explicit SecondPass(std::vector<std::string> program) : command(std::move(program)), usable(!command.empty()) {}
    ~SecondPass() { stop(false); }

    bool alive() const { return pid > 0; }
    bool waiting() const { return alive() && sent < outbound.size(); }
    int readable() const { return out; }
    int writable() const { return in; }

    void start() {
        if (alive() || !usable) return;
        int request[2], reply[2];
        if (pipe(request) || pipe(reply)) throw std::runtime_error("cannot create pipes");
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_adddup2(&actions, request[0], 0);
        posix_spawn_file_actions_adddup2(&actions, reply[1], 1);
        for (int fd : {request[0], request[1], reply[0], reply[1]}) posix_spawn_file_actions_addclose(&actions, fd);
        std::vector<char*> arguments;
        for (auto& argument : command) arguments.push_back(argument.data());
        arguments.push_back(nullptr);
        int error = posix_spawn(&pid, arguments[0], &actions, nullptr, arguments.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        ::close(request[0]);
        ::close(reply[1]);
        if (error) {
            ::close(request[1]);
            ::close(reply[0]);
            pid = -1;
            usable = false;
            return;
        }
        in = request[1];
        out = reply[0];
        for (int fd : {in, out}) {
            fcntl(fd, F_SETFD, FD_CLOEXEC);
            fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
        }
        started = Clock::now();
    }

    // Lets the child finish what it has when asked to. Never waits long.
    void stop(bool kill) {
        if (!alive()) return;
        if (kill) ::kill(pid, SIGKILL);
        if (in >= 0) ::close(in);
        in = -1;
        for (int i = 0; i < 20 && waitpid(pid, nullptr, WNOHANG) == 0; ++i) usleep(50'000);
        if (waitpid(pid, nullptr, WNOHANG) == 0) {
            ::kill(pid, SIGKILL);
            waitpid(pid, nullptr, 0);
        }
        pid = -1;
        if (!ready) usable = false;
        close();
    }

    void frame(char kind, std::string_view payload = {}) {
        if (!alive()) return;
        uint32_t size = uint32_t(payload.size());
        outbound += kind;
        outbound.append(reinterpret_cast<const char*>(&size), sizeof size);
        outbound.append(payload);
        flush();
    }

    void flush() {
        while (alive() && sent < outbound.size()) {
            ssize_t n = write(in, outbound.data() + sent, outbound.size() - sent);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno != EAGAIN) stop(true);
                return;
            }
            sent += size_t(n);
        }
        if (sent == outbound.size()) {
            outbound.clear();
            sent = 0;
        }
    }

    // Complete lines that have arrived. Stops the child when its pipe closed.
    std::vector<std::string> lines() {
        std::vector<std::string> result;
        char block[4096];
        bool closed = false;
        while (alive() && !closed) {
            ssize_t n = read(out, block, sizeof block);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && errno == EAGAIN) break;
            if (n <= 0)
                closed = true;
            else
                inbound.append(block, size_t(n));
        }
        for (size_t end; (end = inbound.find('\n')) != std::string::npos; inbound.erase(0, end + 1))
            result.push_back(inbound.substr(0, end));
        if (closed) stop(true);
        return result;
    }
};

struct Options {
    std::vector<std::string> hotwords;
    std::string secondPass, weights;
    bool useSecondPass = true, plain = false;
    double timeout = 10;
    std::string input = "-";
};

class Driver {
    struct Waiting {
        long id;
        std::string streaming;
        Clock::time_point ended;
    };

    const Options& options;
    vad::Detector detector;
    asr::Stream stream;
    SecondPass worker;
    Decisions decisions;

    // `spoken`: the audio that the streaming model has read since it last
    // started. Inside an utterance, the audio of the utterance.
    std::vector<int16_t> hop, batch, spoken;
    std::vector<float> scores;
    std::string preview, words;
    std::deque<Waiting> waiting;
    Clock::time_point lastAnswer = Clock::now();
    size_t position = 0, begun = 0;
    size_t changedAt = 0; // Where the text of the utterance last changed.
    long sentence = 0;
    bool speaking = false, polishing = false;
    int quiet = 0; // Scores without speech in a row.

    static double seconds(size_t samples) { return double(samples) / asr::kRate; }

    void print(const std::string& line) {
        std::fputs(line.c_str(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }

    void final(long id, const std::string& text, const char* source, const char* reason, Clock::time_point ended) {
        if (options.plain) {
            if (!text.empty()) print(text);
            return;
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - ended).count();
        std::string line = "{\"event\":\"final\",\"sentence\":" + std::to_string(id) + ",\"text\":" + jsonText(text) +
                           ",\"source\":\"" + source + "\"";
        if (reason) line += std::string(",\"reason\":\"") + reason + "\"";
        print(line + ",\"ms\":" + std::to_string(ms) + "}");
    }

    void keepStreaming(const char* reason) {
        for (auto& item : waiting) final(item.id, item.streaming, "streaming", reason, item.ended);
        waiting.clear();
    }

    void flushBatch() {
        if (!polishing || batch.empty()) return;
        worker.frame('A', {reinterpret_cast<const char*>(batch.data()), batch.size() * sizeof(int16_t)});
        batch.clear();
    }

    // Gives the second pass the utterance from its start: at the beginning, and
    // again after its process was replaced in the middle of the utterance.
    void polish() {
        batch.clear();
        worker.start();
        polishing = worker.alive();
        if (!polishing) return;
        worker.frame('S', "{\"id\":" + std::to_string(sentence) + ",\"hotwords\":[" + words + "]}");
        const size_t step = size_t(asr::kRate) * 10;
        for (size_t at = 0; at < spoken.size(); at += step)
            worker.frame('A', {reinterpret_cast<const char*>(spoken.data() + at),
                               std::min(step, spoken.size() - at) * sizeof(int16_t)});
    }

    // An utterance opens: the VAD heard speech, or the streaming model wrote
    // text where the VAD heard none. `spoken` holds its audio so far.
    void open(const char* by) {
        speaking = true;
        begun = position - spoken.size();
        changedAt = position;
        ++sentence;
        if (!options.plain) {
            char start[32];
            std::snprintf(start, sizeof start, "%.2f", seconds(begun));
            print("{\"event\":\"begin\",\"sentence\":" + std::to_string(sentence) + ",\"start\":" + start +
                  ",\"by\":\"" + by + "\"}");
        }
        polish();
    }

    void show(std::string text) {
        if (text.empty() || text == preview) return;
        preview = std::move(text);
        changedAt = position;
        if (!speaking) {
            // The speech is in the last moments. The audio before them is not part of it.
            if (spoken.size() > kKeep) spoken.erase(spoken.begin(), spoken.end() - kKeep);
            open("text");
        }
        if (!options.plain)
            print("{\"event\":\"partial\",\"sentence\":" + std::to_string(sentence) + ",\"text\":" + jsonText(preview) + "}");
    }

    void feed(std::span<const int16_t> samples) {
        spoken.insert(spoken.end(), samples.begin(), samples.end());
        if (polishing) {
            batch.insert(batch.end(), samples.begin(), samples.end());
            if (batch.size() >= size_t(asr::kRate / 10)) flushBatch();
        }
        show(asr::oneLine(stream.push(samples)));
    }

    // Outside an utterance: the streaming model starts again and reads only
    // the last `keep` samples.
    void rewind(size_t keep, const char* opens = nullptr) {
        spoken.erase(spoken.begin(), spoken.end() - std::min(keep, spoken.size()));
        stream.reset();
        preview.clear();
        if (opens) open(opens);
        show(asr::oneLine(stream.push(spoken)));
    }

    void close(std::string text, const char* reason) {
        speaking = false;
        auto now = Clock::now();
        if (!options.plain) {
            char times[64];
            std::snprintf(times, sizeof times, "\"start\":%.2f,\"end\":%.2f", seconds(begun), seconds(position));
            print("{\"event\":\"end\",\"sentence\":" + std::to_string(sentence) + "," + times + ",\"text\":" +
                  jsonText(text) + ",\"reason\":\"" + reason + "\"}");
        }
        if (!polishing) {
            final(sentence, text, "streaming", options.useSecondPass ? "unavailable" : nullptr, now);
        } else if (text.empty()) {
            // Noise can open an utterance. Do not ask the second pass to put words into it.
            batch.clear();
            worker.frame('C');
            final(sentence, text, "streaming", "empty", now);
        } else {
            flushBatch();
            worker.frame('E');
            waiting.push_back({sentence, std::move(text), now});
        }
        polishing = false;
        spoken.clear();
        preview.clear();
    }

    // The streaming model then starts again by itself, outside an utterance.
    void end(const char* reason) { close(asr::oneLine(stream.finish()), reason); }

    void answer(const std::string& line) {
        auto parsed = Reader(line).answer();
        if (!parsed) return;
        if (parsed->ready) {
            worker.ready = true;
            lastAnswer = Clock::now();
            return;
        }
        if (!parsed->id) {
            std::fprintf(stderr, "asr-live: second pass: %s\n", parsed->error.value_or("unexpected answer").c_str());
            return;
        }
        // Each utterance gets one answer, in order. An answer for a later one
        // means the earlier ones were lost.
        while (!waiting.empty() && waiting.front().id < *parsed->id) {
            final(waiting.front().id, waiting.front().streaming, "streaming", "failed", waiting.front().ended);
            waiting.pop_front();
        }
        if (waiting.empty() || waiting.front().id != *parsed->id) return;
        auto item = std::move(waiting.front());
        waiting.pop_front();
        lastAnswer = Clock::now();
        if (parsed->error) {
            std::fprintf(stderr, "asr-live: second pass: %s\n", parsed->error->c_str());
            final(item.id, item.streaming, "streaming", "failed", item.ended);
        } else if (!comparable(item.streaming, parsed->text.value_or(""))) {
            final(item.id, item.streaming, "streaming", "rejected", item.ended);
        } else {
            final(item.id, asr::oneLine(*parsed->text), "second-pass", nullptr, item.ended);
        }
    }

    // The child works on one utterance at a time, so the clock of the first
    // one in line starts when the one before it was answered.
    Clock::time_point deadline() const {
        auto from = std::max(waiting.front().ended, worker.ready ? lastAnswer : worker.started);
        return from + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(options.timeout));
    }

    void serve() {
        bool wasAlive = worker.alive();
        for (auto& line : worker.lines()) answer(line);
        if (wasAlive && !worker.alive()) {
            if (!worker.usable) std::fputs("asr-live: the second pass did not start. Keeping the streaming text.\n", stderr);
            keepStreaming("failed");
            if (speaking) polish();
        }
        if (!waiting.empty() && worker.alive() && Clock::now() >= deadline()) {
            worker.stop(true);
            keepStreaming("timeout");
            if (speaking) polish();
        }
    }

    // The input ended. The text of a short word in the last moments comes
    // out only now, so it still becomes an utterance.
    void closeInput() {
        if (speaking) return end("eof");
        if (spoken.empty()) return;
        auto text = asr::oneLine(stream.finish());
        if (text.empty()) return;
        open("text");
        close(std::move(text), "eof");
    }

    void process(std::span<const int16_t> samples) {
        for (int16_t sample : samples) {
            hop.push_back(sample);
            if (int(hop.size()) < kHop) continue;
            position += hop.size();
            scores.clear();
            detector.push(hop, scores);
            bool changed = false;
            for (float score : scores) {
                changed |= decisions.push(score);
                quiet = score < .5f ? quiet + 1 : 0;
            }
            feed(hop);
            const size_t still = position - changedAt;
            if (!speaking) {
                // The VAD heard speech: the utterance starts just before this point.
                if (changed && decisions.active) rewind(kLookback, "vad");
                else if (spoken.size() >= kIdle) rewind(kKeep);
            } else if (changed && !decisions.active && still >= kShortStill) {
                end("pause");
            } else if (!decisions.active && still >= kStill) {
                // The VAD does not hear this speech, or it found a pause
                // while the text was still growing.
                end("still");
            } else if (stream.needsBoundary() || spoken.size() >= kLongest ||
                       (spoken.size() >= kLong && (decisions.active ? quiet >= kShortPause : still >= kShortStill))) {
                // The speech goes on. Its next text opens a new utterance.
                end("limit");
            }
            hop.clear();
        }
    }

public:
    Driver(const Options& o, const asr::Model& model, std::shared_ptr<const uint8_t> weights,
           std::vector<std::string> command)
        : options(o), detector(std::move(weights)), stream(model), worker(std::move(command)) {
        for (auto& word : options.hotwords) words += (words.empty() ? "" : ",") + jsonText(word);
        worker.start();
        if (!options.plain)
            print(std::string("{\"event\":\"ready\",\"second_pass\":") + (worker.alive() ? "true" : "false") + "}");
    }

    int run(int input) {
        std::vector<int16_t> block(2048);
        size_t held = 0; // Bytes of an incomplete sample at the start of the block.
        bool open = true;
        while (open || !waiting.empty()) {
            pollfd fds[3];
            int count = 0, audio = -1, replies = -1, requests = -1;
            if (open) fds[audio = count++] = {input, POLLIN, 0};
            if (worker.alive()) {
                fds[replies = count++] = {worker.readable(), POLLIN, 0};
                if (worker.waiting()) fds[requests = count++] = {worker.writable(), POLLOUT, 0};
            }
            if (!count) {
                keepStreaming("failed");
                break;
            }
            int wait = -1;
            if (!waiting.empty() && worker.alive()) {
                auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline() - Clock::now()).count();
                wait = int(std::clamp<long long>(left, 0, 60'000));
            }
            if (poll(fds, nfds_t(count), wait) < 0 && errno != EINTR) throw std::runtime_error("cannot wait for input");
            if (requests >= 0 && fds[requests].revents) worker.flush();
            if (replies >= 0 && fds[replies].revents) serve();
            if (audio >= 0 && fds[audio].revents) {
                auto* bytes = reinterpret_cast<char*>(block.data());
                ssize_t n = read(input, bytes + held, block.size() * sizeof(int16_t) - held);
                if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
                if (n <= 0) {
                    open = false;
                    closeInput();
                } else {
                    size_t total = held + size_t(n);
                    process({block.data(), total / 2});
                    held = total % 2;
                    if (held) bytes[0] = bytes[total - 1];
                }
            }
            serve();
        }
        return 0;
    }
};

[[noreturn]] void usage() {
    std::fputs("usage: asr-live [--hotword <word>]... [--text] [--no-second-pass]\n"
               "                [--second-pass-weights <folder>] [--second-pass <command>]\n"
               "                [--second-pass-timeout <seconds>] [input.pcm | -]\n"
               "Reads headerless 16 kHz mono signed 16-bit little-endian PCM, from stdin by default.\n",
               stderr);
    std::exit(2);
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    bool named = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view argument = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) usage();
            return argv[i];
        };
        if (argument == "--hotword") options.hotwords.push_back(value());
        else if (argument == "--text") options.plain = true;
        else if (argument == "--no-second-pass") options.useSecondPass = false;
        else if (argument == "--second-pass") options.secondPass = value();
        else if (argument == "--second-pass-weights") options.weights = value();
        else if (argument == "--second-pass-timeout") options.timeout = std::atof(value().c_str());
        else if (argument == "-" || !argument.starts_with("-")) {
            if (named) usage();
            named = true;
            options.input = argument;
        } else usage();
    }
    if (!(options.timeout > 0)) usage();
    try {
        signal(SIGPIPE, SIG_IGN);
        const auto root = home();
        std::vector<std::string> command;
        if (options.useSecondPass) {
            if (!options.secondPass.empty()) {
                command = {"/bin/sh", "-c", "exec " + options.secondPass};
            } else if (command = recognizer(root); !fs::exists(command.front()) || !fs::exists(command.back())) {
                command.clear();
                std::fputs("asr-live: no second pass here (run nonstream/setup.sh). Keeping the streaming text.\n", stderr);
            } else if (!options.weights.empty()) {
                command.insert(command.end(), {"--weights", options.weights});
            }
            setenv("HF_HUB_OFFLINE", "1", 1);
            setenv("TOKENIZERS_PARALLELISM", "false", 1);
        }
        int input = 0;
        if (options.input != "-" && (input = open(options.input.c_str(), O_RDONLY | O_CLOEXEC)) < 0)
            throw std::runtime_error("cannot open input: " + options.input);
        auto weights = detectorWeights(detectorPath(root));
        asr::Model model(asr::desktopData(modelDirectory(root)));
        return Driver(options, model, std::move(weights), std::move(command)).run(input);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "asr-live: %s\n", e.what());
        return 1;
    }
}

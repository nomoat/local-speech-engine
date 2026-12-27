// asr-remote: live/main.cpp with both recognizers behind one socket.
// The VAD, the pause rules, the acceptance check and the fallback to the streaming
// text run here, from live/driver.h. The server only recognizes the audio that it is told to.
// The text of a group comes back later than in the local driver. Its `at` position
// says where it belongs, so the pause rules still count from the right sample.
#include "text.h"
#include "vad.h"
#include <CommonCrypto/CommonDigest.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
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
namespace asr {
constexpr int kRate = 16000;
}
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
namespace {
#include "../../live/driver.h"
struct Answer {
    bool ready = false;
    std::optional<long> id, gen, pong;
    std::optional<std::string> text, error, stream, second;
    size_t at = 0;
    double ms = 0;
};
class Reader : JsonLine {
public:
    using JsonLine::JsonLine;
    std::optional<Answer> answer() {
        Answer r;
        if (!take('{')) return {};
        if (take('}')) return r;
        do {
            std::string key, value;
            if (!string(key) || !take(':')) return {};
            space();
            if (i < s.size() && s[i] == '"') {
                if (!string(value)) return {};
                if (key == "text")
                    r.text = value;
                else if (key == "error")
                    r.error = value;
                else if (key == "stream")
                    r.stream = value;
                else if (key == "second")
                    r.second = value;
            } else {
                const size_t begin = i;
                if (!skip()) return {};
                const std::string token(s.substr(begin, i - begin));
                const double n = std::strtod(token.c_str(), nullptr);
                if (key == "ready")
                    r.ready = token.starts_with("true");
                else if (key == "id")
                    r.id = long(n);
                else if (key == "gen")
                    r.gen = long(n);
                else if (key == "at")
                    r.at = size_t(n);
                else if (key == "ms")
                    r.ms = n;
                else if (key == "pong")
                    r.pong = long(n);
            }
        } while (take(','));
        if (!take('}')) return {};
        return r;
    }
};

class Link {
    int fd = -1;
    std::string outbound, inbound, token;
    int port;

public:
    Link(int p, std::string t) : token(std::move(t)), port(p) {}
    bool up() const { return fd >= 0; }
    int handle() const { return fd; }
    bool waiting() const { return up() && !outbound.empty(); }
    void drop() {
        if (up()) ::close(fd);
        fd = -1;
        outbound.clear();
        inbound.clear();
    }
    bool open() {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(uint16_t(port));
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a)) {
            drop();
            return false;
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        fcntl(fd, F_SETFL, O_NONBLOCK);
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        frame('H', token);
        return true;
    }
    void frame(char kind, std::string_view body = {}) {
        if (!up()) return;
        uint32_t n = uint32_t(body.size());
        outbound += kind;
        outbound.append(reinterpret_cast<char*>(&n), 4);
        outbound.append(body);
    }
    void keep(char kind, size_t samples) {
        uint32_t n = uint32_t(samples);
        frame(kind, {reinterpret_cast<char*>(&n), 4});
    }
    void audio(const int16_t* p, size_t n) {
        for (size_t at = 0; at < n; at += 160000)
            frame('P', {reinterpret_cast<const char*>(p + at), std::min<size_t>(160000, n - at) * 2});
    }
    void flush() {
        while (waiting()) {
            ssize_t n = send(fd, outbound.data(), outbound.size(), 0);
            if (n > 0)
                outbound.erase(0, size_t(n));
            else if (errno == EAGAIN)
                return;
            else if (errno != EINTR)
                return drop();
        }
    }
    std::vector<std::string> lines() {
        std::vector<std::string> r;
        char b[8192];
        bool gone = false;
        while (up()) {
            ssize_t n = recv(fd, b, sizeof b, 0);
            if (n > 0)
                inbound.append(b, size_t(n));
            else if (n < 0 && errno == EINTR)
                continue;
            else {
                gone = !(n < 0 && errno == EAGAIN);
                break;
            }
        }
        for (size_t e; (e = inbound.find('\n')) != std::string::npos; inbound.erase(0, e + 1))
            r.push_back(inbound.substr(0, e));
        if (gone) drop();
        return r;
    }
};
struct Options {
    std::vector<std::string> hotwords;
    int port = 0;
    std::string token, vad;
    double timeout = 10;
};

class Driver {
    // A sentence that ended here. The audio stays until its final text is printed.
    struct Waiting {
        long id, gen;
        std::vector<int16_t> audio;
        std::string preview;
        double start, end;
        std::string reason;
        bool tail;
        Clock::time_point ended;
        std::optional<std::string> streaming;
        std::optional<Answer> second;
        double streamMs = 0, secondMs = 0;
        int tries = 0;
    };
    const Options& options;
    vad::Detector detector;
    Link link;
    Decisions decisions;
    std::vector<int16_t> hop, spoken;
    std::vector<float> scores;
    std::string preview, words;
    std::deque<Waiting> waiting;
    Clock::time_point last = Clock::now(), retry{}, pinged{};
    size_t position = 0, begun = 0, changedAt = 0, origin = 0; // origin: position of the first sample of this start.
    long sentence = 0, gen = 0;
    bool speaking = false, announced = false;
    int quiet = 0;
    std::vector<double> trips;
    std::vector<Clock::time_point> sentPings;

    static double seconds(size_t n) { return double(n) / asr::kRate; }
    static double since(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    static std::string number(double v, int digits = 0) {
        char b[32];
        std::snprintf(b, sizeof b, "%.*f", digits, v);
        return b;
    }
    void print(const std::string& s) {
        std::fputs(s.c_str(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }

    void final(const Waiting& w, const std::string& text, const char* source, const char* reason, double server) {
        if (w.tail && text.empty()) return;
        print("{\"event\":\"final\",\"sentence\":" + std::to_string(w.id) + ",\"text\":" + jsonText(text) +
              ",\"source\":\"" + source + "\"" + (reason ? std::string(",\"reason\":\"") + reason + "\"" : "") +
              ",\"ms\":" + number(since(w.ended)) + ",\"server_stream_ms\":" + number(w.streamMs) +
              ",\"server_second_ms\":" + number(server) + ",\"second_ms\":" + number(w.secondMs) + "}");
        last = Clock::now();
    }
    // Prints the sentences that are complete, in order.
    void settle() {
        for (; !waiting.empty() && waiting.front().streaming; waiting.pop_front()) {
            const auto& w = waiting.front();
            const auto& text = *w.streaming;
            if (text.empty()) {
                final(w, text, "streaming", "empty", 0);
                continue;
            }
            if (!w.second) return;
            const auto& a = *w.second;
            if (a.error)
                final(w, text, "streaming", a.error == "timeout" ? "timeout" : "failed", 0);
            else if (!comparable(text, a.text.value_or("")))
                final(w, text, "streaming", "rejected", a.ms);
            else
                final(w, asr::oneLine(*a.text), "second-pass", nullptr, a.ms);
        }
    }
    void begin(long id) { link.frame('S', "{\"id\":" + std::to_string(id) + ",\"hotwords\":[" + words + "]}"); }
    void open(const char* by) {
        speaking = true;
        begun = position - spoken.size();
        changedAt = position;
        ++sentence;
        print("{\"event\":\"begin\",\"sentence\":" + std::to_string(sentence) +
              ",\"start\":" + number(seconds(begun), 2) + ",\"by\":\"" + by + "\"}");
        begin(sentence);
    }
    void show(const std::string& text, size_t at) {
        if (text.empty() || text == preview) return;
        preview = text;
        if (!speaking) {
            // Keep the two seconds before the change, not before its late arrival.
            const size_t keep = std::min(spoken.size(), kKeep + (position - at));
            spoken.erase(spoken.begin(), spoken.end() - ptrdiff_t(keep));
            link.keep('T', keep);
            open("text");
        }
        changedAt = at;
        print("{\"event\":\"partial\",\"sentence\":" + std::to_string(sentence) + ",\"text\":" + jsonText(preview) +
              ",\"at\":" + number(seconds(at), 2) + "}");
    }
    void rewind(size_t keep, const char* opens = nullptr) {
        keep = std::min(keep, spoken.size());
        spoken.erase(spoken.begin(), spoken.end() - ptrdiff_t(keep));
        origin = position - keep;
        preview.clear();
        ++gen;
        link.keep('R', keep);
        if (opens) open(opens);
    }
    void end(const char* reason, bool tail = false) {
        speaking = false;
        link.frame('F');
        waiting.push_back({sentence,
                           gen,
                           std::move(spoken),
                           preview,
                           seconds(begun),
                           seconds(position),
                           reason,
                           tail,
                           Clock::now(),
                           {},
                           {}});
        ++gen;
        spoken.clear();
        preview.clear();
        origin = position;
    }
    void answer(const std::string& line) {
        auto a = Reader(line).answer();
        if (!a) return;
        if (a->ready && !announced) {
            announced = true;
            last = Clock::now();
            return print("{\"event\":\"ready\",\"second_pass\":true}");
        }
        if (a->pong) {
            if (size_t(*a->pong) < sentPings.size()) trips.push_back(since(sentPings[size_t(*a->pong)]));
            return;
        }
        if (a->stream == "partial") {
            if (a->gen == gen) show(*a->text, origin + a->at);
        } else if (a->stream == "final") {
            for (auto& w : waiting)
                if (w.gen == *a->gen && !w.streaming) {
                    w.streaming = a->text;
                    w.streamMs = a->ms;
                    if (!w.tail || !a->text->empty())
                        print("{\"event\":\"end\",\"sentence\":" + std::to_string(w.id) +
                              ",\"start\":" + number(w.start, 2) + ",\"end\":" + number(w.end, 2) +
                              ",\"text\":" + jsonText(*a->text) + ",\"reason\":\"" + w.reason +
                              "\",\"ms\":" + number(since(w.ended)) + ",\"server_ms\":" + number(a->ms) + "}");
                }
        } else if (a->second) {
            for (auto& w : waiting)
                if (!w.second) {
                    w.second.emplace();
                    w.second->error = "failed";
                }
        } else if (a->id) {
            for (auto& w : waiting)
                if (w.id == *a->id && !w.second) {
                    w.second = a;
                    w.secondMs = since(w.ended);
                }
        }
        settle();
    }
    // Sends everything that has no final text yet to a new connection.
    void reconnect() {
        if (link.up() || since(retry) < 500) return;
        retry = Clock::now();
        if (!link.open()) return;
        std::fputs("asr-remote: connected\n", stderr);
        gen = 0;
        for (auto& w : waiting) {
            w.gen = gen++;
            w.streaming.reset();
            w.second.reset();
            link.audio(w.audio.data(), w.audio.size());
            begin(w.id);
            link.frame('F');
        }
        if (!spoken.empty()) {
            link.audio(spoken.data(), spoken.size());
            if (speaking) begin(sentence);
        }
    }
    void expire() {
        if (waiting.empty() || since(std::max(waiting.front().ended, last)) < options.timeout * 1000) return;
        auto& w = waiting.front();
        if (!w.streaming && ++w.tries < 4) { // The preview may lack the last words. Send the audio again instead.
            std::fputs("asr-remote: no text in time, sending the audio again\n", stderr);
            last = Clock::now();
            return link.drop();
        }
        const bool complete = w.streaming.has_value();
        w.second.emplace();
        w.second->error = "timeout";
        if (!complete) w.streaming = w.preview;
        link.frame('K');
        settle();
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
            spoken.insert(spoken.end(), hop.begin(), hop.end());
            link.audio(hop.data(), hop.size());
            const size_t still = position - changedAt;
            if (!speaking) {
                if (changed && decisions.active)
                    rewind(kLookback, "vad");
                else if (spoken.size() >= kIdle)
                    rewind(kKeep);
            } else if (changed && !decisions.active && still >= kShortStill)
                end("pause");
            else if (!decisions.active && still >= kStill)
                end("still");
            else if (spoken.size() >= kLongest ||
                     (spoken.size() >= kLong && (decisions.active ? quiet >= kShortPause : still >= kShortStill)))
                end("limit");
            hop.clear();
        }
    }

public:
    Driver(const Options& o, std::shared_ptr<const uint8_t> w)
        : options(o), detector(std::move(w)), link(o.port, o.token) {
        for (auto& h : o.hotwords) words += (words.empty() ? "" : ",") + jsonText(h);
    }
    int run() {
        std::vector<int16_t> block(2048);
        size_t held = 0;
        bool open = true;
        while (open || !waiting.empty()) {
            reconnect();
            link.flush();
            if (link.up() && since(pinged) > 1000) {
                pinged = Clock::now();
                link.frame('N', std::to_string(sentPings.size()));
                sentPings.push_back(pinged);
                link.flush();
            }
            pollfd fds[2];
            int n = 0, audio = -1, net = -1;
            if (open) fds[audio = n++] = {0, POLLIN, 0};
            if (link.up()) fds[net = n++] = {link.handle(), short(POLLIN | (link.waiting() ? POLLOUT : 0)), 0};
            if (poll(fds, nfds_t(n), 200) < 0 && errno != EINTR) throw std::runtime_error("cannot wait for input");
            if (net >= 0 && fds[net].revents) {
                for (auto& line : link.lines()) answer(line);
                if (!link.up()) std::fputs("asr-remote: connection lost, keeping the audio\n", stderr);
            }
            if (audio >= 0 && fds[audio].revents) {
                auto* bytes = reinterpret_cast<char*>(block.data());
                ssize_t k = read(0, bytes + held, block.size() * 2 - held);
                if (k <= 0) {
                    open = false;
                    if (speaking)
                        end("eof");
                    else if (!spoken.empty()) {
                        ++sentence;
                        begun = position - spoken.size();
                        begin(sentence);
                        end("eof", true);
                    }
                } else {
                    size_t total = held + size_t(k);
                    process({block.data(), total / 2});
                    held = total % 2;
                    if (held) bytes[0] = bytes[total - 1];
                }
                link.flush();
            }
            expire();
        }
        std::sort(trips.begin(), trips.end());
        if (!trips.empty())
            print("{\"event\":\"network\",\"round_trips\":" + std::to_string(trips.size()) +
                  ",\"min_ms\":" + number(trips.front(), 1) + ",\"median_ms\":" + number(trips[trips.size() / 2], 1) +
                  ",\"max_ms\":" + number(trips.back(), 1) + "}");
        return 0;
    }
};
} // namespace
int main(int argc, char** argv) try {
    Options o;
    signal(SIGPIPE, SIG_IGN);
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string_view k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--port")
            o.port = std::atoi(v);
        else if (k == "--token-file")
            std::getline(std::ifstream(v), o.token);
        else if (k == "--vad")
            o.vad = v;
        else if (k == "--hotword")
            o.hotwords.push_back(v);
        else if (k == "--timeout")
            o.timeout = std::atof(v);
        else
            throw std::runtime_error("unknown option");
    }
    if (!o.port || o.token.empty() || o.vad.empty()) {
        std::fputs("usage: asr-remote --port <n> --token-file <file> --vad <weights> [--hotword <word>]... [--timeout "
                   "<s>] < 16k-mono-s16le.pcm\n",
                   stderr);
        return 2;
    }
    return Driver(o, detectorWeights(o.vad)).run();
} catch (const std::exception& e) {
    std::fprintf(stderr, "asr-remote: %s\n", e.what());
    return 1;
}

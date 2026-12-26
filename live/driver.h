// The pause rules, the VAD file check and the text checks that both drivers use:
// live/main.cpp with the recognizers on this Mac, and linux/client/main.cpp with
// the recognizers on a server. Include it inside an unnamed namespace, after
// text.h, vad.h, CommonCrypto and the standard headers. asr::kRate must exist.
#pragma once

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

// Reads one JSON object. A driver adds the fields that it needs.
class JsonLine {
protected:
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
    explicit JsonLine(std::string_view line) : s(line) {}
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

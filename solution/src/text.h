#pragma once

#include <string>
#include <string_view>

namespace asr {

// A partial token at a segment boundary must not produce malformed stdout.
inline std::string oneLine(std::string_view s) {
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

} // namespace asr

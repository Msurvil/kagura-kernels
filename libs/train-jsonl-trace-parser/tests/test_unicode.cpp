#include "check.hpp"
#include "train_jsonl/json.hpp"

using namespace train_jsonl;

int main() {
    JsonParser parser;
    std::string decoded;
    const std::string emoji = "\xf0\x9f\x98\x83";
    auto obj = parser.parse(R"({"\u0061\u0062":"\u0000\b\t\r\n\f\\\"\/","\uD83D\uDE03":"\u20ac\u00E9\ud83d\ude03"})");
    check(obj);
    check(obj.get("ab").decode(decoded));
    check(decoded == std::string("\0\b\t\r\n\f\\\"/", 9));
    check(obj.get("ab").equals(decoded));
    check(obj.get("ab").string_chars() == 9);
    check(obj.get(emoji).decode(decoded));
    check(decoded == "\xe2\x82\xac\xc3\xa9" + emoji);
    check(obj.get(emoji).string_chars() == 3 && obj.string_chars() == 12);
    check(!obj.get(emoji).equals(decoded + "x"));
    check(!obj.decode(decoded));
    check(!obj.get("\\u0061\\u0062"));

    for (std::size_t prefix = 0; prefix < 64; ++prefix) {
        const auto pad = std::string(prefix, 'a');
        const auto text = "\"" + pad + emoji + "\\n\\\"\\\\" + std::string(65, 'z') + "\"";
        const auto value = parser.parse(text);
        check(value.string_chars() == prefix + 69);
        check(value.decode(decoded));
        check(decoded == pad + emoji + "\n\"\\" + std::string(65, 'z'));
        check(value.equals(decoded));
        for (int byte = 0; byte < 32; ++byte) {
            const auto bad = "\"" + pad + static_cast<char>(byte) + std::string(32, 'x') + "\"";
            check(!parser.parse(bad));
            check(parser.error().code == JsonError::control_character);
            check(parser.error().offset == prefix + 1);
        }
    }

    for (auto invalid : {"\x80", "\xc0\x80", "\xc1\xbf", "\xc2", "\xdf\x7f", "\xe0\x9f\x80",
                         "\xed\xa0\x80", "\xe2\x82", "\xf0\x8f\xbf\xbf", "\xf4\x90\x80\x80",
                         "\xf5\x80\x80\x80", "\xff", "\\u000x", "\\a", "\\u", "\\ud800",
                         "\\uDC00", "\\uD800\\u0041", "\\uD800\\uD800", "\\uD800x", "\\x20"}) {
        const auto input = std::string("\"") + invalid + "\"";
        check(!parser.parse(input));
    }
    for (auto valid : {"\x7f", "\xc2\x80", "\xdf\xbf", "\xe0\xa0\x80", "\xed\x9f\xbf",
                       "\xee\x80\x80", "\xef\xbf\xbf", "\xf0\x90\x80\x80", "\xf4\x8f\xbf\xbf",
                       "\\ud800\\udc00", "\\uDBFF\\uDFFF"}) {
        const auto input = std::string("\"") + valid + "\"";
        check(parser.parse(input).string_chars() == 1);
    }
}

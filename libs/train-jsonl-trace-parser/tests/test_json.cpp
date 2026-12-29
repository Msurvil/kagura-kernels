#include "check.hpp"
#include "train_jsonl/json.hpp"

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <limits>

using namespace train_jsonl;

int main() {
    JsonParser parser;
    parser.reserve(32, 8);
    auto root = parser.parse(" \n {\"\": [], \"a\": [null, true, false, {\"b\":-2.300e+04}], \"a\":42} \r");
    check(root.kind() == Kind::object);
    check(root.offset() == 3);
    check(root.raw().front() == '{' && root.raw().back() == '}');
    check(root.get("").kind() == Kind::array);
    check(root.get("a").kind() == Kind::array);
    check(!root.get("missing").get("x"));
    check(!root.get("missing").offset());
    const std::array kinds{Kind::null, Kind::boolean, Kind::boolean, Kind::object};
    std::size_t i = 0;
    for (auto item : root.get("a")) {
        check(i < kinds.size() && item.kind() == kinds[i++]);
        if (item.kind() == Kind::object) check(item.get("b").raw() == "-2.300e+04");
        check(item.raw_key().empty());
    }
    check(i == 4);
    i = 0;
    for (auto member : root) {
        if (i++ == 2) check(member.key_equals("a") && member.raw() == "42");
    }
    check(i == 3);

    for (auto text : {"0", "-0", "-0.0e-0", "12345", "1E+33", "1e9999999999999999999",
                      "true", "false", "null", "[{}, [[], {}]]", "\"\""})
        check(parser.parse(text).raw() == text);
    for (auto text : {"", "  ", "x", "01", "-01", ".4", "+1", "-.2", "-", "1.e2", "3.",
                      "1e", "1e+", "1e+-4", "NaN", "Infinity", "0xFF", "falsee", "nul", "True",
                      "[] []", "[1 2]", "[,]", "[null,]", "{'a':0}", "{a:1}", "{\"a\" 1}",
                      "{\"a\":}", "{\"a\":1,}", "[}", "{]", "/", "// comment", "\vnull", "\f1"}) {
        check(!parser.parse(text));
        check(parser.error().code != JsonError::none);
        check(parser.error().offset <= std::string_view(text).size());
    }
    check(parser.parse("null") && parser.error().code == JsonError::none);

    std::uint64_t u = 0;
    check(parser.parse("18446744073709551615").as_uint64(u));
    check(u == std::numeric_limits<std::uint64_t>::max());
    for (auto number : {"18446744073709551616", "-1", "2.5", "3e1", "\"42\"", "null"}) {
        check(!parser.parse(number).as_uint64(u));
        check(u == std::numeric_limits<std::uint64_t>::max());
    }

    // Exercise decimal spellings across all binary64 exponent ranges.
    constexpr auto sign = std::bit_cast<std::uint64_t>(-0.0);
    static_assert(sign == (std::uint64_t{1} << 63));
    std::uint64_t bits = 17;
    for (int sample = 0; sample < 20000; ++sample) {
        bits = bits * 6364136223846793005ULL + 1;
        const auto number = std::bit_cast<double>(bits);
        if (!std::isfinite(number)) continue;
        char buffer[64];
        const auto written = std::to_chars(buffer, buffer + sizeof(buffer), number);
        check(written.ec == std::errc{});
        const std::string_view input(buffer, static_cast<std::size_t>(written.ptr - buffer));
        const auto token = parser.parse(input);
        check(token.kind() == Kind::number && token.raw() == input);
        double decoded;
        const auto read = std::from_chars(token.raw().data(), written.ptr, decoded);
        check(read.ec == std::errc{} && read.ptr == written.ptr);
        check(std::bit_cast<std::uint64_t>(decoded) == bits);
    }
}

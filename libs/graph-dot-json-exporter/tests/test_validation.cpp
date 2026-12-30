#include "support.hpp"

#include <limits>

int main() {
    const ge::Edge dangling[] = {{0, 0}};
    test::reject({"empty", {}, dangling}, ge::Error::invalid_endpoint);
    ge::Edge edges[] = {{0, 1}, {2, 0}};
    test::reject({"bad", test::nodes, edges}, ge::Error::invalid_endpoint);
    edges[1] = {0, (std::numeric_limits<std::size_t>::max)()};
    test::reject({"bad", test::nodes, edges}, ge::Error::invalid_endpoint);

    constexpr std::string_view invalid[] = {
        "\x80", "\xc0\x80", "\xc1\xbf", "\xc2", "\xc2X", "\xe0\x9f\xbf",
        "\xe2\x82", "\xed\xa0\x80", "\xef\xbf\x41", "\xf0\x8f\xbf\xbf",
        "\xf0\x90\x80", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xff"
    };
    for (const auto text : invalid) {
        test::reject({text, {}, {}}, ge::Error::invalid_utf8);
        ge::Node nodes[] = {{"valid", "op"}, {text, "op"}};
        test::reject({"g", nodes, {}}, ge::Error::invalid_utf8);
        nodes[1] = {"valid", text};
        test::reject({"g", nodes, {}}, ge::Error::invalid_utf8);
    }

    constexpr auto invalid_format = static_cast<ge::Format>(99);
    char buffer[] = {'!'};
    test::require(ge::measure({}, invalid_format).error == ge::Error::invalid_format);
    test::require(ge::serialize({}, invalid_format, buffer).error == ge::Error::invalid_format);
    test::require(buffer[0] == '!');
    return 0;
}

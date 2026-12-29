#include "support.hpp"

#include <iomanip>
#include <locale>

namespace fx {
struct Comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};
} // namespace fx

int main() {
    std::vector<fx::Safe> a, b;
    for (int i = 12; i >= 0; --i) {
        const auto name = std::string("layer") + static_cast<char>('A' + i);
        a.push_back({name, "F32", {1}, fx::floats({0})});
        b.push_back({name, "F32", {1}, fx::floats({static_cast<float>(i) + 0.5f})});
    }
    const auto ranked = fx::diff(fx::safe(a), fx::safe(b));
    CHECK(ranked.top.size() == 10);
    for (std::size_t i = 0; i < 10; ++i) CHECK(ranked.top[i] == 12 - i);
    std::ostringstream json;
    json.imbue(std::locale(std::locale::classic(), new fx::Comma));
    json << std::hex << std::fixed;
    ggdiff::write_json(json, ranked);
    CHECK(json.str().find("\"top_10\":[{\"name\":\"layerM\"") != std::string::npos);
    CHECK(json.str().find("\"rmse\":12.5,") != std::string::npos);
    CHECK(json.str().find("\"sqnr_db\":\"-inf\"") != std::string::npos);
    CHECK(json.str().find("\"max_samples\":4096") != std::string::npos);

    const auto one = fx::gguf({
        {"|x<\n\"\\", 0, {1}, fx::floats({2})}, {"c", 0, {1}, fx::floats({2})},
        {"a", 0, {1}, fx::floats({1})}, {"b", 0, {1}, fx::floats({2})}
    });
    const auto two = fx::gguf({
        {"|x<\n\"\\", 0, {1}, fx::floats({2})}, {"c", 0, {1}, fx::floats({1})},
        {"a", 0, {1}, fx::floats({std::numeric_limits<float>::quiet_NaN()})},
        {"b", 0, {1}, fx::floats({1})}
    });
    const auto r = fx::diff(one, two);
    CHECK(!r.passed() && r.top == std::vector<std::size_t>({0, 1, 2}));
    std::ostringstream output, md;
    ggdiff::write_json(output, r);
    ggdiff::write_markdown(md, r);
    constexpr auto escaped = R"(|x<\u000a\"\\)";
    CHECK(output.str().find(escaped) != std::string::npos);
    CHECK(output.str().find("\"sqnr_db\":\"+inf\"") != std::string::npos);
    CHECK(output.str().find("\"rmse\":null") != std::string::npos);
    CHECK(md.str().find("&#124;x&#60;\\u000a") != std::string::npos);
    CHECK(md.str().find("**FAIL**") != std::string::npos);
    CHECK(md.str().find("## Top 10") < md.str().find("## All tensors"));
}

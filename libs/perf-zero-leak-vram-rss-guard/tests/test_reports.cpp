#include "check.hpp"
#include "leak_guard/report.hpp"

#include <limits>
#include <locale>

using namespace leak_guard;

namespace {
struct Comma final : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
} // namespace

int main() {
    const auto original = std::locale::global(std::locale(std::locale::classic(), new Comma));
    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    const std::array trace{ResourceSample{0, top, 5, 1}, ResourceSample{0, 0, 5, 1},
                           ResourceSample{1, 0, 5, 1}};
    MockSampler sampler(trace);
    const auto report = LeakRegressionGuard({0, 2}).run(sampler, [] {});
    const auto json = to_json(report);
    CHECK(json.starts_with("{\"schema_version\":1,\"status\":\"leaked\",\"exit_code\":1,"));
    CHECK(json.find("\"samples\":3") != std::string::npos);
    CHECK(json.find("\"delta\":1,\"slope\":0.5,\"slope_exceeded\":true,\"delta_exceeded\":true")
          != std::string::npos);
    CHECK(json.find("\"delta\":-18446744073709551615") != std::string::npos);
    CHECK(json.ends_with("\"observation\":null}}}"));
    const auto md = to_markdown(report);
    CHECK(md.find("**leaked** (exit 1)") != std::string::npos);
    CHECK(md.find("| rss_bytes | 0 | 1 | 1 | 0 | 0.5 | 0 | slope + delta |") != std::string::npos);
    CHECK(md.find("| skipped |") != std::string::npos);
    const auto error = LeakRegressionGuard({.max_rss_slope = std::numeric_limits<double>::infinity()})
                           .run(sampler, [] {});
    CHECK(to_json(error).find("\"max_slope\":null") != std::string::npos);
    CHECK(to_markdown(error).find("| incomplete |") != std::string::npos);
    std::locale::global(original);
    CHECK(to_json(report) == json);
}

#include "test.hpp"
#include <dualram/sweep.hpp>

using namespace dualram;

int main() {
    Row first{{1, 1}, 6, {0.25, 0.25, 0.25, 0, 0.25}, 0.5, 4, 1.25, {}};
    Row second{{0, 3}, 6, {0.25, 0.25, 0, 0.25, 0.25}, 0.25, 4, 2.5, {}};
    Row third{{2, 0}, 8, {0.25, 0, 0.5, 0, 0.25}, 0.75, 4, 3.75, {}};
    CHECK(dominates(first, second));
    CHECK(!dominates(first, first));
    CHECK(!dominates(third, first));
    CHECK(!dominates(first, third));
    const std::array rows{first, second, third};
    const auto csv = format_table(rows, Format::CSV);
    CHECK(csv.starts_with("K_host_mid,K_host_low,host_bytes,FastCoreMid,FastDynLow,"));
    CHECK(csv.find("1,1,6,0.25,0.25,0.25,0,0.25,0.5,4,1.25,yes\n") != std::string::npos);
    CHECK(std::count(csv.begin(), csv.end(), '\n') == 3);
    const auto md = format_table(rows, Format::Markdown, false);
    CHECK(md.starts_with("| K_host_mid | K_host_low |"));
    CHECK(md.find("| ---: | ---: |") != std::string::npos);
    CHECK(md.find("| 2.5 | no |") != std::string::npos);
    CHECK(std::count(md.begin(), md.end(), '\n') == 5);
    second.cold_bytes = 2;
    CHECK(!dominates(first, second));
    constexpr auto large = 1ULL << 54;
    first.cold_bytes = static_cast<double>(large);
    first.observed = Observed{{}, large};
    second = first;
    second.observed->cold_bytes = large + 1;
    CHECK(dominates(first, second));
    CHECK(!dominates(second, first));
    CHECK(format_table(std::array{second}, Format::CSV).find("18014398509481985")
          != std::string::npos);
    const auto empty = format_table({}, Format::CSV);
    CHECK(std::count(empty.begin(), empty.end(), '\n') == 1);
    expect_throw<std::invalid_argument>([&] { (void)format_table(rows, static_cast<Format>(42)); });
}

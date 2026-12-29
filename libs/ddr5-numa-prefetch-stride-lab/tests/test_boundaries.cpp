#include "check.hpp"
#include "ddr5/kernel.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ddr5;

int main() {
    constexpr auto largest = std::numeric_limits<std::size_t>::max();
    constexpr std::array<Word, 1> one{1};
    constexpr std::array<Word, 1> zero{0};
    expect_throw<std::invalid_argument>([&] { Kernel::dot(one, {}); });
    expect_throw<std::invalid_argument>([] { Kernel::columns({}, 0); });
    expect_throw<std::out_of_range>([&] { Kernel::indirect({}, zero); });
    expect_throw<std::out_of_range>([&] { Kernel::indirect(one, one); });
    CHECK(Kernel::indirect(one, {}).run() == 0);

    for (std::size_t n = 0; n <= words_per_line * 33 + 1; ++n) {
        const std::vector<Word> data(n, 7);
        const auto lines = (n + words_per_line - 1) / words_per_line;
        const std::vector<Word> table(lines, static_cast<Word>(lines ? lines - 1 : 0));
        const auto stream = Kernel::stream(data);
        const auto dot = Kernel::dot(data, data);
        const auto indirect = Kernel::indirect(data, table);
        const auto columns = Kernel::columns(data, 3);
        const auto wide = Kernel::columns(data, largest);
        CHECK(indirect.lines_touched() == lines);
        for (auto d : {std::size_t{0}, std::size_t{1}, lines, largest - 1, largest}) {
            const Prefetch p{Hint::NTA, d};
            CHECK(stream.run(p) == n * 7);
            CHECK(dot.run(p) == n * 49);
            CHECK(columns.run(p) == lines * 7);
            CHECK(wide.run(p) == lines * 7);
            CHECK(indirect.run(p) == lines * 7);
            CHECK(indirect.run(p, Backend::scalar) == lines * 7);
        }
    }
    for (auto h : {Hint::NONE, Hint::T0, Hint::T1, Hint::T2, Hint::NTA}) {
        prefetch(one.data(), h);
        CHECK((Prefetch{h, 0}.effective() == Prefetch{}));
    }
    CHECK((Prefetch{Hint::NONE, largest}.effective() == Prefetch{}));
}

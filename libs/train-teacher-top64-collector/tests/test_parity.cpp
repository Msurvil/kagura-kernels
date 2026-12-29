#include "support.hpp"

#include <numeric>

namespace {

void parity(std::span<const float> row, bool weights = false) {
    const auto extract = weights ? tk64::extract_probabilities : tk64::extract_top64;
    const auto a = extract(row, tk64::Selection::scalar);
    const auto b = extract(row, tk64::Selection::automatic);
    test::compare(a, b);
    for (std::size_t i = 0; i < tk64::k; ++i)
        CHECK(std::bit_cast<std::uint32_t>(a.logits[i]) == std::bit_cast<std::uint32_t>(b.logits[i]));
    CHECK(test::encode({&a, 1}) == test::encode({&b, 1}));
}

} // namespace

int main() {
    test::Random rng;
    for (int n : {64, 71, 80, 513, 32768, 152001}) {
        std::vector<float> x(n + 1);
        auto row = std::span(x).subspan(1);
        std::iota(row.begin(), row.end(), 1.0f);
        parity(row);
        std::reverse(row.begin(), row.end());
        parity(row);
        for (auto& value : row) value = (rng.next() & 1) ? 0.0f : -0.0f;
        parity(row);
        for (auto& value : row) value = float(rng.next() % 17);
        parity(row, true);
        parity(row);
        for (auto& value : row) value = rng.score();
        parity(row);
    }
    std::cout << "AVX2 available " << tk64::avx2_available() << '\n';
}

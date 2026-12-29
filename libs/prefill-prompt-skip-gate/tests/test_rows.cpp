#include "check.hpp"
#include "prompt_skip/rows.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main() {
    constexpr float payload = std::bit_cast<float>(std::uint32_t{0x7fc03456});
    constexpr std::size_t n = 9;
    constexpr std::size_t width = 3;
    std::array<float, n * width> original{};
    for (std::size_t i = 0; i < n; ++i) {
        original[i * width] = static_cast<float>(i + 1);
        original[i * width + 1] = -0.0f;
        original[i * width + 2] = payload;
    }
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        std::vector<std::size_t> indices;
        for (std::size_t i = 0; i < n; ++i) {
            if (mask & (1u << i)) {
                indices.push_back(i);
            }
        }
        std::vector<float> packed(indices.size() * width);
        prompt_skip::compact_rows<float>(indices, width, original, packed);
        auto result = original;
        for (std::size_t j = 0; j < indices.size(); ++j) {
            CHECK(packed[j * width] == static_cast<float>(indices[j] + 1));
            std::fill_n(result.data() + indices[j] * width, width, -999.0f);
        }
        prompt_skip::scatter_rows<float>(indices, width, packed, result);
        CHECK(std::memcmp(result.data(), original.data(), result.size() * sizeof(float)) == 0);
        std::fill(packed.begin(), packed.end(), 42.0f);
        prompt_skip::scatter_rows<float>(indices, width, packed, result);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(result[i * width] == ((mask & (1u << i)) ? 42.0f : original[i * width]));
        }
    }

    std::array<int, 6> rows{1, 2, 3, 4, 5, 6};
    const auto before = rows;
    std::array<int, 4> packed{};
    using Two = std::array<std::size_t, 2>;
    for (auto indices : {Two{2, 0}, Two{1, 1}, Two{0, 3}}) {
        CHECK_THROWS(std::invalid_argument, prompt_skip::scatter_rows<int>(indices, 2, packed, rows));
        CHECK(rows == before);
        CHECK_THROWS(std::invalid_argument, prompt_skip::compact_rows<int>(indices, 2, rows, packed));
        CHECK(packed == std::array<int, 4>{});
    }
    const Two indices{0, 2};
    CHECK_THROWS(std::invalid_argument, prompt_skip::compact_rows<int>(indices, 0, rows, packed));
    CHECK_THROWS(std::invalid_argument, prompt_skip::compact_rows<int>(indices, 3, rows, packed));
    CHECK_THROWS(std::invalid_argument, prompt_skip::scatter_rows<int>(
        indices, 2, packed, std::span(rows).first(5)));
    CHECK_THROWS(std::invalid_argument, prompt_skip::compact_rows<int>(
        indices, 2, rows, std::span(rows).subspan(1, 4)));
    CHECK_THROWS(std::invalid_argument, prompt_skip::scatter_rows<int>(
        indices, 2, std::span(rows).first(4), rows));
    CHECK(rows == before);
}

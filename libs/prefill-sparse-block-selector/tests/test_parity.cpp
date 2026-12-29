#include "test.hpp"

#include <bit>
#include <cstring>

namespace test {

float coordinate(test::Random& random) {
    // Exercise subnormals and the full finite exponent range.
    auto bits = random.next();
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        bits &= ~0x00800000u;
    }
    return std::bit_cast<float>(bits);
}

template<class T>
void compare(const prefill::Selector& index, std::span<const float> q, prefill::Score score) {
    std::vector<T> reference(index.block_count()), accelerated(reference.size());
    index.score_blocks(q, reference, score, prefill::Backend::scalar);
    index.score_blocks(q, accelerated, score);
    CHECK(std::memcmp(reference.data(), accelerated.data(), reference.size() * sizeof(T)) == 0);
    if (prefill::avx2_available()) {
        index.score_blocks(q, accelerated, score, prefill::Backend::avx2);
        CHECK(std::memcmp(reference.data(), accelerated.data(), reference.size() * sizeof(T)) == 0);
    }
}

} // namespace test

int main() {
    test::Random random;
    for (std::size_t dimensions : {1, 3, 8, 15, 32, 63, 128, 129}) {
        for (std::size_t blocks : {1, 15, 16, 17, 65}) {
            prefill::Selector index(dimensions, 3, blocks * 3);
            std::vector<float> row(dimensions);
            for (std::size_t i = 0; i < blocks * 3; ++i) {
                for (auto& v : row) {
                    v = test::coordinate(random);
                }
                index.append(row);
            }
            for (int trial = 0; trial < 8; ++trial) {
                for (auto& v : row) {
                    v = trial == 0 ? -0.f : test::coordinate(random);
                }
                for (auto mode : {prefill::Score::upper, prefill::Score::centroid}) {
                    test::compare<double>(index, row, mode);
                    test::compare<float>(index, row, mode);
                }
            }
        }
    }
}

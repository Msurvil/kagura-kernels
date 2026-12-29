#include "test.hpp"

int main() {
    constexpr std::size_t tokens = 128 * 1024;
    constexpr std::size_t block_size = 64;
    prefill::Selector index(128, block_size, tokens);
    std::array<float, 128> key{}, q{};
    q[0] = 1;
    for (std::size_t t = 0; t < tokens; ++t) {
        key[0] = static_cast<float>(t / block_size);
        key[127] = static_cast<float>(t % block_size);
        index.append(key);
        if ((t + 1) % 8192 == 0) {
            const auto count = (t + 1) / block_size;
            const auto ids = index.select_blocks(t + 1, q, 32, 2, 4);
            CHECK(ids.size() == 38);
            CHECK(ids[0] == 0 && ids[1] == 1);
            for (std::size_t i = 2; i < ids.size(); ++i) {
                CHECK(ids[i] == count - (ids.size() - i));
            }
        }
    }
    CHECK(index.block_count() == 2048);
    const auto last = index.summary(2047);
    CHECK(last.k_mean[0] == 2047 && last.k_mean[127] == 31.5f);
    for (auto backend : test::backends()) {
        const auto ids = index.select_blocks(8191, q, 3, 1, 2, prefill::Score::centroid, backend);
        CHECK(test::matches(ids, {0, 122, 123, 124, 125, 126}));
    }
}

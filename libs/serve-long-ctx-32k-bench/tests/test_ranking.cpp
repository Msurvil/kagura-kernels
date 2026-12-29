#include "check.hpp"
#include "longctx/index.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace longctx;

int main() {
    std::mt19937 rng(91);
    QueryWorkspace work(3000);
    std::vector<float> scores{0, -0.0f, -1, 1, 1, 2, 3, 3, 3, -2,
        std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min()};
    for (std::size_t n : {14, 15, 64, 255, 256, 511, 1024, 2048, 3000}) {
        while (scores.size() < n) {
            const float value = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
            if (std::isfinite(value)) scores.push_back(value);
        }
        std::vector<BlockId> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](BlockId a, BlockId b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        for (std::size_t budget : {0, 1, 16, 200, 2048, 4000}) {
            const auto ids = work.rank(scores, budget);
            CHECK(ids.size() == std::min(budget, n));
            CHECK(std::equal(ids.begin(), ids.end(), order.begin()));
        }
    }
    CHECK(work.rank({}, 5).empty());
    scores[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(throws<std::domain_error>([&] { work.rank(scores, 3); }));
    scores.push_back(2.0f);
    CHECK(throws<std::length_error>([&] { work.rank(scores, 3); }));

    SparseBlockIndex index(2, 193);
    for (float sign : {-1.f, 4.f, 4.f, -2.f}) {
        const std::size_t count = sign == -2 ? 1 : 64;
        index.append(std::vector<float>(count * 2, sign));
    }
    const float query[]{-1, -1};
    const auto ids = index.select(query, 100, work);
    const BlockId expected[]{3, 0, 1, 2};
    CHECK(std::ranges::equal(ids, expected));
    CHECK(index.select(query, 0, work).empty());
}

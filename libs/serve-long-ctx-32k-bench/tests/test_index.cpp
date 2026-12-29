#include "check.hpp"
#include "longctx/index.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

using namespace longctx;

int main() {
    constexpr std::size_t dim = 7, tokens = 131072;
    SparseBlockIndex index(dim, tokens);
    std::vector<float> keys(tokens * dim);
    for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = static_cast<int>((i * 137) % 311) - 155;
    std::span<const float> input(keys);
    std::array<float, dim> query{};
    QueryWorkspace workspace(index.blocks());
    CHECK(index.select(query, 42, workspace).empty());
    CHECK(throws<std::out_of_range>([&] { index.block(0); }));

    auto check_block = [&](std::size_t b) {
        const auto summary = index.block(b);
        const auto start = 64 * b;
        CHECK(summary.tokens == std::min<std::size_t>(64, index.size() - start));
        CHECK(summary.centroid.size() == dim);
        for (std::size_t d = 0; d < dim; ++d) {
            float lo = keys[start * dim + d], hi = lo;
            double sum = 0;
            for (auto t = start; t < start + summary.tokens; ++t) {
                const auto value = keys[t * dim + d];
                sum += value;
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            CHECK(summary.minimum[d] == lo);
            CHECK(summary.maximum[d] == hi);
            CHECK(summary.centroid[d] == static_cast<float>(sum / summary.tokens));
        }
    };

    for (std::size_t end : {1, 63, 64, 65, 77, 129, 1024, 32768, 65537, 131071, 131072}) {
        index.append(input.subspan(index.size() * dim, (end - index.size()) * dim));
        CHECK(index.size() == end && index.blocks() == (end + 63) / 64);
        check_block(index.blocks() - 1);
        CHECK(throws<std::out_of_range>([&] { index.block(index.blocks()); }));
    }
    for (std::size_t b = 0; b < index.blocks(); ++b) check_block(b);
    CHECK(throws<std::length_error>([&] { index.append(query); }));
    CHECK(throws<std::length_error>([&] { index.select(query, 1, workspace); }));
    CHECK(throws<std::invalid_argument>([&] { index.score(query, {}); }));
    index.clear();
    index.append({});
    CHECK(index.blocks() == 0);
    CHECK(throws<std::invalid_argument>([&] { index.score({}, {}); }));
    CHECK(throws<std::invalid_argument>([&] { index.append(input.first(dim + 1)); }));
    keys[dim * 2 - 1] = std::numeric_limits<float>::infinity();
    CHECK(throws<std::domain_error>([&] { index.append(input.first(2 * dim)); }));
    CHECK(index.size() == 0);
    index.append(input.first(dim));
    check_block(0);
    query[0] = std::numeric_limits<float>::quiet_NaN();
    float score;
    CHECK(throws<std::domain_error>([&] { index.score(query, {&score, 1}); }));
    CHECK(throws<std::invalid_argument>([] { SparseBlockIndex invalid(0, 10); }));
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(block_count(limit) == limit / 64 + 1);
    CHECK(throws<std::length_error>([] { SparseBlockIndex invalid(limit, 65); }));
}

#include "test.hpp"

#include <limits>
#include <utility>

namespace test {

using Row = std::array<float, 5>;
constexpr std::size_t size = 4;

// Direct scan and full sort, independent of descriptor packing and heap selection.
std::vector<std::size_t> reference(const std::vector<Row>& keys, const Row& q,
                                   std::size_t pos, std::size_t k, std::size_t sink,
                                   std::size_t window, prefill::Score mode) {
    const std::size_t count = std::min(pos, keys.size()) / size;
    std::vector<std::size_t> result;
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t id = 0; id < count; ++id) {
        if (id < sink || count - id <= window) {
            result.push_back(id);
            continue;
        }
        double score = 0;
        for (std::size_t d = 0; d < q.size(); ++d) {
            double sum = 0;
            double best = -std::numeric_limits<double>::infinity();
            for (std::size_t t = id * size; t < (id + 1) * size; ++t) {
                const double contribution = q[d] * keys[t][d];
                sum += contribution;
                best = std::max(best, contribution);
            }
            score += mode == prefill::Score::upper ? best : sum / size;
        }
        candidates.emplace_back(-score, id);
    }
    std::sort(candidates.begin(), candidates.end());
    for (std::size_t i = 0; i < std::min(k, candidates.size()); ++i) {
        result.push_back(candidates[i].second);
    }
    std::sort(result.begin(), result.end());
    return result;
}

} // namespace test

int main() {
    test::Random random;
    std::vector<test::Row> keys(71 * test::size + 3);
    prefill::Selector index(test::Row{}.size(), test::size, keys.size());
    for (auto& row : keys) {
        for (float& v : row) {
            v = random.value();
        }
        index.append(row);
    }
    for (std::size_t pos = 0; pos <= keys.size() + 4; ++pos) {
        test::Row q{};
        for (auto& v : q) {
            v = random.value();
        }
        const auto k = random.next() % 23;
        const auto sink = random.next() % 13;
        const auto window = random.next() % 9;
        for (auto mode : {prefill::Score::upper, prefill::Score::centroid}) {
            const auto expected = test::reference(keys, q, pos, k, sink, window, mode);
            for (const auto backend : test::backends()) {
                const auto found = index.select_blocks(pos, q, k, sink, window, mode, backend);
                CHECK(std::ranges::equal(found, expected));
                for (auto id : found) {
                    CHECK((id + 1) * test::size <= pos);
                }
            }
        }
    }
}

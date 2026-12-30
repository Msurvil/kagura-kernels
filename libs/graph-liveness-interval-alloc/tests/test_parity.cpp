#include "check.hpp"

#include <random>

namespace test {

// Independent feasibility oracle for tiny arenas. Try every aligned address
// in tensor ID order, including gaps the planner would never choose.
bool fits(std::span<const gla::Interval> ranges, std::span<std::size_t> positions,
          std::size_t capacity, std::size_t i) {
    if (i == ranges.size()) return true;
    const auto& t = ranges[i];
    if (!t.bytes) return test::fits(ranges, positions, capacity, i + 1);
    for (std::size_t p = 0; p + t.bytes <= capacity; p += t.alignment) {
        bool free = true;
        for (std::size_t j = 0; j < i; ++j) {
            const auto& u = ranges[j];
            if (u.bytes && u.last >= t.first && t.last >= u.first &&
                positions[j] < p + t.bytes && p < positions[j] + u.bytes) {
                free = false;
                break;
            }
        }
        positions[i] = p;
        if (free && test::fits(ranges, positions, capacity, i + 1)) return true;
    }
    return false;
}

template<std::size_t N>
void exercise(std::mt19937& rng, std::size_t budget) {
    std::array<gla::Interval, N> ranges{};
    for (auto& t : ranges) {
        t.first = rng() % N;
        t.last = t.first + rng() % (1 + N / 2);
        t.bytes = rng() % (N + 1);
        t.alignment = std::size_t{1} << (rng() % 3);
    }
    std::array<gla::Scratch, N> scratch{};
    std::array<std::size_t, N> offsets{}, repeat{};
    const auto greedy = gla::plan(ranges, offsets, scratch);
    test::verify(ranges, offsets, greedy);
    const auto result = gla::plan(ranges, offsets, scratch, budget);
    test::verify(ranges, offsets, result);
    CHECK(result.peak_bytes <= greedy.peak_bytes);
    scratch.fill({41, 89, 97});
    const auto again = gla::plan(ranges, repeat, scratch, budget);
    CHECK(again.status == gla::Status::ok && again.peak_bytes == result.peak_bytes);
    CHECK(again.optimal == result.optimal && offsets == repeat);
    if constexpr (N <= 5) {
        CHECK(result.optimal);
        if (result.peak_bytes)
            CHECK(!test::fits(ranges, repeat, result.peak_bytes - 1, 0));
    }
}

} // namespace test

int main() {
    std::mt19937 rng(0x63bc21u);
    for (int i = 0; i < 1000; ++i) test::exercise<5>(rng, 325);
    for (int i = 0; i < 100; ++i) test::exercise<80>(rng, 0);
    return 0;
}

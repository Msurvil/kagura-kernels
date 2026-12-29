#include "support.hpp"

#include <array>
#include <numeric>

namespace {

using slots = std::array<std::size_t, 8>;

void check_plan(draft_kv::branch_plan& plan, std::size_t w, std::size_t base,
                std::size_t length, std::span<const std::size_t> accepted) {
    CHECK(plan.build(w, base, length, accepted) == draft_kv::status::ok);
    slots expected{};
    std::iota(expected.begin(), expected.end(), std::size_t{0});
    auto actual = expected;
    auto component = expected;

    // Count cycles independently: connecting two nodes already in the same
    // undirected component closes one cycle, including a two-way exchange.
    std::size_t minimum = 0;
    for (std::size_t i = 0; i < accepted.size(); ++i) {
        const auto src = accepted[i];
        const auto dst = (base + 1 + i) % w;
        expected[dst] = src;
        if (src != dst) {
            ++minimum;
            const auto from = component[src];
            const auto to = component[dst];
            if (from == to) {
                ++minimum;
            } else {
                std::replace(component.begin(), component.end(), from, to);
            }
        }
    }
    CHECK(plan.moves().size() == minimum);
    bool saved = false;
    for (const auto& [src, dst] : plan.moves()) {
        CHECK(src <= w && dst <= w && src != dst);
        if (dst == w) {
            CHECK(!saved);
            saved = true;
        }
        if (src == w) {
            CHECK(saved);
            saved = false;
        }
        actual[dst] = actual[src];
    }
    CHECK(!saved);
    CHECK(std::equal(actual.begin(), actual.begin() + static_cast<std::ptrdiff_t>(w),
                     expected.begin()));
}

void enumerate(draft_kv::branch_plan& plan, std::size_t w, std::size_t base,
               std::size_t length, slots& order, std::size_t count) {
    ::check_plan(plan, w, base, length, std::span(order).first(count));
    for (auto i = count; i < length; ++i) {
        std::swap(order[count], order[i]);
        ::enumerate(plan, w, base, length, order, count + 1);
        std::swap(order[count], order[i]);
    }
}

} // namespace

int main() {
    draft_kv::branch_plan plan(7);
    for (std::size_t w = 1; w <= 7; ++w) {
        for (std::size_t base = 0; base < w; ++base) {
            slots order{};
            for (std::size_t i = 0; i < w; ++i) {
                order[i] = (base + 1 + i) % w;
            }
            for (std::size_t length = 0; length <= w; ++length) {
                ::enumerate(plan, w, base, length, order, 0);
            }
        }
    }
}

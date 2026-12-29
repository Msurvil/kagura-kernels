#include "check.hpp"

#include <algorithm>

int main() {
    constexpr std::size_t dim = 192;
    std::array<float, dim> a{}, b{}, c{}, out{}, expected{};
    a.fill(1);
    b.fill(-2);
    c.fill(5);
    const std::array splits{prefill::Split{a, {0, 1}}, prefill::Split::from_lse(b, -1),
                            prefill::Split{}, prefill::Split{c, {2, 3}}};
    for (const auto backend : test::available_backends()) {
        prefill::Accumulator stream(dim, backend);
        CHECK(stream.status() == prefill::Status::ok);
        CHECK(stream.stats().empty());
        for (std::size_t i = 0; i < splits.size(); ++i) {
            CHECK(stream.add(splits[i]) == prefill::Status::ok);
            const auto partial = stream.finish(out);
            const auto batch = prefill::merge(std::span{splits}.first(i + 1), expected,
                                              prefill::Reduction::sequential, backend);
            CHECK(partial && batch);
            CHECK(partial.stats.lse() == batch.stats.lse());
            CHECK(out == expected);
        }
        stream.reset();
        CHECK(stream.finish(out));
        CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 0; }));

        prefill::Accumulator first(dim, backend), second(dim, backend);
        CHECK(first.add(splits[0]) == prefill::Status::ok);
        CHECK(first.add(splits[1]) == prefill::Status::ok);
        CHECK(second.add(splits[2]) == prefill::Status::ok);
        CHECK(second.add(splits[3]) == prefill::Status::ok);
        CHECK(stream.combine(first) == prefill::Status::ok);
        CHECK(stream.combine(second) == prefill::Status::ok);
        CHECK(stream.finish(out));
        const auto tree = prefill::merge(splits, expected, prefill::Reduction::pairwise, backend);
        CHECK(tree && out == expected);
        CHECK(stream.stats().lse() == tree.stats.lse());
        CHECK(first.stats().max == 0 && second.stats().max == 2);

        // At 2^53, adding one rounds away, but combining two ones first survives.
        // This distinguishes the actual reduction orders even for constant lanes.
        const prefill::Split unit{a, {0, 1}};
        const std::array uneven{prefill::Split{a, {0, 0x1p53}}, unit, unit, unit};
        const auto linear = prefill::merge(uneven, out, prefill::Reduction::sequential, backend);
        const auto paired = prefill::merge(uneven, out, prefill::Reduction::pairwise, backend);
        CHECK(linear && paired);
        CHECK(linear.stats.sum_exp == 0x1p53);
        CHECK(paired.stats.sum_exp == 0x1p53 + 2);
    }
}

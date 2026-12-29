#include "draft_kl/metrics.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <numbers>

int main() {
    using draft_kl::InputError;
    using draft_kl::TopKMass;
    std::array<draft_kl::TokenProbability, 16> p{};
    std::array<draft_kl::TokenProbability, 64> q{};
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = {static_cast<std::uint32_t>(i + 50), 0.0};
    }
    q[0] = {std::numeric_limits<std::uint32_t>::max(), 0.5};
    q[1] = {0, 0.5};
    std::copy_n(q.begin(), p.size(), p.begin());
    std::reverse(p.begin(), p.end());
    const auto equal = draft_kl::measure_top_k(p, q);
    CHECK(equal.valid() && equal.top1_match);
    CHECK(equal.kl == 0.0 && equal.jsd == 0.0);

    q[0].probability = 0.25;
    q[1].probability = 0.75;
    const auto tied = draft_kl::measure_top_k(p, q);
    CHECK(tied.valid() && tied.top1_match);
    CHECK(test::close(tied.kl, 0.5 * std::log(4.0 / 3.0)));

    // The draft may assign nonzero mass to an ID outside target support.
    auto extra = q;
    extra[1].probability = 0.5;
    extra.back().probability = 0.25;
    const auto extended = draft_kl::measure_top_k(p, extra);
    CHECK(extended.valid() && test::close(extended.kl, 0.5 * std::numbers::ln2));

    q[0].probability *= 0.25;
    q[1].probability *= 0.25;
    CHECK(draft_kl::measure_top_k(p, q).error == InputError::Mass);
    const auto conditioned = draft_kl::measure_top_k(p, q, TopKMass::Conditional);
    CHECK(conditioned.valid() && conditioned.top1_match);
    CHECK(conditioned.kl == tied.kl && conditioned.jsd == tied.jsd);

    q[1].id = 1;
    const auto partial = draft_kl::measure_top_k(p, q, TopKMass::Conditional);
    CHECK(partial.valid() && !partial.top1_match && std::isinf(partial.kl));
    const auto reference = draft_kl::measure_dense(std::array{0.5, 0.0, 0.5},
                                                    std::array{0.0, 0.75, 0.25});
    CHECK(test::close(partial.jsd, reference.jsd));
    q[0].id = 2;
    const auto disjoint = draft_kl::measure_top_k(p, q, TopKMass::Conditional);
    CHECK(disjoint.valid() && std::isinf(disjoint.kl));
    CHECK(test::close(disjoint.jsd, std::numbers::ln2));

    q[0].probability = q[1].probability = 0.0;
    CHECK(draft_kl::measure_top_k(p, q, TopKMass::Conditional).error == InputError::Mass);
    q[0].probability = q[1].probability = 0.8;
    CHECK(draft_kl::measure_top_k(p, q, TopKMass::Conditional).error == InputError::Mass);
    q[0].probability = q[1].probability = std::numeric_limits<double>::denorm_min();
    CHECK(draft_kl::measure_top_k(p, q, TopKMass::Conditional).valid());
}

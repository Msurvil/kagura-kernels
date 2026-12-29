#include "support.hpp"

#include <numbers>

int main() {
    using F = std::numeric_limits<float>;
    using D = std::numeric_limits<double>;
    rejects([] { rg::ProbeSuite s({}); });
    rejects([] { rg::ProbeSuite s({binary(), binary()}); });
    auto invalid = [](auto change) {
        auto d = binary();
        change(d);
        rejects([&] { rg::ProbeSuite s({d}); });
    };
    invalid([](auto& d) { d.name.clear(); });
    invalid([](auto& d) { d.vocabulary = 0; });
    invalid([](auto& d) { d.labels.clear(); });
    invalid([](auto& d) { d.direction.pop_back(); });
    invalid([](auto& d) { d.vocabulary = 3; });
    invalid([](auto& d) { d.labels[0].target = 2; });
    invalid([](auto& d) { d.labels[0].truth = 4; });
    invalid([](auto& d) { d.base_logits[1] = F::infinity(); });
    invalid([](auto& d) { d.direction[0] = F::quiet_NaN(); });

    const rg::ProbeSuite s({binary()});
    for (double a : {-1.0, D::infinity(), D::quiet_NaN(), D::max()})
        rejects([&] { (void)s.evaluate(a); });
    rejects([&] { (void)s.evaluate_into(0, {}); });
    rejects([&] { s.score_batch(0, 1, {}); });
    rejects<std::out_of_range>([&] { (void)s.sample_count(1); });
    rejects([&] { (void)s.evaluate(1, static_cast<rg::Backend>(42)); });
    if (!rg::avx2_fma_available())
        rejects([&] { (void)s.evaluate(1, rg::Backend::avx2_fma); });
    for (auto b : {rg::Bounds{-0.1, 0, 0}, {1, 1.01, 0}, {1, -0.1, 0},
                   {D::infinity(), 0, 0}, {1, 0, D::quiet_NaN()}})
        rejects([&] { rg::SafeScaleFinder finder(b); });
    for (auto options : {rg::SearchOptions{-1}, {1, 0}, {1, D::quiet_NaN()}, {1, 1e-3, 0}})
        rejects([&] { (void)rg::SafeScaleFinder({1, 0, 0}).find(s, options); });

    const rg::ProbeSuite extreme({{"x", 5, {1000, -1000, -9999, -9999, -9999},
                                  {-2000, 2000, 0, 0, 0}, {{0, 1}}}});
    const auto m = extreme.evaluate(1).summary.worst;
    close_to(m.kl, 2000);
    close_to(m.jsd, std::numbers::ln2);
    close_to(m.target_shift, 2000);
    CHECK(std::isinf(m.perplexity_ratio));
    const rg::ProbeSuite constant({{"x", 4, {2, 1, 0, 0}, {9, 9, 9, 9}, {{3, 0}}}});
    CHECK(constant.evaluate(1e30).summary.worst.kl == 0);
    const auto flat = rg::SafeScaleFinder({0, 1, 0.1}).find(constant, {1});
    CHECK(flat.status == rg::SearchStatus::infeasible);

    const rg::ProbeSuite tiny({{"math", 4, {0, 0, 0, 0}, {0, 1, 0, 1}, {{0, 1}}}});
    for (auto backend : {rg::Backend::scalar, rg::Backend::automatic}) {
        const auto near = tiny.evaluate(1e-20, backend).summary.worst;
        close_to(near.kl / 1e-40, 0.125);
        close_to(near.jsd / 1e-40, 0.03125);
        close_to(near.target_shift / 1e-20, 0.5);
        CHECK(!rg::check({near, near.target_shift}, {0, 0, 0}).retention_ok);
    }
}

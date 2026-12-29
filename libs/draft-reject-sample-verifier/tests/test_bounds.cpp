#include "test.hpp"

int main() {
    using Invalid = std::invalid_argument;
    for (std::size_t size : {std::size_t{0}, dr::max_vocabulary + 1, std::size_t(-1)}) {
        test::expect_throw<Invalid>([&] { (void)dr::Distribution(size); });
        test::expect_throw<Invalid>([&] { (void)dr::Sampler(size); });
    }
    if (!dr::avx2_available()) {
        test::expect_throw<Invalid>([] { (void)dr::Sampler(4, dr::Backend::avx2); });
    }
    test::expect_throw<Invalid>([] { (void)dr::Sampler(4, static_cast<dr::Backend>(77)); });
    test::expect_throw<Invalid>([] { (void)test::row({0, 0}); });
    test::expect_throw<Invalid>([] { (void)test::row({0, -1}); });
    test::expect_throw<Invalid>([] { (void)test::row({1, test::nan}); });
    test::expect_throw<Invalid>([] { (void)test::row({test::infinity, 1}); });

    dr::Sampler sampler(2);
    dr::Distribution row(2), other(3);
    test::expect_throw<std::domain_error>([&] { (void)sampler.draw(0); });
    test::expect_throw<Invalid>([&] { sampler.prepare(other); });
    test::expect_throw<Invalid>([&] { sampler.prepare_residual(row, other); });
    test::expect_throw<Invalid>([&] { sampler.prepare_residual(other, row); });
    sampler.prepare(row);
    for (double u : {-1.0, 1.0, test::nan, test::infinity}) {
        test::expect_throw<Invalid>([&] { (void)sampler.draw(u); });
    }

    const std::array logits{1.0, 2.0};
    test::expect_throw<Invalid>([&] { other.assign_weights(logits); });
    test::expect_throw<Invalid>([&] { sampler.filter(logits, other); });
    test::expect_throw<Invalid>([&] { sampler.filter({}, row); });
    for (auto invalid : {std::array{1.0, test::nan}, std::array{test::infinity, 2.0},
                         std::array{-test::infinity, -test::infinity}}) {
        test::expect_throw<Invalid>([&] { sampler.filter(invalid, row); });
    }
    for (auto options : {dr::Filter{-1}, dr::Filter{test::nan}, dr::Filter{1, 2, -0.1},
                         dr::Filter{1, 0, 1.1}, dr::Filter{1, 0, test::nan}}) {
        test::expect_throw<Invalid>([&] { sampler.filter(logits, row, options); });
    }
    CHECK(row.probabilities()[0] == 0.5 && row.mode() == 0);
    CHECK(sampler.draw(0.5) == 1);

    const std::array<dr::Token, 1> token{1}, invalid{2};
    const std::array target{row, row}, mismatched{row, other};
    const std::array draft{row}, bad_draft{other};
    std::mt19937_64 engine(123);
    const auto original = engine;
    test::expect_throw<Invalid>([&] { (void)dr::verify_greedy({}, {}); });
    test::expect_throw<Invalid>([&] { (void)dr::verify_greedy(token, mismatched); });
    test::expect_throw<Invalid>([&] { (void)sampler.verify(token, {}, target, engine); });
    test::expect_throw<Invalid>([&] { (void)sampler.verify(token, draft, draft, engine); });
    test::expect_throw<Invalid>([&] { (void)sampler.verify(token, bad_draft, target, engine); });
    test::expect_throw<Invalid>([&] { (void)sampler.verify(token, draft, mismatched, engine); });
    test::expect_throw<std::out_of_range>([&] { (void)dr::verify_greedy(invalid, target); });
    test::expect_throw<std::out_of_range>([&] { (void)sampler.verify(invalid, draft, target, engine); });
    CHECK(engine == original);
}

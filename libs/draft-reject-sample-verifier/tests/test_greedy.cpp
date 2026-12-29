#include "test.hpp"

int main() {
    const std::array target{
        test::row({1, 4, 4}), test::row({5, 2, 0}), test::row({0, 0, 1}), test::row({1, 1, 1})
    };
    std::array<dr::Token, 3> proposals{1, 0, 2};
    CHECK(dr::verify_greedy(proposals, target) == dr::Verification{3, 0});
    proposals[2] = 1;
    CHECK(dr::verify_greedy(proposals, target) == dr::Verification{2, 2});
    proposals[1] = 2;
    CHECK(dr::verify_greedy(proposals, target) == dr::Verification{1, 0});
    proposals[0] = 2;
    CHECK(dr::verify_greedy(proposals, target) == dr::Verification{0, 1});
    CHECK(dr::verify_greedy({}, std::span(target).first(1)) == dr::Verification{0, 1});

    // Even when softmax rounds the top two weights to a tie, use the logit argmax.
    dr::Sampler sampler(3);
    std::array rows{dr::Distribution(3)};
    sampler.filter(std::array{1.0, std::nextafter(1.0, 2.0), 0.0}, rows[0], {1e100});
    CHECK(dr::verify_greedy({}, rows).bonus == 1);
}

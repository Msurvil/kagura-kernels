#pragma once

#include <dualram/router.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::cerr << __FILE__ << '(' << __LINE__ << ") check failed: " #__VA_ARGS__ << '\n'; \
    std::abort(); \
} } while (false)

template<class Error, class Function>
void expect_throw(Function f) {
    try { f(); }
    catch (const Error&) { return; }
    CHECK(false);
}

inline bool close_to(double a, double b) {
    return std::abs(a - b) <= 1e-12 * std::max({1., std::abs(a), std::abs(b)});
}

inline dualram::Tier step(dualram::Router& router, std::uint32_t expert, std::uint32_t layer = 0) {
    const dualram::Request request{layer, expert};
    dualram::Tier tier{};
    CHECK(router.route_batch({&request, 1}, {&tier, 1}) == dualram::RouteStatus::Ok);
    CHECK(router.audit());
    return tier;
}

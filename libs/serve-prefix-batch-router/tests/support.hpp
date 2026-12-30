#pragma once

#include "prefix_router/prefix_batch_router.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace test {
namespace pr = prefix_router;

[[noreturn]] inline void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expr);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)

inline pr::Config config(pr::Policy policy = pr::Policy::PrefixAwareFair) {
    return {policy, 16, 16, 32, 100, 1, 1};
}

inline void add(pr::PrefixBatchRouter& router, pr::RequestId id,
                std::initializer_list<pr::Token> tokens, pr::Milliseconds now = 0,
                std::uint8_t tier = 0) {
    CHECK(router.enqueue({id, {tokens.begin(), tokens.size()}, tier}, now) == pr::Status::ok);
}

inline pr::Dispatch take(pr::PrefixBatchRouter& router, pr::Milliseconds now = 0) {
    std::array<pr::Dispatch, 1> result{};
    const auto batch = router.dispatch(now, result);
    CHECK(batch.status == pr::Status::ok && batch.count == 1);
    return result[0];
}

inline void done(pr::PrefixBatchRouter& router, pr::RequestId id) {
    CHECK(router.complete(id) == pr::Status::ok);
}

inline void warm(pr::PrefixBatchRouter& router, std::initializer_list<pr::Token> tokens) {
    test::add(router, 42, tokens);
    CHECK(test::take(router).id == 42);
    test::done(router, 42);
}

} // namespace test

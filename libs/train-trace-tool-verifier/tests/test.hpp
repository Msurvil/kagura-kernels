#pragma once

#include <train_trace/verifier.hpp>

#include <cstdio>
#include <cstdlib>

namespace test {

using namespace train_trace;

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expression);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) test::fail(#expr, __FILE__, __LINE__); } while (false)

inline constexpr Step user(std::uint64_t index) noexcept {
    return {Role::user, index, static_cast<std::int64_t>(index), "question"};
}

inline constexpr Step answer(std::uint64_t index) noexcept {
    return {Role::assistant, index, static_cast<std::int64_t>(index), "answer"};
}

inline constexpr Step call(std::uint64_t index, std::string_view id = "a",
                           std::string_view args = "{}") noexcept {
    return Step::call(index, static_cast<std::int64_t>(index), id, "lookup", args);
}

inline constexpr Step result(std::uint64_t index, std::string_view id = "a") noexcept {
    return Step::result(index, static_cast<std::int64_t>(index), id, "result");
}

inline Report arguments(std::string_view json, const Options& opts = {},
                        std::span<Diagnostic> diagnostics = {}) noexcept {
    const Step trace[]{user(0), call(1, "a", json), result(2), answer(3)};
    return verify(trace, opts, diagnostics);
}

inline void rejected(std::span<const Step> trace, Code expected, const Options& opts = {}) {
    const auto report = verify(trace, opts);
    CHECK(report.verdict == Verdict::rejected);
    CHECK(report.kept_steps == 0);
    CHECK(report.issues[expected] != 0);
}

} // namespace test

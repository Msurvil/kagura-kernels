#pragma once

#include <prefill/radix_prefix_cache.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>

namespace test {

inline void require(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) check failed [%s]\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(...) ::test::require(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)

template<class Exception, class F>
void throws(F&& run) {
    try {
        run();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

struct TempSlab {
    std::filesystem::path dir;
    std::filesystem::path path;

    TempSlab() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        auto base = std::filesystem::temp_directory_path();
        for (unsigned i = 0;; ++i) {
            dir = base / ("prefill-test-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (std::filesystem::create_directory(dir)) break;
        }
        path = dir / "cache.slab";
    }
    TempSlab(const TempSlab&) = delete;
    TempSlab& operator=(const TempSlab&) = delete;
    ~TempSlab() {
        std::error_code error;
        std::filesystem::remove_all(dir, error);
    }
};

using Key = std::vector<prefill::Token>;

inline void check_restore(prefill::RadixPrefixCache& cache, prefill::Tokens query) {
    const auto plan = cache.match_and_plan_restore(query);
    CHECK(plan.hits() + plan.miss_tokens == query.size());
    Key restored(query.size() + 1, 0xDEADBEEFu);
    const auto counts = cache.restore(query, plan, std::as_writable_bytes(std::span(restored)));
    CHECK(counts == static_cast<const prefill::Match&>(plan));
    CHECK(std::ranges::equal(query.first(plan.hits()), std::span(restored).first(plan.hits())));
    CHECK(restored[plan.hits()] == 0xDEADBEEFu);
}

} // namespace test

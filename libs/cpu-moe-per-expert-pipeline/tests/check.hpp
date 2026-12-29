#pragma once

#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <stdexcept>

namespace test {

inline void check(bool ok, std::source_location site = std::source_location::current()) noexcept {
    if (!ok) {
        std::fprintf(stderr, "Check failed at %s(%u)\n", site.file_name(),
                     static_cast<unsigned>(site.line()));
        std::abort();
    }
}

template<class Exception = std::invalid_argument, class F>
void rejects(F action, std::source_location site = std::source_location::current()) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    test::check(false, site);
}

} // namespace test

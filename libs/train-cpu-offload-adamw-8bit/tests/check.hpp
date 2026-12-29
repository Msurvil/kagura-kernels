#pragma once

#include <adamw8/adamw.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <stdexcept>
#include <vector>

inline void check(bool condition, std::source_location site = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "Check failed at %s line %u\n", site.file_name(), unsigned(site.line()));
        std::abort();
    }
}

template<class Error = std::invalid_argument, class F>
void rejects(F f, std::source_location site = std::source_location::current()) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    check(false, site);
}

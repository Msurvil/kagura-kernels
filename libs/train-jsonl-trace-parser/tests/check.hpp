#pragma once

#include <cstdio>
#include <cstdlib>
#include <source_location>

template<class Condition>
void check(const Condition& ok, std::source_location location = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "check failed at %s:%u\n", location.file_name(),
                     static_cast<unsigned>(location.line()));
        std::abort();
    }
}

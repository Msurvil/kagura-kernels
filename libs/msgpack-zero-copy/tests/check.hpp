// SPDX-License-Identifier: MIT
#pragma once

#include <cstdlib>
#include <iostream>

// Keep checks active in Release builds too.
#define CHECK(condition) do {                                                    \
    if (!(condition)) {                                                          \
        std::cerr << "Check failed on line " << __LINE__ << " (" #condition ")\n"; \
        std::abort();                                                            \
    }                                                                            \
} while (false)
#define OK(expression) CHECK((expression) == msgpack::ErrorCode::Ok)

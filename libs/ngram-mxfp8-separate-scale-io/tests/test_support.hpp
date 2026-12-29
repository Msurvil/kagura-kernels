#pragma once

#include "ngram/layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <vector>

inline void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "%s(%u) check failed\n", where.file_name(),
                     static_cast<unsigned>(where.line()));
        std::exit(EXIT_FAILURE);
    }
}

template<class Error, class Action>
void expect_error(Action action, std::source_location where = std::source_location::current()) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    check(false, where);
}

struct TableData {
    ngram::SeparateScaleLayout layout;
    std::vector<ngram::Byte> codes;
    std::vector<ngram::Byte> scales;

    TableData(std::size_t rows, std::size_t dimension)
        : layout(rows, dimension), codes(layout.file_bytes(ngram::Tensor::codes)),
          scales(layout.file_bytes(ngram::Tensor::scales)) {
        std::uint32_t state = 0xe91ab72u;
        auto fill = [&](auto& values, std::size_t count) {
            for (std::size_t i = 0; i < count; ++i) {
                state = state * 1664525u + 1013904223u;
                values[i] = static_cast<ngram::Byte>(state >> 24);
            }
        };
        fill(codes, rows * dimension);
        fill(scales, rows * (dimension / 32));
    }
};

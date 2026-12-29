#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "Check failed in %s at line %d: %s\n", __func__, __LINE__, #__VA_ARGS__); \
    std::exit(1); \
} } while (false)

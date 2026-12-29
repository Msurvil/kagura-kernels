#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) { \
        std::fprintf(stderr, "%s(%d) check failed  %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

void chaos_100k();

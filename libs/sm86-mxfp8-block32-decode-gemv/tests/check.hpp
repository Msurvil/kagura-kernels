#pragma once

#include <stdexcept>
#include <string>

#define CHECK(expr) do { if (!(expr)) { \
    throw std::runtime_error(std::string(__FILE__) + " line " + std::to_string(__LINE__) + \
                             " failed " #expr); \
} } while (false)

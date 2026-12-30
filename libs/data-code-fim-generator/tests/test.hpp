#pragma once

#include <data_code_fim_generator/fim.hpp>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace fim = data_code_fim;
namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
  if (!ok) {
    std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expression);
    std::abort();
  }
}

template<class F>
bool invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

inline bool has(const fim::BoundaryMap& map, fim::SpanType type, std::string_view expected) {
  for (const auto span : map.spans) {
    if (span.type == type && map.source.substr(span.begin, span.end - span.begin) == expected) {
      return true;
    }
  }
  return false;
}

inline std::size_t count(const fim::BoundaryMap& map, fim::SpanType type) {
  std::size_t n = 0;
  for (const auto span : map.spans) n += span.type == type;
  return n;
}

}  // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

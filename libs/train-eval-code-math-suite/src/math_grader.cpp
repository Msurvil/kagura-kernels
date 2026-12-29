#include "tecm/math_grader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <regex>

namespace tecm {
namespace {

std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

bool parse_number(std::string token, double& out) {
  token = trim(std::move(token));
  if (token.empty()) return false;
  if (token.front() == '-' && token.size() > 1 && token[1] == '\\') {
    double magnitude = 0.0;
    if (parse_number(token.substr(1), magnitude)) {
      out = -magnitude;
      return std::isfinite(out);
    }
  }
  if (token.rfind("\\frac{", 0) == 0 && token.back() == '}') {
    const auto close = token.find("}{", 6);
    if (close != std::string::npos && token.size() > close + 3 &&
        token[token.size() - 1] == '}') {
      const std::string numerator = token.substr(6, close - 6);
      const std::string denominator = token.substr(close + 2, token.size() - close - 3);
      double a = 0.0, b = 0.0;
      if (parse_number(numerator, a) && parse_number(denominator, b) && b != 0.0) {
        out = a / b;
        return std::isfinite(out);
      }
    }
  }
  token.erase(std::remove(token.begin(), token.end(), ','), token.end());
  char* end = nullptr;
  const double value = std::strtod(token.c_str(), &end);
  if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) return false;
  out = value;
  return true;
}

std::string boxed_content(std::string_view text) {
  const auto marker = text.find("\\boxed");
  if (marker == std::string_view::npos) return {};
  auto pos = marker + 6;
  while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  if (pos >= text.size() || text[pos] != '{') return {};
  const auto begin = ++pos;
  int depth = 1;
  for (; pos < text.size(); ++pos) {
    if (text[pos] == '{') ++depth;
    else if (text[pos] == '}' && --depth == 0) return std::string(text.substr(begin, pos - begin));
  }
  return {};
}

MathExtraction extract_from_text(std::string_view text) {
  static const std::regex pattern(
      R"(([+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eE][+-]?[0-9]+)?(?:\s*/\s*[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eE][+-]?[0-9]+)?)?))");
  MathExtraction result;
  std::string source(text);
  std::sregex_iterator it(source.begin(), source.end(), pattern), end;
  for (; it != end; ++it) {
    const std::string token = (*it)[1].str();
    double numerator = 0.0;
    const auto slash = token.find('/');
    bool valid = false;
    if (slash != std::string::npos) {
      double denominator = 0.0;
      valid = parse_number(token.substr(0, slash), numerator) &&
              parse_number(token.substr(slash + 1), denominator) && denominator != 0.0;
      if (valid) numerator /= denominator;
    } else {
      valid = parse_number(token, numerator);
    }
    if (valid && std::isfinite(numerator)) {
      result = {true, numerator, token};
    }
  }
  return result;
}

}  // namespace

MathExtraction extract_math_answer(std::string_view response) {
  const std::string boxed = boxed_content(response);
  if (!boxed.empty()) {
    double value = 0.0;
    if (parse_number(boxed, value)) return {true, value, trim(boxed)};
    const MathExtraction nested = extract_from_text(boxed);
    if (nested.found) return nested;
  }
  const auto frac = response.find("\\frac{");
  if (frac != std::string_view::npos) {
    const auto end = response.find('}', frac + 6);
    if (end != std::string_view::npos) {
      const auto second_open = response.find("}{", end);
      if (second_open != std::string_view::npos) {
        const auto second_end = response.find('}', second_open + 2);
        if (second_end != std::string_view::npos) {
          std::size_t token_begin = frac;
          if (token_begin > 0 && response[token_begin - 1] == '-') --token_begin;
          const std::string token(response.substr(token_begin, second_end - token_begin + 1));
          double value = 0.0;
          if (parse_number(token, value)) return {true, value, token};
        }
      }
    }
  }
  return extract_from_text(response);
}

MathGrade grade_math_answer(std::string_view response, double expected,
                            double absolute_tolerance, double relative_tolerance) {
  MathGrade result;
  result.expected = expected;
  const MathExtraction extraction = extract_math_answer(response);
  result.extracted = extraction.found;
  result.token = extraction.token;
  result.actual = extraction.value;
  if (!extraction.found || !std::isfinite(expected) || !std::isfinite(extraction.value) ||
      absolute_tolerance < 0.0 || relative_tolerance < 0.0) {
    return result;
  }
  result.absolute_error = std::abs(extraction.value - expected);
  result.relative_error = result.absolute_error / std::max(1.0, std::abs(expected));
  result.correct = result.absolute_error <= absolute_tolerance ||
                   result.relative_error <= relative_tolerance;
  return result;
}

}  // namespace tecm

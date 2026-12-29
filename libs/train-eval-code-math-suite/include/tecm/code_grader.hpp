#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace tecm {

enum class OutputComparisonMode { exact, trimmed, whitespace_tokens };

struct OutputCase {
  std::string input;
  std::string expected;
};

struct CaseGrade {
  bool correct{};
  std::string expected;
  std::string actual;
};

struct MultiCaseGrade {
  bool correct{};
  std::size_t passed{};
  std::size_t total{};
  std::vector<CaseGrade> cases;
};

MultiCaseGrade grade_multi_case(std::string_view response,
                                const std::vector<OutputCase>& cases,
                                OutputComparisonMode mode = OutputComparisonMode::trimmed);

bool outputs_equal(std::string_view expected, std::string_view actual,
                   OutputComparisonMode mode);

}  // namespace tecm

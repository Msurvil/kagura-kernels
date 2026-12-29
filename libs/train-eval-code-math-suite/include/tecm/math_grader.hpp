#pragma once

#include <string>
#include <string_view>

namespace tecm {

struct MathExtraction {
  bool found{};
  double value{};
  std::string token;
};

struct MathGrade {
  bool correct{};
  bool extracted{};
  double expected{};
  double actual{};
  double absolute_error{};
  double relative_error{};
  std::string token;
};

MathExtraction extract_math_answer(std::string_view response);
MathGrade grade_math_answer(std::string_view response, double expected,
                            double absolute_tolerance = 1e-9,
                            double relative_tolerance = 1e-9);

}  // namespace tecm

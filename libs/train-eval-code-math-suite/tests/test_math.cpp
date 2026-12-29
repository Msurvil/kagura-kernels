#include "tecm/math_grader.hpp"
#include <cassert>
#include <cmath>
#include <limits>

int main() {
  const auto a = tecm::extract_math_answer("The result is \\boxed{3.5e-2}.");
  assert(a.found && std::abs(a.value - 0.035) < 1e-12);
  const auto b = tecm::extract_math_answer("Answer: -3/4");
  assert(b.found && std::abs(b.value + 0.75) < 1e-12);
  const auto c = tecm::extract_math_answer("\\boxed{\\frac{1}{2}}");
  assert(c.found && std::abs(c.value - 0.5) < 1e-12);
  const auto d = tecm::extract_math_answer("\\boxed{-\\frac{3}{4}}");
  assert(d.found && std::abs(d.value + 0.75) < 1e-12);
  const auto e = tecm::extract_math_answer("Answer: -\\frac{2}{5}");
  assert(e.found && std::abs(e.value + 0.4) < 1e-12);
  assert(tecm::grade_math_answer("1.0000001", 1.0, 1e-6, 0.0).correct);
  assert(!tecm::grade_math_answer("NaN", 1.0).extracted);
  assert(!tecm::grade_math_answer("no numeric answer", 1.0).correct);
  assert(!tecm::grade_math_answer("2", std::numeric_limits<double>::quiet_NaN()).correct);
}

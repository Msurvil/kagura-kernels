#include "tecm/code_grader.hpp"
#include "tecm/format_grader.hpp"
#include "tecm/math_grader.hpp"
#include "tecm/runner.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

int main() {
  constexpr std::size_t per_category = 8000;
  std::vector<tecm::EvalTask> tasks;
  tasks.reserve(per_category * 3);
  tecm::FormatConstraints format;
  format.required_json_keys = {"answer"};
  format.require_valid_json = true;
  const std::vector<tecm::OutputCase> output_cases{{"", "ok"}};
  for (std::size_t i = 0; i < per_category; ++i) {
    tasks.push_back({"math-" + std::to_string(i), tecm::TaskCategory::math, "",
                     [](std::string_view response) { return tecm::grade_math_answer(response, 42.0).correct; }});
    tasks.push_back({"format-" + std::to_string(i), tecm::TaskCategory::format, "",
                     [format](std::string_view response) { return tecm::grade_format(response, format).correct; }});
    tasks.push_back({"code-" + std::to_string(i), tecm::TaskCategory::code, "",
                     [output_cases](std::string_view response) {
                       return tecm::grade_multi_case(response, output_cases).correct;
                     }});
  }
  tecm::EvalSuiteRunner runner;
  const auto start = std::chrono::steady_clock::now();
  const auto result = runner.run(std::move(tasks), [](const tecm::EvalTask& task) {
    if (task.category == tecm::TaskCategory::math) return std::string("\\boxed{42}");
    if (task.category == tecm::TaskCategory::format) return std::string("{\"answer\":42}");
    return std::string("ok");
  });
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const double samples_per_second = elapsed > 0.0 ? static_cast<double>(result.total) / elapsed : 0.0;
  std::cout << "samples=" << result.total << " passed=" << result.passed
            << " seconds=" << elapsed << " samples/sec=" << samples_per_second << '\n';
}

#include "tecm/runner.hpp"
#include <cassert>
#include <string>
#include <vector>

int main() {
  std::vector<tecm::EvalTask> tasks{
      {"z", tecm::TaskCategory::custom, "", [](std::string_view s) { return s == "z"; }},
      {"a", tecm::TaskCategory::custom, "", [](std::string_view s) { return s == "a"; }}};
  tecm::EvalSuiteRunner runner;
  const auto provider = [](const tecm::EvalTask& task) { return task.id; };
  const auto one = runner.run(tasks, provider);
  const auto two = runner.run(tasks, provider);
  assert(one.json_report() == two.json_report());
  assert(one.markdown_report() == two.markdown_report());
}

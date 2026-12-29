#include "tecm/runner.hpp"
#include <cassert>
#include <string>
#include <vector>

int main() {
  std::vector<tecm::EvalTask> tasks;
  tasks.push_back({"b", tecm::TaskCategory::format, "", [](std::string_view s) { return s == "ok"; }});
  tasks.push_back({"a", tecm::TaskCategory::math, "", [](std::string_view s) { return s == "yes"; }});
  tecm::EvalSuiteRunner runner;
  const auto run = runner.run(tasks, [](const tecm::EvalTask& task) {
    return task.id == "a" ? std::string("yes") : std::string("bad");
  });
  assert(run.results.size() == 2 && run.results[0].id == "a" && run.results[1].id == "b");
  assert(run.passed == 1 && run.total == 2 && run.by_category.size() == 2);
  assert(run.json_report().find("\"passed\":1") != std::string::npos);
  assert(run.markdown_report().find("Evaluation report") != std::string::npos);
  const auto candidate = runner.run(tasks, [](const tecm::EvalTask& task) {
    return task.category == tecm::TaskCategory::format ? std::string("ok") : std::string("yes");
  });
  const auto diff = tecm::compare_runs(run, candidate);
  assert(diff.improved == 1 && diff.regressed == 0 && diff.changed.size() == 1);
  assert(diff.json_report().find("improved") != std::string::npos);
  const auto missing = tecm::compare_runs(candidate, run);
  assert(missing.regressed == 1);
}

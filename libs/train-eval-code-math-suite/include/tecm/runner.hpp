#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace tecm {

enum class TaskCategory { math, format, code, custom };
std::string_view category_name(TaskCategory category);

struct EvalTask {
  std::string id;
  TaskCategory category{TaskCategory::custom};
  std::string prompt;
  std::function<bool(std::string_view)> grader;
};

using CandidateProvider = std::function<std::string(const EvalTask&)>;

struct TaskResult {
  std::string id;
  TaskCategory category{TaskCategory::custom};
  std::string response;
  bool correct{};
};

struct CategoryScore {
  std::size_t passed{};
  std::size_t total{};
  double accuracy{};
};

struct SuiteRun {
  std::vector<TaskResult> results;
  std::map<TaskCategory, CategoryScore> by_category;
  std::size_t passed{};
  std::size_t total{};
  double accuracy{};

  std::string json_report() const;
  std::string markdown_report() const;
};

class EvalSuiteRunner {
 public:
  SuiteRun run(std::vector<EvalTask> tasks, const CandidateProvider& provider) const;
};

struct TaskDiff {
  std::string id;
  bool baseline_correct{};
  bool candidate_correct{};
};

struct DiffReport {
  std::size_t baseline_passed{};
  std::size_t candidate_passed{};
  std::size_t improved{};
  std::size_t regressed{};
  std::vector<TaskDiff> changed;
  std::string json_report() const;
  std::string markdown_report() const;
};

DiffReport compare_runs(const SuiteRun& baseline, const SuiteRun& candidate);

}  // namespace tecm

#include "tecm/runner.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <utility>

namespace tecm {

std::string_view category_name(TaskCategory category) {
  switch (category) {
    case TaskCategory::math: return "math";
    case TaskCategory::format: return "format";
    case TaskCategory::code: return "code";
    case TaskCategory::custom: return "custom";
  }
  return "custom";
}

namespace {

std::string json_escape(std::string_view text) {
  std::string result;
  result.reserve(text.size() + 8);
  for (const char ch : text) {
    switch (ch) {
      case '"': result += "\\\""; break;
      case '\\': result += "\\\\"; break;
      case '\n': result += "\\n"; break;
      case '\r': result += "\\r"; break;
      case '\t': result += "\\t"; break;
      case '\b': result += "\\b"; break;
      case '\f': result += "\\f"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          constexpr char hex[] = "0123456789abcdef";
          const auto value = static_cast<unsigned char>(ch);
          result += "\\u00";
          result += hex[value >> 4];
          result += hex[value & 0x0f];
        } else {
          result += ch;
        }
        break;
    }
  }
  return result;
}

std::string fixed(double value) {
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(6) << value;
  return stream.str();
}

}  // namespace

SuiteRun EvalSuiteRunner::run(std::vector<EvalTask> tasks,
                              const CandidateProvider& provider) const {
  std::sort(tasks.begin(), tasks.end(), [](const EvalTask& a, const EvalTask& b) {
    if (a.id != b.id) return a.id < b.id;
    return static_cast<int>(a.category) < static_cast<int>(b.category);
  });
  SuiteRun run;
  run.results.reserve(tasks.size());
  for (const auto& task : tasks) {
    const std::string response = provider ? provider(task) : std::string{};
    const bool correct = task.grader ? task.grader(response) : false;
    run.results.push_back({task.id, task.category, response, correct});
    auto& score = run.by_category[task.category];
    ++score.total;
    ++run.total;
    if (correct) {
      ++score.passed;
      ++run.passed;
    }
  }
  for (auto& [category, score] : run.by_category) {
    score.accuracy = score.total == 0 ? 0.0 : static_cast<double>(score.passed) / score.total;
  }
  run.accuracy = run.total == 0 ? 0.0 : static_cast<double>(run.passed) / run.total;
  return run;
}

std::string SuiteRun::json_report() const {
  std::ostringstream out;
  out << "{\"accuracy\":" << fixed(accuracy) << ",\"passed\":" << passed
      << ",\"total\":" << total << ",\"categories\":[";
  bool first = true;
  for (const auto& [category, score] : by_category) {
    if (!first) out << ',';
    first = false;
    out << "{\"name\":\"" << category_name(category) << "\",\"accuracy\":"
        << fixed(score.accuracy) << ",\"passed\":" << score.passed
        << ",\"total\":" << score.total << '}';
  }
  out << "],\"results\":[";
  for (std::size_t i = 0; i < results.size(); ++i) {
    if (i) out << ',';
    const auto& result = results[i];
    out << "{\"id\":\"" << json_escape(result.id) << "\",\"category\":\""
        << category_name(result.category) << "\",\"correct\":"
        << (result.correct ? "true" : "false") << ",\"response\":\""
        << json_escape(result.response) << "\"}";
  }
  out << "]}";
  return out.str();
}

std::string SuiteRun::markdown_report() const {
  std::ostringstream out;
  out << "# Evaluation report\n\n"
      << "Overall accuracy: " << fixed(accuracy) << " (" << passed << '/' << total << ")\n\n"
      << "| Category | Passed | Total | Accuracy |\n|---|---:|---:|---:|\n";
  for (const auto& [category, score] : by_category) {
    out << "| " << category_name(category) << " | " << score.passed << " | " << score.total
        << " | " << fixed(score.accuracy) << " |\n";
  }
  out << "\n| Task | Category | Correct |\n|---|---|---|\n";
  for (const auto& result : results) {
    out << "| " << result.id << " | " << category_name(result.category) << " | "
        << (result.correct ? "yes" : "no") << " |\n";
  }
  return out.str();
}

DiffReport compare_runs(const SuiteRun& baseline, const SuiteRun& candidate) {
  DiffReport report;
  report.baseline_passed = baseline.passed;
  report.candidate_passed = candidate.passed;
  std::map<std::string, bool> base;
  std::map<std::string, bool> current;
  for (const auto& result : baseline.results) base[result.id] = result.correct;
  for (const auto& result : candidate.results) current[result.id] = result.correct;
  std::map<std::string, bool> ids = base;
  ids.insert(current.begin(), current.end());
  for (const auto& entry : ids) {
    const auto& id = entry.first;
    const auto before_it = base.find(id);
    const auto current_it = current.find(id);
    const bool before = before_it != base.end() && before_it->second;
    const bool after = current_it != current.end() && current_it->second;
    if (before != after) {
      report.changed.push_back({id, before, after});
      if (after) ++report.improved; else ++report.regressed;
    }
  }
  std::sort(report.changed.begin(), report.changed.end(),
            [](const TaskDiff& a, const TaskDiff& b) { return a.id < b.id; });
  return report;
}

std::string DiffReport::json_report() const {
  std::ostringstream out;
  out << "{\"baseline_passed\":" << baseline_passed << ",\"candidate_passed\":"
      << candidate_passed << ",\"improved\":" << improved << ",\"regressed\":"
      << regressed << ",\"changed\":[";
  for (std::size_t i = 0; i < changed.size(); ++i) {
    if (i) out << ',';
    out << "{\"id\":\"" << json_escape(changed[i].id) << "\",\"baseline_correct\":"
        << (changed[i].baseline_correct ? "true" : "false") << ",\"candidate_correct\":"
        << (changed[i].candidate_correct ? "true" : "false") << '}';
  }
  out << "]}";
  return out.str();
}

std::string DiffReport::markdown_report() const {
  std::ostringstream out;
  out << "# Evaluation diff\n\nBaseline passed: " << baseline_passed
      << "\nCandidate passed: " << candidate_passed << "\nImproved: " << improved
      << "\nRegressed: " << regressed << "\n\n";
  out << "| Task | Baseline | Candidate |\n|---|---|---|\n";
  for (const auto& item : changed) {
    out << "| " << item.id << " | " << (item.baseline_correct ? "pass" : "fail")
        << " | " << (item.candidate_correct ? "pass" : "fail") << " |\n";
  }
  return out.str();
}

}  // namespace tecm

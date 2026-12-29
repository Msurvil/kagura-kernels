#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace tecm {

struct FormatConstraints {
  std::size_t min_words{};
  std::size_t max_words{};
  std::size_t min_lines{};
  std::size_t max_lines{};
  std::vector<std::string> required_sections;
  std::vector<std::string> required_json_keys;
  bool require_valid_json{};
};

struct FormatGrade {
  bool correct{};
  bool valid_json{};
  std::size_t word_count{};
  std::size_t line_count{};
  std::vector<std::string> missing_sections;
  std::vector<std::string> missing_json_keys;
};

FormatGrade grade_format(std::string_view response,
                         const FormatConstraints& constraints);

}  // namespace tecm

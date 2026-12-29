#include "tecm/format_grader.hpp"

#include <cctype>
#include <cstdlib>
#include <string>
#include <unordered_set>

namespace tecm {
namespace {

std::size_t count_words(std::string_view text) {
  std::size_t count = 0;
  bool in_word = false;
  for (const unsigned char ch : text) {
    const bool word = std::isalnum(ch) != 0 || ch == '_';
    if (word && !in_word) ++count;
    in_word = word;
  }
  return count;
}

std::size_t count_lines(std::string_view text) {
  if (text.empty()) return 0;
  std::size_t count = 1;
  for (const char ch : text) if (ch == '\n') ++count;
  return count;
}

void skip_space(std::string_view text, std::size_t& pos) {
  while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
}

bool parse_json_string(std::string_view text, std::size_t& pos, std::string& out) {
  if (pos >= text.size() || text[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < text.size()) {
    const char ch = text[pos++];
    if (ch == '"') return true;
    if (ch == '\\') {
      if (pos >= text.size()) return false;
      const char escaped = text[pos++];
      if (escaped == 'u') {
        if (pos + 4 > text.size()) return false;
        for (std::size_t i = 0; i < 4; ++i) {
          const unsigned char hex = static_cast<unsigned char>(text[pos++]);
          if (!std::isxdigit(hex)) return false;
        }
      } else if (escaped != '"' && escaped != '\\' && escaped != '/' && escaped != 'b' &&
                 escaped != 'f' && escaped != 'n' && escaped != 'r' && escaped != 't') {
        return false;
      }
    } else if (static_cast<unsigned char>(ch) < 0x20) {
      return false;
    } else {
      out.push_back(ch);
    }
  }
  return false;
}

bool is_json_number(std::string_view token) {
  if (token.empty()) return false;
  std::size_t pos = 0;
  if (token[pos] == '-') {
    if (++pos == token.size()) return false;
  }
  if (token[pos] == '0') {
    ++pos;
    if (pos < token.size() && std::isdigit(static_cast<unsigned char>(token[pos]))) return false;
  } else {
    if (pos == token.size() || token[pos] < '1' || token[pos] > '9') return false;
    while (pos < token.size() && std::isdigit(static_cast<unsigned char>(token[pos]))) ++pos;
  }
  if (pos < token.size() && token[pos] == '.') {
    ++pos;
    const std::size_t fraction_begin = pos;
    while (pos < token.size() && std::isdigit(static_cast<unsigned char>(token[pos]))) ++pos;
    if (pos == fraction_begin) return false;
  }
  if (pos < token.size() && (token[pos] == 'e' || token[pos] == 'E')) {
    ++pos;
    if (pos < token.size() && (token[pos] == '+' || token[pos] == '-')) ++pos;
    const std::size_t exponent_begin = pos;
    while (pos < token.size() && std::isdigit(static_cast<unsigned char>(token[pos]))) ++pos;
    if (pos == exponent_begin) return false;
  }
  return pos == token.size();
}

bool skip_json_value(std::string_view text, std::size_t& pos, int depth) {
  if (depth > 64) return false;
  skip_space(text, pos);
  if (pos >= text.size()) return false;
  if (text[pos] == '"') {
    std::string ignored;
    return parse_json_string(text, pos, ignored);
  }
  if (text[pos] == '{' || text[pos] == '[') {
    const char open = text[pos], close = open == '{' ? '}' : ']';
    ++pos;
    skip_space(text, pos);
    if (pos < text.size() && text[pos] == close) { ++pos; return true; }
    while (pos < text.size()) {
      if (open == '{') {
        std::string key;
        if (!parse_json_string(text, pos, key)) return false;
        skip_space(text, pos);
        if (pos >= text.size() || text[pos++] != ':') return false;
      }
      if (!skip_json_value(text, pos, depth + 1)) return false;
      skip_space(text, pos);
      if (pos < text.size() && text[pos] == close) { ++pos; return true; }
      if (pos >= text.size() || text[pos++] != ',') return false;
      skip_space(text, pos);
    }
    return false;
  }
  const std::size_t begin = pos;
  while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' &&
         !std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  const std::string token(text.substr(begin, pos - begin));
  return token == "true" || token == "false" || token == "null" || is_json_number(token);
}

bool parse_json_object(std::string_view text, std::unordered_set<std::string>& keys) {
  std::size_t pos = 0;
  skip_space(text, pos);
  if (pos >= text.size() || text[pos++] != '{') return false;
  skip_space(text, pos);
  if (pos < text.size() && text[pos] == '}') { ++pos; skip_space(text, pos); return pos == text.size(); }
  while (pos < text.size()) {
    std::string key;
    if (!parse_json_string(text, pos, key)) return false;
    keys.insert(key);
    skip_space(text, pos);
    if (pos >= text.size() || text[pos++] != ':') return false;
    if (!skip_json_value(text, pos, 0)) return false;
    skip_space(text, pos);
    if (pos < text.size() && text[pos] == '}') { ++pos; skip_space(text, pos); return pos == text.size(); }
    if (pos >= text.size() || text[pos++] != ',') return false;
    skip_space(text, pos);
  }
  return false;
}

}  // namespace

FormatGrade grade_format(std::string_view response, const FormatConstraints& constraints) {
  FormatGrade result;
  result.word_count = count_words(response);
  result.line_count = count_lines(response);
  for (const auto& section : constraints.required_sections) {
    if (response.find(section) == std::string_view::npos) result.missing_sections.push_back(section);
  }
  std::unordered_set<std::string> keys;
  if (constraints.require_valid_json || !constraints.required_json_keys.empty()) {
    result.valid_json = parse_json_object(response, keys);
  }
  for (const auto& key : constraints.required_json_keys) {
    if (keys.find(key) == keys.end()) result.missing_json_keys.push_back(key);
  }
  const bool words_ok = result.word_count >= constraints.min_words &&
                        (constraints.max_words == 0 || result.word_count <= constraints.max_words);
  const bool lines_ok = result.line_count >= constraints.min_lines &&
                        (constraints.max_lines == 0 || result.line_count <= constraints.max_lines);
  const bool json_ok = (!constraints.require_valid_json && constraints.required_json_keys.empty()) ||
                       (result.valid_json && result.missing_json_keys.empty());
  result.correct = words_ok && lines_ok && result.missing_sections.empty() && json_ok;
  return result;
}

}  // namespace tecm

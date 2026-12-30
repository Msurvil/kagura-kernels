#include "scanner.hpp"

#include <algorithm>
#include <string_view>
#include <vector>

namespace data_code_fim::detail {
namespace {

using Text = std::string_view;

void add(BoundaryMap& map, std::size_t begin, std::size_t end, SpanType type) {
  if (begin < end) map.spans.push_back({begin, end, type});
}

bool word(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
         c == '_' || c == '$' || static_cast<unsigned char>(c) >= 0x80;
}

bool newline(char c) {
  return c == '\n' || c == '\r';
}

std::size_t line_end(Text s, std::size_t i) {
  return std::min(s.find_first_of("\r\n", i), s.size());
}

std::size_t after_newline(Text s, std::size_t i) {
  return i + (s.substr(i).starts_with("\r\n") ? 2 : 1);
}

std::size_t comment_end(Text s, std::size_t i, bool nested) {
  std::size_t depth = 1;
  for (i += 2; i < s.size();) {
    if (s.substr(i).starts_with("*/")) {
      if (--depth == 0) return i + 2;
      i += 2;
    } else if (nested && s.substr(i).starts_with("/*")) {
      ++depth;
      i += 2;
    } else {
      ++i;
    }
  }
  return i;
}

std::size_t quote_end(Text s, std::size_t i, Language language) {
  const char quote = s[i];
  const bool triple = language == Language::Python && s.size() - i >= 3 &&
                      s[i + 1] == quote && s[i + 2] == quote;
  const Text closing = s.substr(i, triple ? 3 : 1);
  i += closing.size();
  while (i < s.size()) {
    if (s[i] == '\\') {
      ++i;
      if (i < s.size()) i = newline(s[i]) ? after_newline(s, i) : i + 1;
    } else if (s.substr(i).starts_with(closing)) {
      return i + closing.size();
    } else if (newline(s[i]) && !triple && quote != '`' && language != Language::Rust) {
      break;
    } else {
      ++i;
    }
  }
  return i;
}

// Prefix is the word immediately before the possible delimiter.
std::size_t raw_end(Text s, Text prefix, std::size_t pos, Language language) {
  if (language == Language::Cpp && (prefix == "R" || prefix == "u8R" || prefix == "uR" ||
      prefix == "UR" || prefix == "LR") && s.substr(pos).starts_with('"')) {
    const auto header = s.substr(pos + 1, 17);
    const auto open = header.find_first_of("( )\\\t\r\n");
    if (open != Text::npos && header[open] == '(') {
      const auto closing = s.substr(pos + 1, open);
      auto i = pos + open + 2;
      while ((i = s.find(')', i)) != Text::npos) {
        ++i;
        if (s.substr(i).starts_with(closing) && s.substr(i + open).starts_with('"')) {
          return i + open + 1;
        }
      }
      return s.size();
    }
  }
  if (language == Language::Rust && (prefix == "r" || prefix == "br" || prefix == "cr")) {
    auto i = pos;
    while (i < s.size() && s[i] == '#') ++i;
    if (i != s.size() && s[i] == '"') {
      const auto hashes = s.substr(pos, i - pos);
      while ((i = s.find('"', i + 1)) != Text::npos) {
        if (s.substr(i + 1).starts_with(hashes)) return i + 1 + hashes.size();
      }
      return s.size();
    }
  }
  return pos;
}

bool rust_lifetime(Text s, std::size_t i) {
  if (i + 1 == s.size() || !word(s[i + 1])) return false;
  auto p = i + 2;
  while (!is_utf8_boundary(s, p)) ++p;
  return p == s.size() || s[p] != '\'';
}

bool regex_position(Text previous) {
  return previous.empty() || previous == "=" || previous == "(" || previous == "[" ||
         previous == "," || previous == ":" || previous == "return" || previous == "=>" ||
         previous == "!" || previous == "?" || previous == ";" || previous == "{";
}

std::size_t regex_end(Text s, std::size_t start) {
  bool in_class = false;
  for (auto i = start + 1; i < s.size() && !newline(s[i]); ++i) {
    if (s[i] == '\\' && i + 1 < s.size() && !newline(s[i + 1])) ++i;
    else if (s[i] == '[') in_class = true;
    else if (s[i] == ']') in_class = false;
    else if (s[i] == '/' && !in_class) return i + 1;
  }
  return start + 1;
}

struct Token {
  std::size_t begin;
  std::size_t end;
  Text text(Text s) const { return s.substr(begin, end - begin); }
};

using Tokens = std::vector<Token>;

// Opaque literals and comments cannot introduce punctuation or internal line cuts.
Tokens tokenize(BoundaryMap& map, Language language) {
  const auto s = map.source;
  const bool python = language == Language::Python;
  const bool js = language == Language::TypeScript;
  Tokens tokens;
  Text previous;
  std::size_t line = 0;
  for (std::size_t i = 0; i < s.size();) {
    const auto start = i;
    const auto rest = s.substr(i);
    const char c = s[i];
    if (newline(c)) {
      i = after_newline(s, i);
      add(map, line, i, SpanType::Line);
      line = i;
    } else if (c == ' ' || c == '\t' || c == '\f' || c == '\v') {
      ++i;
      continue;
    } else if ((python && c == '#') || (!python && rest.starts_with("//"))) {
      i = line_end(s, i);
      add(map, start, i, SpanType::Comment);
      continue;
    } else if (!python && rest.starts_with("/*")) {
      i = comment_end(s, i, language == Language::Rust);
      add(map, start, i, SpanType::Comment);
      continue;
    } else if (word(c)) {
      while (i < s.size() && word(s[i])) ++i;
      i = raw_end(s, s.substr(start, i - start), i, language);
    } else if (c == '\'' && ((language == Language::Rust && rust_lifetime(s, i)) ||
               (language == Language::Cpp && i > 0 && s[i - 1] >= '0' && s[i - 1] <= '9' &&
                i + 1 < s.size() && word(s[i + 1])))) {
      ++i;
    } else if (c == '"' || c == '\'' || (js && c == '`')) {
      i = quote_end(s, i, language);
    } else if (js && c == '/' && regex_position(previous)) {
      i = regex_end(s, i);
    } else {
      i += rest.starts_with("=>") ? 2 : 1;
    }
    tokens.push_back({start, i});
    if (!newline(c)) previous = tokens.back().text(s);
  }
  add(map, line, s.size(), SpanType::Line);
  return tokens;
}

bool control(Text t) {
  return t == "if" || t == "else" || t == "while" || t == "switch" || t == "for" ||
         t == "try" || t == "catch" || t == "do" || t == "match" || t == "return";
}

struct Segment {
  std::size_t begin = Text::npos;
  std::size_t end = 0;
  std::size_t depth = 0;
  bool signature = false;
  bool guarded = false;
  bool assignment = false;
};

struct Brace {
  std::size_t open;
  bool function;
  Segment enclosing;
};

void brace_syntax(BoundaryMap& map, const Tokens& tokens, Language language) {
  const auto s = map.source;
  const bool js = language == Language::TypeScript;
  std::vector<Brace> stack;
  Segment part;
  for (std::size_t k = 0; k < tokens.size(); ++k) {
    const auto token = tokens[k];
    const auto t = token.text(s);
    if (newline(t.front())) {
      // Keep a possible method signature when the opening brace is on the next line.
      if (js && part.begin != Text::npos && part.depth == 0 &&
          (k + 1 == tokens.size() || tokens[k + 1].text(s) != "{")) {
        const char last = s[part.end - 1];
        if (word(last) || last == ')' || last == ']' || last == '}' || last == '"' ||
            last == '\'' || last == '`') {
          add(map, part.begin, part.end, SpanType::Statement);
          part = {};
        }
      }
      continue;
    }
    if (t == "#" && language == Language::Cpp && part.begin == Text::npos) {
      while (k + 1 < tokens.size()) {
        if (newline(s[tokens[k + 1].begin]) && tokens[k].text(s) != "\\") break;
        ++k;
      }
      continue;
    }
    if (t == "{") {
      const bool function = part.signature && !part.guarded;
      if (function) add(map, part.begin, part.end, SpanType::FunctionHeader);
      // An initializer or callback can sit inside a larger statement.
      const bool expression = part.depth != 0 || part.assignment;
      stack.push_back({token.begin, function, expression ? part : Segment{}});
      part = {};
    } else if (t == "}") {
      part = {};
      if (stack.empty()) continue;
      const auto frame = stack.back();
      stack.pop_back();
      add(map, frame.open, token.end, SpanType::Block);
      if (frame.function) add(map, frame.open + 1, token.begin, SpanType::FunctionBody);
      part = frame.enclosing;
      if (part.begin != Text::npos) part.end = token.end;
    } else if (t == ";" && part.depth == 0) {
      if (part.begin != Text::npos) add(map, part.begin, token.end, SpanType::Statement);
      part = {};
    } else {
      if (part.begin == Text::npos) part.begin = token.begin;
      part.end = token.end;
      if (part.depth == 0) {
        if (control(t)) part.guarded = true;
        if (t == "=") part.assignment = true;
        if ((language == Language::Rust && t == "fn") ||
            (js && (t == "function" || t == "=>"))) part.signature = true;
      }
      if (t == "(" || t == "[") ++part.depth;
      if ((t == ")" || t == "]") && part.depth > 0) {
        --part.depth;
        if (t == ")" && part.depth == 0 && language != Language::Rust) part.signature = true;
      }
    }
  }
  if (js && part.begin != Text::npos && part.depth == 0) {
    add(map, part.begin, part.end, SpanType::Statement);
  }
}

bool suite_keyword(Text word) {
  return word == "def" || word == "class" || word == "if" || word == "elif" ||
         word == "else" || word == "for" || word == "while" || word == "try" ||
         word == "except" || word == "finally" || word == "with" ||
         word == "match" || word == "case";
}

struct Suite {
  std::size_t indentation;
  std::size_t header;
  std::size_t body;
  bool function;
};

void python_syntax(BoundaryMap& map, const Tokens& tokens) {
  const auto s = map.source;
  std::vector<Suite> stack;
  auto close_suite = [&](std::size_t end) {
    const auto top = stack.back();
    stack.pop_back();
    if (top.body < end) {
      add(map, top.header, end, SpanType::Block);
      if (top.function) add(map, top.body, end, SpanType::FunctionBody);
    }
  };
  std::size_t line = 0;
  std::size_t k = 0;
  while (k < tokens.size()) {
    if (newline(s[tokens[k].begin])) {
      line = tokens[k++].end;
      continue;
    }
    const auto header = tokens[k].begin;
    std::size_t indentation = 0;
    for (auto i = line; i < header; ++i) {
      indentation += s[i] == '\t' ? 8 - indentation % 8 : 1;
    }
    while (!stack.empty() && stack.back().indentation >= indentation) close_suite(line);
    Text keyword = tokens[k].text(s);
    if (keyword == "async" && k + 1 < tokens.size()) keyword = tokens[k + 1].text(s);

    // Walk a logical line, including bracketed or backslash continuations.
    std::size_t depth = 0;
    auto statement = header;
    std::size_t end = header;
    auto colon = Text::npos;
    for (; k < tokens.size(); ++k) {
      const auto token = tokens[k];
      const Text t = token.text(s);
      if (newline(t.front())) {
        if (depth == 0 && tokens[k - 1].text(s) != "\\") break;
        continue;
      }
      if (t == "[" || t == "(" || t == "{") ++depth;
      if ((t == "]" || t == ")" || t == "}") && depth > 0) --depth;
      if (statement == Text::npos) statement = token.begin;
      end = token.end;
      if (depth != 0) continue;
      if (t == ":" && colon == Text::npos && suite_keyword(keyword)) {
        colon = end;
        if (keyword == "def") add(map, header, end, SpanType::FunctionHeader);
        statement = Text::npos;
      } else if (t == ";") {
        add(map, statement, end, SpanType::Statement);
        statement = Text::npos;
      }
    }
    if (statement != Text::npos) add(map, statement, end, SpanType::Statement);
    line = k < tokens.size() ? tokens[k++].end : s.size();
    if (colon == Text::npos) continue;
    if (end > colon) {
      add(map, header, end, SpanType::Block);
      if (keyword == "def") add(map, colon, end, SpanType::FunctionBody);
    } else {
      stack.push_back({indentation, header, line, keyword == "def"});
    }
  }
  while (!stack.empty()) close_suite(s.size());
}

}  // namespace

void scan_syntax(BoundaryMap& map, Language language) {
  if (language == Language::Unknown) {
    for (std::size_t begin = 0; begin < map.source.size();) {
      auto end = line_end(map.source, begin);
      if (end < map.source.size()) end = after_newline(map.source, end);
      add(map, begin, end, SpanType::Line);
      begin = end;
    }
    return;
  }
  const auto tokens = tokenize(map, language);
  if (language == Language::Python) python_syntax(map, tokens);
  else brace_syntax(map, tokens, language);
}

}  // namespace data_code_fim::detail

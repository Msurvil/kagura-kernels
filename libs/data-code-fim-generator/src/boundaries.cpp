#include "scanner.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace data_code_fim {
namespace {

// Return zero on an invalid scalar, including overlong encodings and surrogates.
std::size_t character_width(std::string_view text, std::size_t i) noexcept {
  const auto lead = static_cast<unsigned char>(text[i]);
  const auto left = text.size() - i;
  if (lead < 0x80) {
    return lead == '\r' && left > 1 && text[i + 1] == '\n' ? 2 : 1;
  }
  if (lead < 0xc2 || lead > 0xf4) return 0;
  const std::size_t width = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
  if (left < width) return 0;
  for (std::size_t j = 1; j < width; ++j) {
    if ((static_cast<unsigned char>(text[i + j]) & 0xc0) != 0x80) return 0;
  }
  const auto second = static_cast<unsigned char>(text[i + 1]);
  if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
      (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) return 0;
  return width;
}

std::size_t last_cut(const std::vector<std::size_t>& ends, std::size_t limit) {
  const auto it = std::upper_bound(ends.begin(), ends.end(), limit);
  return it == ends.begin() ? 0 : *std::prev(it);
}

}  // namespace

bool valid_utf8(std::string_view text) noexcept {
  for (std::size_t i = 0; i < text.size();) {
    const auto width = character_width(text, i);
    if (width == 0) return false;
    i += width;
  }
  return true;
}

bool is_utf8_boundary(std::string_view text, std::size_t offset) noexcept {
  return offset == text.size() ||
         (offset < text.size() && (static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80);
}

Language language_from_path(std::string_view path) noexcept {
  const auto dot = path.rfind('.');
  if (dot == path.npos) return Language::Unknown;
  const auto ext = path.substr(dot + 1);
  if (ext == "c" || ext == "C" || ext == "cc" || ext == "cpp" || ext == "cxx" ||
      ext == "h" || ext == "hh" || ext == "hpp" || ext == "hxx" || ext == "cu" ||
      ext == "cuh") return Language::Cpp;
  if (ext == "py" || ext == "pyi" || ext == "pyw") return Language::Python;
  if (ext == "rs") return Language::Rust;
  if (ext == "ts" || ext == "tsx" || ext == "js" || ext == "jsx" || ext == "mjs" ||
      ext == "cjs" || ext == "mts" || ext == "cts") return Language::TypeScript;
  return Language::Unknown;
}

std::string_view language_name(Language language) noexcept {
  switch (language) {
    case Language::Cpp: return "cpp";
    case Language::Python: return "python";
    case Language::Rust: return "rust";
    case Language::TypeScript: return "typescript";
    default: return "unknown";
  }
}

std::string_view span_type_name(SpanType type) noexcept {
  switch (type) {
    case SpanType::Line: return "line";
    case SpanType::Block: return "block";
    case SpanType::FunctionHeader: return "function_header";
    case SpanType::FunctionBody: return "function_body";
    case SpanType::Comment: return "comment";
    case SpanType::Statement: return "statement";
    case SpanType::MidLine: return "mid_line";
  }
  return "unknown";
}

std::string_view format_name(FimFormat format) noexcept {
  return format == FimFormat::PSM ? "PSM" : "SPM";
}

BoundaryMap scan_boundaries(std::string_view source, Language language) {
  BoundaryMap map{source, {}, {}};
  map.cuts.reserve(source.size() + 1);
  for (std::size_t i = 0; i < source.size();) {
    map.cuts.push_back(i);
    const auto width = character_width(source, i);
    if (width == 0) throw std::invalid_argument("Invalid UTF-8 source");
    i += width;
  }
  map.cuts.push_back(source.size());
  detail::scan_syntax(map, language);
  return map;
}

ChunkCursor::ChunkCursor(const BoundaryMap& map, std::size_t max_bytes)
    : map_(map), max_bytes_(max_bytes) {
  if (max_bytes == 0) throw std::invalid_argument("Chunk budget must be positive");
  if (max_bytes < 4) {
    for (std::size_t i = 1; i < map.cuts.size(); ++i) {
      if (map.cuts[i] - map.cuts[i - 1] > max_bytes) {
        throw std::invalid_argument("Chunk budget cannot fit a character");
      }
    }
  }
  for (auto span : map.spans) {
    if (span.type == SpanType::Line) lines_.push_back(span.end);
    else if (span.type != SpanType::FunctionBody) syntax_.push_back(span.end);
    if (span.type == SpanType::Block) {
      // Keep the line ending with the closing brace. A Python suite generally
      // includes its final newline already.
      auto end = span.end;
      if (map.source[end - 1] != '\r' && map.source[end - 1] != '\n') {
        if (map.source.substr(end).starts_with("\r\n")) end += 2;
        else if (end < map.source.size() && (map.source[end] == '\r' || map.source[end] == '\n')) ++end;
        else continue;
      }
      blocks_.push_back(end);
    }
  }
  std::sort(blocks_.begin(), blocks_.end());
  std::sort(syntax_.begin(), syntax_.end());
}

bool ChunkCursor::next(std::string_view& chunk) noexcept {
  const auto size = map_.source.size();
  if (begin_ >= size) return false;
  const auto limit = begin_ + std::min(max_bytes_, size - begin_);
  auto end = limit == size ? limit : last_cut(blocks_, limit);
  if (end <= begin_) end = last_cut(lines_, limit);
  if (end <= begin_) end = last_cut(syntax_, limit);
  if (end <= begin_) end = last_cut(map_.cuts, limit);
  if (end <= begin_) return false;
  chunk = map_.source.substr(begin_, end - begin_);
  begin_ = end;
  return true;
}

std::vector<std::string_view> chunk_source(const BoundaryMap& map, std::size_t max_bytes) {
  ChunkCursor cursor(map, max_bytes);
  std::vector<std::string_view> chunks;
  std::string_view chunk;
  while (cursor.next(chunk)) chunks.push_back(chunk);
  return chunks;
}

}  // namespace data_code_fim

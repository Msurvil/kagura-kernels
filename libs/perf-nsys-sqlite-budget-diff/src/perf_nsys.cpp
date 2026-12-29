#include "perf_nsys/perf_nsys.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace perf_nsys {
namespace {

bool ascii_ieq(char a, char b) noexcept {
  if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + ('a' - 'A'));
  if (b >= 'A' && b <= 'Z') b = static_cast<char>(b + ('a' - 'A'));
  return a == b;
}

bool contains_ci(std::string_view haystack, std::string_view needle) noexcept {
  if (needle.empty() || needle.size() > haystack.size()) return needle.empty();
  for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    bool same = true;
    for (std::size_t j = 0; j < needle.size(); ++j) {
      if (!ascii_ieq(haystack[i + j], needle[j])) {
        same = false;
        break;
      }
    }
    if (same) return true;
  }
  return false;
}

bool equal_ci(std::string_view left, std::string_view right) noexcept {
  if (left.size() != right.size()) return false;
  for (std::size_t i = 0; i < left.size(); ++i) if (!ascii_ieq(left[i], right[i])) return false;
  return true;
}

bool parse_uint(std::string_view text, std::uint32_t& value) noexcept {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
  if (text.empty()) return false;
  std::uint32_t parsed = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) return false;
  value = parsed;
  return true;
}

bool parse_double(std::string_view text, double& value) noexcept {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
  if (text.empty()) return false;
  double parsed = 0.0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed,
                                      std::chars_format::general);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !std::isfinite(parsed)) {
    return false;
  }
  value = parsed;
  return true;
}

bool split_csv_line(std::string_view line, char delimiter, std::vector<std::string_view>& fields) {
  fields.clear();
  std::size_t begin = 0;
  bool quoted = false;
  for (std::size_t i = 0; i <= line.size(); ++i) {
    const char c = i < line.size() ? line[i] : delimiter;
    if (c == '"') {
      if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
        ++i;
      } else {
        quoted = !quoted;
      }
    } else if (c == delimiter && !quoted) {
      std::size_t first = begin;
      std::size_t last = i;
      while (first < last && (line[first] == ' ' || line[first] == '\t')) ++first;
      while (last > first && (line[last - 1] == ' ' || line[last - 1] == '\t')) --last;
      if (last > first && line[first] == '"' && line[last - 1] == '"') {
        ++first;
        --last;
      }
      fields.emplace_back(line.data() + first, last - first);
      begin = i + 1;
    }
  }
  return !quoted;
}

bool header_word(std::string_view value, std::string_view wanted) noexcept {
  return contains_ci(value, wanted);
}

struct CsvColumns {
  std::size_t round = std::numeric_limits<std::size_t>::max();
  std::size_t start = std::numeric_limits<std::size_t>::max();
  std::size_t duration = std::numeric_limits<std::size_t>::max();
  std::size_t name = std::numeric_limits<std::size_t>::max();
  bool header = false;
};

CsvColumns detect_columns(const std::vector<std::string_view>& fields) {
  CsvColumns columns;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const std::string_view field = fields[i];
    if (header_word(field, "round") || header_word(field, "iteration")) columns.round = i;
    else if (header_word(field, "duration") || header_word(field, "dur")) columns.duration = i;
    else if (header_word(field, "start") || header_word(field, "timestamp") || header_word(field, "time")) columns.start = i;
    else if (header_word(field, "name") || header_word(field, "event") || header_word(field, "label") || header_word(field, "kernel")) columns.name = i;
  }
  columns.header = columns.name != std::numeric_limits<std::size_t>::max() &&
                   columns.duration != std::numeric_limits<std::size_t>::max();
  if (!columns.header) {
    columns.round = fields.size() >= 4 ? 0 : std::numeric_limits<std::size_t>::max();
    columns.start = fields.size() >= 4 ? 1 : std::numeric_limits<std::size_t>::max();
    columns.duration = fields.size() >= 2 ? fields.size() - 1 : std::numeric_limits<std::size_t>::max();
    columns.name = fields.size() >= 3 ? fields.size() - 2 : std::numeric_limits<std::size_t>::max();
  }
  return columns;
}

bool valid_index(std::size_t index, std::size_t size) noexcept {
  return index != std::numeric_limits<std::size_t>::max() && index < size;
}

ParseResult parse_csv_stream(std::istream& input, const EventSink& sink, char delimiter) {
  ParseResult result;
  if (!sink) {
    result.error = "event sink is empty";
    return result;
  }
  std::string line;
  std::vector<std::string_view> fields;
  CsvColumns columns;
  bool have_columns = false;
  bool delimiter_known = delimiter != 0;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (!delimiter_known) {
      delimiter = line.find('\t') != std::string::npos ? '\t' : ',';
      delimiter_known = true;
    }
    if (!split_csv_line(line, delimiter, fields)) {
      result.error = "line " + std::to_string(line_number) + " has an unterminated quoted field";
      return result;
    }
    if (fields.empty()) continue;
    if (!have_columns) {
      columns = detect_columns(fields);
      have_columns = true;
      if (columns.header) continue;
    }
    if (!valid_index(columns.duration, fields.size()) || !valid_index(columns.name, fields.size())) {
      result.error = "line " + std::to_string(line_number) + " has insufficient columns";
      return result;
    }
    TraceEvent event;
    if (valid_index(columns.round, fields.size()) && !parse_uint(fields[columns.round], event.round)) {
      result.error = "line " + std::to_string(line_number) + " has an invalid round";
      return result;
    }
    if (valid_index(columns.start, fields.size()) && !parse_double(fields[columns.start], event.start_ms)) {
      result.error = "line " + std::to_string(line_number) + " has an invalid start time";
      return result;
    }
    if (!parse_double(fields[columns.duration], event.duration_ms) || event.duration_ms < 0.0) {
      result.error = "line " + std::to_string(line_number) + " has an invalid duration";
      return result;
    }
    event.name = fields[columns.name];
    if (event.name.empty()) {
      result.error = "line " + std::to_string(line_number) + " has an empty event name";
      return result;
    }
    if (!sink(event)) {
      result.error = "event sink rejected line " + std::to_string(line_number);
      return result;
    }
    ++result.records;
  }
  if (input.bad()) {
    result.error = "trace stream read failure";
    return result;
  }
  result.ok = true;
  return result;
}

struct SqlValue {
  enum class Type : std::uint8_t { Null, Integer, Real, Text, Blob } type = Type::Null;
  std::int64_t integer = 0;
  double real = 0.0;
  std::string_view text{};
};

bool read_be16(const std::vector<std::uint8_t>& data, std::size_t at, std::uint16_t& value) noexcept {
  if (at + 2 > data.size()) return false;
  value = static_cast<std::uint16_t>((static_cast<std::uint16_t>(data[at]) << 8) | data[at + 1]);
  return true;
}
bool read_be32(const std::vector<std::uint8_t>& data, std::size_t at, std::uint32_t& value) noexcept {
  if (at + 4 > data.size()) return false;
  value = (static_cast<std::uint32_t>(data[at]) << 24) | (static_cast<std::uint32_t>(data[at + 1]) << 16) |
          (static_cast<std::uint32_t>(data[at + 2]) << 8) | static_cast<std::uint32_t>(data[at + 3]);
  return true;
}

bool read_varint(const std::vector<std::uint8_t>& data, std::size_t& at, std::uint64_t& value) noexcept {
  value = 0;
  for (int i = 0; i < 9; ++i) {
    if (at >= data.size()) return false;
    const std::uint8_t byte = data[at++];
    if (i == 8) {
      value = (value << 8) | byte;
      return true;
    }
    value = (value << 7) | (byte & 0x7fu);
    if ((byte & 0x80u) == 0) return true;
  }
  return false;
}

bool decode_record(const std::vector<std::uint8_t>& data, std::size_t begin, std::size_t length,
                   std::vector<SqlValue>& values) {
  if (length == 0 || begin > data.size() || length > data.size() - begin) return false;
  const std::size_t end = begin + length;
  std::size_t at = begin;
  std::uint64_t header_size = 0;
  if (!read_varint(data, at, header_size) || header_size < 1 || header_size > length || header_size > end - begin) return false;
  const std::size_t payload_begin = begin + static_cast<std::size_t>(header_size);
  if (payload_begin > end) return false;
  std::vector<std::uint64_t> serials;
  while (at < payload_begin) {
    std::uint64_t serial = 0;
    if (!read_varint(data, at, serial)) return false;
    serials.push_back(serial);
  }
  if (at != payload_begin) return false;
  values.clear();
  values.reserve(serials.size());
  std::size_t payload = payload_begin;
  for (std::uint64_t serial : serials) {
    SqlValue value;
    std::size_t bytes = 0;
    if (serial == 0) {
      value.type = SqlValue::Type::Null;
    } else if (serial == 1) {
      bytes = 1; value.type = SqlValue::Type::Integer;
    } else if (serial == 2) {
      bytes = 2; value.type = SqlValue::Type::Integer;
    } else if (serial == 3) {
      bytes = 3; value.type = SqlValue::Type::Integer;
    } else if (serial == 4) {
      bytes = 4; value.type = SqlValue::Type::Integer;
    } else if (serial == 5) {
      bytes = 6; value.type = SqlValue::Type::Integer;
    } else if (serial == 6) {
      bytes = 8; value.type = SqlValue::Type::Integer;
    } else if (serial == 7) {
      bytes = 8; value.type = SqlValue::Type::Real;
    } else if (serial == 8) {
      value.type = SqlValue::Type::Integer; value.integer = 0;
    } else if (serial == 9) {
      value.type = SqlValue::Type::Integer; value.integer = 1;
    } else if (serial >= 12) {
      const std::uint64_t count = (serial - 12) / 2;
      if (count > std::numeric_limits<std::size_t>::max()) return false;
      bytes = static_cast<std::size_t>(count);
      value.type = (serial & 1u) ? SqlValue::Type::Text : SqlValue::Type::Blob;
    } else {
      return false;
    }
    if (bytes > end - payload) return false;
    if (value.type == SqlValue::Type::Integer && bytes != 0) {
      std::uint64_t raw = 0;
      for (std::size_t i = 0; i < bytes; ++i) raw = (raw << 8) | data[payload + i];
      if (bytes < 8 && (raw & (std::uint64_t{1} << (bytes * 8 - 1))) != 0) {
        raw |= ~std::uint64_t{0} << (bytes * 8);
      }
      value.integer = static_cast<std::int64_t>(raw);
    } else if (value.type == SqlValue::Type::Real) {
      std::uint64_t raw = 0;
      for (std::size_t i = 0; i < 8; ++i) raw = (raw << 8) | data[payload + i];
      value.real = std::bit_cast<double>(raw);
    } else if (value.type == SqlValue::Type::Text) {
      value.text = std::string_view(reinterpret_cast<const char*>(data.data() + payload), bytes);
    }
    payload += bytes;
    values.push_back(value);
  }
  return payload == end;
}

struct SqliteHeader {
  std::size_t page_size = 0;
  std::size_t page_count = 0;
};

bool validate_sqlite(const std::vector<std::uint8_t>& data, SqliteHeader& header, std::string& error) {
  if (data.size() < 100 || std::memcmp(data.data(), "SQLite format 3\0", 16) != 0) {
    error = "invalid SQLite header";
    return false;
  }
  std::uint16_t raw_page = 0;
  if (!read_be16(data, 16, raw_page)) return false;
  header.page_size = raw_page == 1 ? 65536u : raw_page;
  if (header.page_size < 512 || header.page_size > 65536 || (header.page_size & (header.page_size - 1)) != 0) {
    error = "invalid SQLite page size";
    return false;
  }
  if (data.size() % header.page_size != 0) {
    error = "truncated SQLite page";
    return false;
  }
  std::uint32_t page_count = 0;
  if (!read_be32(data, 28, page_count) || page_count == 0 ||
      static_cast<std::uint64_t>(page_count) * header.page_size > data.size()) {
    error = "invalid SQLite page count";
    return false;
  }
  header.page_count = page_count;
  return true;
}

struct TableInfo {
  std::uint32_t root_page = 0;
  std::vector<std::string> columns;
};

std::vector<std::string> parse_schema_columns(std::string_view sql) {
  std::vector<std::string> result;
  const std::size_t open = sql.find('(');
  if (open == std::string_view::npos) return result;
  std::size_t start = open + 1;
  int depth = 0;
  bool quote = false;
  char quote_char = 0;
  auto add = [&](std::string_view declaration) {
    std::size_t p = 0;
    while (p < declaration.size() && (declaration[p] == ' ' || declaration[p] == '\t' || declaration[p] == '\n' || declaration[p] == '\r')) ++p;
    if (p == declaration.size()) return;
    std::size_t first_end = p;
    while (first_end < declaration.size() && declaration[first_end] != ' ' && declaration[first_end] != '\t' && declaration[first_end] != '\n' && declaration[first_end] != '\r') ++first_end;
    const std::string_view first_word = declaration.substr(p, first_end - p);
    if (contains_ci(first_word, "primary") || contains_ci(first_word, "constraint") || contains_ci(first_word, "unique") || contains_ci(first_word, "check") || contains_ci(first_word, "foreign")) return;
    std::size_t q = p;
    std::string name;
    if (declaration[q] == '"' || declaration[q] == '`' || declaration[q] == '[') {
      const char close = declaration[q] == '[' ? ']' : declaration[q];
      ++q;
      const std::size_t n = q;
      while (q < declaration.size() && declaration[q] != close) ++q;
      if (q > n) name.assign(declaration.substr(n, q - n));
    } else {
      while (q < declaration.size() && declaration[q] != ' ' && declaration[q] != '\t' && declaration[q] != '\n' && declaration[q] != '\r' && declaration[q] != ',') ++q;
      name.assign(declaration.substr(p, q - p));
    }
    if (!name.empty()) result.push_back(std::move(name));
  };
  for (std::size_t i = open + 1; i < sql.size(); ++i) {
    const char c = sql[i];
    if (quote) {
      if (c == quote_char) {
        if (i + 1 < sql.size() && sql[i + 1] == quote_char) ++i;
        else quote = false;
      }
      continue;
    }
    if (c == '\'' || c == '"' || c == '`') { quote = true; quote_char = c; continue; }
    if (c == '(') ++depth;
    else if (c == ')') {
      if (depth == 0) { add(sql.substr(start, i - start)); break; }
      --depth;
    } else if (c == ',' && depth == 0) {
      add(sql.substr(start, i - start));
      start = i + 1;
    }
  }
  return result;
}

template <typename Callback>
bool walk_table(const std::vector<std::uint8_t>& data, const SqliteHeader& header,
                std::uint32_t page_number, Callback&& callback, std::size_t depth = 0) {
  if (page_number == 0 || page_number > header.page_count || depth > header.page_count) return false;
  const std::size_t page = (static_cast<std::size_t>(page_number) - 1) * header.page_size;
  const std::size_t base = page_number == 1 ? page + 100 : page;
  if (base + 8 > data.size()) return false;
  const std::uint8_t type = data[base];
  std::uint16_t cell_count = 0;
  if (!read_be16(data, base + 3, cell_count)) return false;
  const std::size_t header_bytes = (type == 0x05) ? 12 : (type == 0x0d ? 8 : 0);
  if (header_bytes == 0 || base + header_bytes + static_cast<std::size_t>(cell_count) * 2 > page + header.page_size) return false;
  if (type == 0x0d) {
    for (std::uint16_t i = 0; i < cell_count; ++i) {
      std::uint16_t pointer = 0;
      if (!read_be16(data, base + header_bytes + static_cast<std::size_t>(i) * 2, pointer)) return false;
      const std::size_t cell = page + pointer;
      if (cell < base + header_bytes || cell >= page + header.page_size) return false;
      std::size_t at = cell;
      std::uint64_t payload_size = 0, rowid = 0;
      if (!read_varint(data, at, payload_size) || !read_varint(data, at, rowid) || payload_size > data.size() - at) return false;
      if (!callback(data, at, static_cast<std::size_t>(payload_size), rowid)) return false;
    }
    return true;
  }
  std::uint32_t right_child = 0;
  if (!read_be32(data, base + 8, right_child)) return false;
  for (std::uint16_t i = 0; i < cell_count; ++i) {
    std::uint16_t pointer = 0;
    if (!read_be16(data, base + header_bytes + static_cast<std::size_t>(i) * 2, pointer)) return false;
    const std::size_t cell = page + pointer;
    if (cell < base + header_bytes || cell + 4 > page + header.page_size) return false;
    std::uint32_t child = 0;
    if (!read_be32(data, cell, child) || !walk_table(data, header, child, callback, depth + 1)) return false;
    std::size_t at = cell + 4;
    std::uint64_t ignored_key = 0;
    if (!read_varint(data, at, ignored_key)) return false;
  }
  return walk_table(data, header, right_child, callback, depth + 1);
}

bool find_table(const std::vector<std::uint8_t>& data, const SqliteHeader& header,
                std::string_view wanted, TableInfo& info, std::string& error) {
  bool found = false;
  const bool want_specific = !wanted.empty();
  const bool walked = walk_table(data, header, 1,
    [&](const std::vector<std::uint8_t>& bytes, std::size_t begin, std::size_t length, std::uint64_t) {
      if (found && !want_specific) return true;
      std::vector<SqlValue> values;
      if (!decode_record(bytes, begin, length, values) || values.size() < 5) return true;
      if (values[0].type != SqlValue::Type::Text || values[1].type != SqlValue::Type::Text ||
          values[3].type != SqlValue::Type::Integer) return true;
      const std::string_view type = values[0].text;
      const std::string_view name = values[1].text;
      if (!contains_ci(type, "table") || equal_ci(name, "sqlite_sequence") || (want_specific && !equal_ci(name, wanted))) return true;
      if (values[4].type != SqlValue::Type::Text) return true;
      info.root_page = static_cast<std::uint32_t>(values[3].integer);
      info.columns = parse_schema_columns(values[4].text);
      found = true;
      return true;
    });
  if (!walked) { error = "malformed SQLite schema page"; return false; }
  if (!found) { error = "trace table not found"; return false; }
  return true;
}

ParseResult read_sqlite(const std::string& path, const EventSink& sink, std::string_view table_name) {
  ParseResult result;
  if (!sink) { result.error = "event sink is empty"; return result; }
  std::ifstream file(path, std::ios::binary);
  if (!file) { result.error = "cannot open SQLite trace"; return result; }
  file.seekg(0, std::ios::end);
  const std::streamoff size = file.tellg();
  if (size < 0 || static_cast<std::uint64_t>(size) > std::numeric_limits<std::size_t>::max()) { result.error = "invalid SQLite file size"; return result; }
  file.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
  if (!data.empty()) file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
  if (!file && !data.empty()) { result.error = "truncated SQLite file"; return result; }
  SqliteHeader header;
  if (!validate_sqlite(data, header, result.error)) return result;
  TableInfo table;
  if (!find_table(data, header, table_name, table, result.error)) return result;
  std::size_t round_col = std::numeric_limits<std::size_t>::max();
  std::size_t start_col = std::numeric_limits<std::size_t>::max();
  std::size_t duration_col = std::numeric_limits<std::size_t>::max();
  std::size_t name_col = std::numeric_limits<std::size_t>::max();
  for (std::size_t i = 0; i < table.columns.size(); ++i) {
    const std::string_view column = table.columns[i];
    if (contains_ci(column, "round") || contains_ci(column, "iteration")) round_col = i;
    else if (contains_ci(column, "duration") || contains_ci(column, "dur")) duration_col = i;
    else if (contains_ci(column, "start") || contains_ci(column, "timestamp") || contains_ci(column, "time")) start_col = i;
    else if (contains_ci(column, "name") || contains_ci(column, "event") || contains_ci(column, "label") || contains_ci(column, "kernel")) name_col = i;
  }
  if (duration_col == std::numeric_limits<std::size_t>::max() || name_col == std::numeric_limits<std::size_t>::max()) {
    result.error = "trace table has no duration and event columns";
    return result;
  }
  const bool walked = walk_table(data, header, table.root_page,
    [&](const std::vector<std::uint8_t>& bytes, std::size_t begin, std::size_t length, std::uint64_t) {
      std::vector<SqlValue> values;
      if (!decode_record(bytes, begin, length, values)) return false;
      auto number = [&](std::size_t column, double& output) {
        if (column >= values.size()) return false;
        if (values[column].type == SqlValue::Type::Real) { output = values[column].real; return std::isfinite(output); }
        if (values[column].type == SqlValue::Type::Integer) { output = static_cast<double>(values[column].integer); return true; }
        if (values[column].type == SqlValue::Type::Text) return parse_double(values[column].text, output);
        return false;
      };
      TraceEvent event;
      if (round_col != std::numeric_limits<std::size_t>::max()) {
        if (round_col >= values.size() || values[round_col].type != SqlValue::Type::Integer || values[round_col].integer < 0 || values[round_col].integer > std::numeric_limits<std::uint32_t>::max()) return false;
        event.round = static_cast<std::uint32_t>(values[round_col].integer);
      }
      if (start_col != std::numeric_limits<std::size_t>::max() && !number(start_col, event.start_ms)) return false;
      if (!number(duration_col, event.duration_ms) || event.duration_ms < 0.0 || name_col >= values.size() || values[name_col].type != SqlValue::Type::Text || values[name_col].text.empty()) return false;
      event.name = values[name_col].text;
      if (!sink(event)) return false;
      ++result.records;
      return true;
    });
  if (!walked) { result.error = "malformed SQLite trace table"; return result; }
  result.ok = true;
  return result;
}

double delta_percent(double before, double after) noexcept {
  if (before == 0.0) return after == 0.0 ? 0.0 : std::numeric_limits<double>::max();
  return ((after - before) / before) * 100.0;
}

const RoundSummary* find_round(std::span<const RoundSummary> rows, std::uint32_t round) noexcept {
  for (const auto& row : rows) if (row.round == round) return &row;
  return nullptr;
}

}  // namespace

std::string_view bucket_name(Bucket bucket) noexcept {
  switch (bucket) {
    case Bucket::ComputeKernel: return "ComputeKernel";
    case Bucket::HostToDevice: return "HostToDevice";
    case Bucket::DeviceToHost: return "DeviceToHost";
    case Bucket::StorageIo: return "StorageIo";
    case Bucket::CpuCompute: return "CpuCompute";
    case Bucket::SyncBarrier: return "SyncBarrier";
    case Bucket::GraphLaunch: return "GraphLaunch";
    case Bucket::IdleGap: return "IdleGap";
    case Bucket::Count: break;
  }
  return "Unknown";
}

std::string_view forbidden_name(ForbiddenKind kind) noexcept {
  switch (kind) {
    case ForbiddenKind::GraphReinstantiation: return "GraphReinstantiation";
    case ForbiddenKind::DeviceWideSync: return "DeviceWideSync";
    case ForbiddenKind::FallbackKernel: return "FallbackKernel";
    case ForbiddenKind::None: break;
  }
  return "None";
}

Bucket TraceCategorizer::classify(std::string_view name) const noexcept {
  if (contains_ci(name, "idle") || contains_ci(name, "gap")) return Bucket::IdleGap;
  if (contains_ci(name, "graph launch") || contains_ci(name, "graphlaunch") || contains_ci(name, "cuda graph") || contains_ci(name, "launch graph")) return Bucket::GraphLaunch;
  if (contains_ci(name, "htod") || contains_ci(name, "h2d") || contains_ci(name, "hosttodevice") || contains_ci(name, "host to device") || contains_ci(name, "memcpy h-to-d")) return Bucket::HostToDevice;
  if (contains_ci(name, "dtoh") || contains_ci(name, "d2h") || contains_ci(name, "devicetohost") || contains_ci(name, "device to host") || contains_ci(name, "memcpy d-to-h")) return Bucket::DeviceToHost;
  if (contains_ci(name, "storage") || contains_ci(name, "nvme") || contains_ci(name, "disk") || contains_ci(name, "file read") || contains_ci(name, "file write") || contains_ci(name, " i/o") || contains_ci(name, " io")) return Bucket::StorageIo;
  if (contains_ci(name, "synchronize") || contains_ci(name, "sync") || contains_ci(name, "barrier") || contains_ci(name, "fence") || contains_ci(name, "wait")) return Bucket::SyncBarrier;
  if (contains_ci(name, "kernel") || contains_ci(name, "cuda launch") || contains_ci(name, "cudnn") || contains_ci(name, "gemm")) return Bucket::ComputeKernel;
  return Bucket::CpuCompute;
}

ForbiddenKind TraceCategorizer::forbidden(std::string_view name) const noexcept {
  if (contains_ci(name, "reinstantiate") || contains_ci(name, "re-instantiat") || contains_ci(name, "graph instantiate") || contains_ci(name, "graphinstantiate") || contains_ci(name, "instantiate graph")) return ForbiddenKind::GraphReinstantiation;
  if (contains_ci(name, "device-wide sync") || contains_ci(name, "device wide sync") || contains_ci(name, "cudadevicesynchronize") || contains_ci(name, "device synchronize")) return ForbiddenKind::DeviceWideSync;
  if (contains_ci(name, "fallback kernel") || contains_ci(name, "kernel fallback") || contains_ci(name, "jit fallback") || contains_ci(name, "fallback")) return ForbiddenKind::FallbackKernel;
  return ForbiddenKind::None;
}

void TraceCategorizer::add(const TraceEvent& event, std::array<double, bucket_count>& buckets,
                           double& total_ms, ForbiddenKind& forbidden_kind) const noexcept {
  const Bucket bucket = classify(event.name);
  buckets[static_cast<std::size_t>(bucket)] += event.duration_ms;
  total_ms += event.duration_ms;
  const ForbiddenKind current = forbidden(event.name);
  if (forbidden_kind == ForbiddenKind::None && current != ForbiddenKind::None) forbidden_kind = current;
}

bool TraceCategorizer::summarize(std::span<const TraceEvent> events, std::vector<RoundSummary>& out,
                                 std::string* error) const {
  out.clear();
  for (const TraceEvent& event : events) {
    if (!std::isfinite(event.start_ms) || !std::isfinite(event.duration_ms) || event.duration_ms < 0.0) {
      if (error) *error = "event has an invalid time";
      out.clear();
      return false;
    }
    RoundSummary* row = nullptr;
    for (auto& candidate : out) if (candidate.round == event.round) { row = &candidate; break; }
    if (!row) {
      out.push_back(RoundSummary{});
      out.back().round = event.round;
      row = &out.back();
    }
    add(event, row->buckets, row->total_round_ms, row->forbidden);
  }
  for (const auto& row : out) {
    if (!row.accounting_ok()) {
      if (error) *error = "bucket accounting mismatch";
      out.clear();
      return false;
    }
  }
  return true;
}

bool RoundSummary::accounting_ok(double epsilon) const noexcept {
  double sum = 0.0;
  for (double value : buckets) sum += value;
  return std::isfinite(total_round_ms) && std::abs(sum - total_round_ms) <= epsilon * std::max(1.0, std::abs(total_round_ms));
}

ParseResult TraceLoader::csv(std::istream& input, const EventSink& sink, char delimiter) {
  return parse_csv_stream(input, sink, delimiter);
}

ParseResult TraceLoader::csv_text(std::string_view text, const EventSink& sink, char delimiter) {
  std::istringstream input{std::string(text)};
  return parse_csv_stream(input, sink, delimiter);
}

ParseResult TraceLoader::csv_file(const std::string& path, const EventSink& sink, char delimiter) {
  std::ifstream input(path);
  if (!input) return ParseResult{false, 0, "cannot open CSV trace"};
  return parse_csv_stream(input, sink, delimiter);
}

bool TraceLoader::read_records(std::istream& input, std::vector<EventRecord>& out, char delimiter, std::string* error) {
  out.clear();
  const ParseResult result = csv(input, [&](const TraceEvent& event) {
    out.push_back(EventRecord{event.round, event.start_ms, event.duration_ms, std::string(event.name)});
    return true;
  }, delimiter);
  if (error) *error = result.error;
  return result.ok;
}

ParseResult SqliteTraceReader::file(const std::string& path, const EventSink& sink, std::string_view table_name) {
  return read_sqlite(path, sink, table_name);
}

bool SqliteTraceReader::read_records(const std::string& path, std::vector<EventRecord>& out,
                                     std::string_view table_name, std::string* error) {
  out.clear();
  const ParseResult result = file(path, [&](const TraceEvent& event) {
    out.push_back(EventRecord{event.round, event.start_ms, event.duration_ms, std::string(event.name)});
    return true;
  }, table_name);
  if (error) *error = result.error;
  return result.ok;
}

BudgetDiffGate::BudgetDiffGate(BudgetConfig config) : config_(config) {}

bool BudgetDiffGate::compare(std::span<const RoundSummary> baseline, std::span<const RoundSummary> candidate,
                             std::vector<RoundDiff>& output, std::string* error) const {
  output.clear();
  bool all_pass = true;
  if (!std::isfinite(config_.max_regress_pct) || config_.max_regress_pct < 0.0 ||
      !std::isfinite(config_.accounting_epsilon_ms) || config_.accounting_epsilon_ms < 0.0) {
    if (error) *error = "invalid regression budget";
    return false;
  }
  for (const auto& before : baseline) {
    const RoundSummary* after = find_round(candidate, before.round);
    if (!after) {
      if (error) *error = "candidate is missing round " + std::to_string(before.round);
      output.clear();
      return false;
    }
    RoundDiff diff;
    diff.round = before.round;
    diff.before_total_ms = before.total_round_ms;
    diff.after_total_ms = after->total_round_ms;
    diff.total_delta_pct = delta_percent(diff.before_total_ms, diff.after_total_ms);
    diff.before_forbidden = before.forbidden;
    diff.after_forbidden = after->forbidden;
    diff.pass = before.accounting_ok(config_.accounting_epsilon_ms) && after->accounting_ok(config_.accounting_epsilon_ms);
    if (config_.forbidden_fail_closed && (before.forbidden != ForbiddenKind::None || after->forbidden != ForbiddenKind::None)) diff.pass = false;
    if (diff.total_delta_pct > config_.max_regress_pct) diff.pass = false;
    for (std::size_t i = 0; i < bucket_count; ++i) {
      const Bucket bucket = static_cast<Bucket>(i);
      BucketDiff& bd = diff.buckets[i];
      bd.bucket = bucket;
      bd.before_ms = before.buckets[i];
      bd.after_ms = after->buckets[i];
      bd.delta_pct = delta_percent(bd.before_ms, bd.after_ms);
      bd.pass = std::isfinite(bd.delta_pct) ? bd.delta_pct <= config_.max_regress_pct : false;
      if (config_.forbidden_fail_closed && (before.forbidden != ForbiddenKind::None || after->forbidden != ForbiddenKind::None)) bd.pass = false;
      if (!before.accounting_ok(config_.accounting_epsilon_ms) || !after->accounting_ok(config_.accounting_epsilon_ms)) bd.pass = false;
      if (!bd.pass) diff.pass = false;
    }
    output.push_back(diff);
    if (!diff.pass) all_pass = false;
  }
  for (const auto& after : candidate) {
    if (!find_round(baseline, after.round)) {
      if (error) *error = "candidate has unexpected round " + std::to_string(after.round);
      output.clear();
      return false;
    }
  }
  return all_pass;
}

std::string BudgetDiffGate::markdown(std::span<const RoundDiff> diffs) const {
  std::ostringstream out;
  out << "| Round/Bucket | BEFORE -> AFTER (ms) | delta % | PASS/FAIL |\n|---|---:|---:|:---:|\n";
  for (const auto& diff : diffs) {
    out << "| Round " << diff.round << " total | " << diff.before_total_ms << " -> " << diff.after_total_ms << " | " << diff.total_delta_pct << " | " << (diff.pass ? "PASS" : "FAIL") << " |\n";
    for (const auto& bucket : diff.buckets) out << "| " << bucket_name(bucket.bucket) << " | " << bucket.before_ms << " -> " << bucket.after_ms << " | " << bucket.delta_pct << " | " << (bucket.pass ? "PASS" : "FAIL") << " |\n";
  }
  return out.str();
}

std::string BudgetDiffGate::json(std::span<const RoundDiff> diffs) const {
  std::ostringstream out;
  const auto number = [&out](double value) {
    if (std::isfinite(value)) out << value;
    else out << "null";
  };
  out << "{\"rounds\":[";
  for (std::size_t r = 0; r < diffs.size(); ++r) {
    if (r) out << ',';
    const auto& diff = diffs[r];
    out << "{\"round\":" << diff.round << ",\"before_total_ms\":"; number(diff.before_total_ms); out << ",\"after_total_ms\":"; number(diff.after_total_ms); out << ",\"delta_pct\":"; number(diff.total_delta_pct); out << ",\"pass\":" << (diff.pass ? "true" : "false") << ",\"buckets\":[";
    for (std::size_t i = 0; i < bucket_count; ++i) {
      if (i) out << ',';
      const auto& bucket = diff.buckets[i];
      out << "{\"name\":\"" << bucket_name(bucket.bucket) << "\",\"before_ms\":"; number(bucket.before_ms); out << ",\"after_ms\":"; number(bucket.after_ms); out << ",\"delta_pct\":"; number(bucket.delta_pct); out << ",\"pass\":" << (bucket.pass ? "true" : "false") << '}';
    }
    out << "]}";
  }
  out << "]}";
  return out.str();
}

}  // namespace perf_nsys


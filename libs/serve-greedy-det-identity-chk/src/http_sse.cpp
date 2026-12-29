#include "ledger/http_sse.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <limits>
#include <sstream>

namespace ledger::identity {
namespace {

std::string trim_copy(std::string_view value) {
  std::size_t first = 0;
  while (first < value.size() && std::isspace(static_cast<unsigned char>(value[first]))) {
    ++first;
  }
  std::size_t last = value.size();
  while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) {
    --last;
  }
  return std::string(value.substr(first, last - first));
}

bool equal_ci(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

}  // namespace

HttpResponseParser::HttpResponseParser() { pending_.reserve(4096); }

bool HttpResponseParser::fail(std::string message) {
  malformed_ = true;
  diagnostic_ = std::move(message);
  return false;
}

bool HttpResponseParser::parse_headers() {
  std::size_t marker = pending_.find("\r\n\r\n");
  std::size_t marker_width = 4;
  if (marker == std::string::npos) {
    marker = pending_.find("\n\n");
    marker_width = 2;
  }
  if (marker == std::string::npos) return true;

  const std::string header_block = pending_.substr(0, marker);
  pending_.erase(0, marker + marker_width);
  std::size_t line_start = 0;
  std::size_t line_end = header_block.find('\n');
  if (line_end == std::string::npos) line_end = header_block.size();
  std::string status_line = header_block.substr(line_start, line_end - line_start);
  if (!status_line.empty() && status_line.back() == '\r') status_line.pop_back();
  if (status_line.size() < 12 || status_line.compare(0, 5, "HTTP/") != 0) {
    return fail("malformed HTTP status line");
  }
  const std::size_t first_space = status_line.find(' ');
  if (first_space == std::string::npos || first_space + 4 > status_line.size()) {
    return fail("malformed HTTP status code");
  }
  int code = 0;
  const auto parsed = std::from_chars(status_line.data() + first_space + 1,
                                      status_line.data() + first_space + 4, code);
  if (parsed.ec != std::errc{} || parsed.ptr != status_line.data() + first_space + 4) {
    return fail("malformed HTTP status code");
  }
  response_.status_code = code;
  if (first_space + 4 < status_line.size()) {
    std::size_t reason_start = first_space + 4;
    if (status_line[reason_start] == ' ') ++reason_start;
    response_.reason = status_line.substr(reason_start);
  }

  line_start = line_end < header_block.size() ? line_end + 1 : header_block.size();
  while (line_start < header_block.size()) {
    line_end = header_block.find('\n', line_start);
    if (line_end == std::string::npos) line_end = header_block.size();
    std::string line = header_block.substr(line_start, line_end - line_start);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos || colon == 0) return fail("malformed HTTP header");
    HttpHeader header{trim_copy(line.substr(0, colon)), trim_copy(line.substr(colon + 1))};
    if (equal_ci(header.name, "Content-Length")) {
      std::size_t length = 0;
      const auto value = header.value;
      const auto result = std::from_chars(value.data(), value.data() + value.size(), length);
      if (result.ec != std::errc{} || result.ptr != value.data() + value.size()) {
        return fail("invalid Content-Length");
      }
      content_length_ = length;
      has_content_length_ = true;
    }
    if (equal_ci(header.name, "Transfer-Encoding")) {
      std::string encoding = header.value;
      std::transform(encoding.begin(), encoding.end(), encoding.begin(), [](unsigned char value) {
        return static_cast<char>(std::tolower(value));
      });
      if (encoding.find("chunked") != std::string::npos) chunked_ = true;
    }
    response_.headers.push_back(std::move(header));
    line_start = line_end < header_block.size() ? line_end + 1 : header_block.size();
  }
  headers_done_ = true;
  if (chunked_) has_content_length_ = false;
  return true;
}

bool HttpResponseParser::parse_body() {
  if (!chunked_) {
    response_.body.append(pending_);
    pending_.clear();
    if (has_content_length_) {
      if (response_.body.size() > content_length_) return fail("HTTP body exceeds Content-Length");
      if (response_.body.size() == content_length_) complete_ = true;
    }
    return true;
  }

  while (!complete_) {
    if (chunk_trailer_) {
      const std::size_t newline = pending_.find('\n');
      if (newline == std::string::npos) return true;
      std::string_view line(pending_.data(), newline);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      pending_.erase(0, newline + 1);
      if (line.empty()) complete_ = true;
      continue;
    }
    if (chunk_data_ending_) {
      if (pending_.empty()) return true;
      if (pending_.front() == '\n') {
        pending_.erase(0, 1);
      } else if (pending_.size() >= 2 && pending_[0] == '\r' && pending_[1] == '\n') {
        pending_.erase(0, 2);
      } else {
        return fail("malformed chunk terminator");
      }
      chunk_data_ending_ = false;
      continue;
    }
    if (chunk_remaining_ != 0) {
      const std::size_t amount = std::min(chunk_remaining_, pending_.size());
      response_.body.append(pending_.data(), amount);
      pending_.erase(0, amount);
      chunk_remaining_ -= amount;
      if (chunk_remaining_ != 0) return true;
      chunk_data_ending_ = true;
      continue;
    }
    const std::size_t newline = pending_.find('\n');
    if (newline == std::string::npos) return true;
    std::string line = pending_.substr(0, newline);
    pending_.erase(0, newline + 1);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t extension = line.find(';');
    if (extension != std::string::npos) line.resize(extension);
    if (line.empty()) return fail("empty chunk size");
    std::size_t chunk_size = 0;
    const auto parsed = std::from_chars(line.data(), line.data() + line.size(), chunk_size, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != line.data() + line.size()) {
      return fail("invalid chunk size");
    }
    if (chunk_size == 0) {
      chunk_trailer_ = true;
    } else {
      chunk_remaining_ = chunk_size;
    }
  }
  if (!pending_.empty()) return fail("bytes follow completed chunked body");
  return true;
}

bool HttpResponseParser::feed(std::string_view bytes) {
  if (malformed_ || complete_) return false;
  pending_.append(bytes.data(), bytes.size());
  if (!headers_done_ && !parse_headers()) return false;
  if (!headers_done_) return true;
  return parse_body();
}

bool HttpResponseParser::finish() {
  if (malformed_) return false;
  if (!headers_done_) return fail("incomplete HTTP headers");
  if (chunked_ && !complete_) return fail("incomplete chunked HTTP body");
  if (has_content_length_ && response_.body.size() != content_length_) {
    return fail("HTTP body shorter than Content-Length");
  }
  complete_ = true;
  return true;
}

SseParser::SseParser() {
  pending_.reserve(4096);
  data_.reserve(1024);
}

bool SseParser::fail(std::string message) {
  malformed_ = true;
  diagnostic_ = std::move(message);
  return false;
}

bool SseParser::dispatch(std::vector<SseEvent>& events) {
  if (!have_data_) return true;
  SseEvent event;
  event.data = data_;
  event.done = data_ == "[DONE]";
  events.push_back(std::move(event));
  data_.clear();
  have_data_ = false;
  return true;
}

bool SseParser::consume_line(std::string_view line, std::vector<SseEvent>& events) {
  if (line.empty()) return dispatch(events);
  if (line.front() == ':') return true;
  const std::size_t colon = line.find(':');
  if (colon == std::string::npos) return fail("SSE field is missing ':'");
  const std::string_view field = line.substr(0, colon);
  std::string_view value = line.substr(colon + 1);
  if (!value.empty() && value.front() == ' ') value.remove_prefix(1);
  if (field == "data") {
    if (have_data_) data_.push_back('\n');
    data_.append(value.data(), value.size());
    have_data_ = true;
    return true;
  }
  if (field == "event" || field == "id" || field == "retry") return true;
  return fail("unknown SSE field: " + std::string(field));
}

bool SseParser::feed(std::string_view bytes, std::vector<SseEvent>& events) {
  if (malformed_ || finished_) return false;
  pending_.append(bytes.data(), bytes.size());
  while (true) {
    const std::size_t newline = pending_.find('\n');
    if (newline == std::string::npos) break;
    std::string_view line(pending_.data(), newline);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (!consume_line(line, events)) return false;
    pending_.erase(0, newline + 1);
  }
  return true;
}

bool SseParser::finish(std::vector<SseEvent>& events) {
  (void)events;
  if (malformed_ || finished_) return false;
  if (!pending_.empty()) return fail("SSE stream ends in a partial line");
  if (have_data_) return fail("SSE event is missing a blank terminator");
  finished_ = true;
  return true;
}

}  // namespace ledger::identity

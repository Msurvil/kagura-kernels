#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ledger::identity {

struct HttpHeader {
  std::string name;
  std::string value;
};

struct HttpResponse {
  int status_code = 0;
  std::string reason;
  std::vector<HttpHeader> headers;
  std::string body;
};

class HttpResponseParser {
 public:
  HttpResponseParser();

  bool feed(std::string_view bytes);
  bool finish();
  bool complete() const noexcept { return complete_; }
  bool malformed() const noexcept { return malformed_; }
  const std::string& diagnostic() const noexcept { return diagnostic_; }
  const HttpResponse& response() const noexcept { return response_; }
  std::size_t buffered_capacity() const noexcept { return pending_.capacity(); }

 private:
  bool parse_headers();
  bool parse_body();
  bool fail(std::string message);

  std::string pending_;
  HttpResponse response_;
  std::size_t content_length_ = 0;
  std::size_t chunk_remaining_ = 0;
  bool has_content_length_ = false;
  bool chunked_ = false;
  bool chunk_data_ending_ = false;
  bool chunk_trailer_ = false;
  bool headers_done_ = false;
  bool complete_ = false;
  bool malformed_ = false;
  std::string diagnostic_;
};

struct SseEvent {
  std::string data;
  bool done = false;
};

class SseParser {
 public:
  SseParser();

  bool feed(std::string_view bytes, std::vector<SseEvent>& events);
  bool finish(std::vector<SseEvent>& events);
  bool malformed() const noexcept { return malformed_; }
  const std::string& diagnostic() const noexcept { return diagnostic_; }
  std::size_t buffered_capacity() const noexcept { return pending_.capacity(); }

 private:
  bool consume_line(std::string_view line, std::vector<SseEvent>& events);
  bool dispatch(std::vector<SseEvent>& events);
  bool fail(std::string message);

  std::string pending_;
  std::string data_;
  bool have_data_ = false;
  bool malformed_ = false;
  bool finished_ = false;
  std::string diagnostic_;
};

}  // namespace ledger::identity

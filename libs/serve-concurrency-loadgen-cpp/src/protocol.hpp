#pragma once

#include "loadgen/loadgen.hpp"

#include <string_view>
#include <utility>

namespace loadgen {

std::pair<std::string, std::string_view> header_field(std::string_view line);
std::size_t parse_size(std::string_view value, int base = 10);

class Events {
public:
    explicit Events(std::vector<Token>& output) : tokens_(output) {}
    void feed(std::string_view bytes, Nanoseconds offset);
    void finish() const;
private:
    void line(Nanoseconds offset);
    void dispatch(Nanoseconds offset);
    std::vector<Token>& tokens_;
    std::string line_, data_;
    bool cr_ = false, first_ = true, done_ = false;
};

class Response {
public:
    explicit Response(std::vector<Token>& output) : events_(output) {}
    void feed(std::string_view bytes, Nanoseconds offset);
    void eof();
    bool complete() const { return state_ == State::complete; }
private:
    enum class State { status, headers, fixed, until_eof, chunk_size, chunk, chunk_end,
                       trailers, complete };
    void line();
    void finish();
    Events events_;
    State state_ = State::status;
    std::string line_;
    std::size_t remaining_ = 0, metadata_bytes_ = 0, body_bytes_ = 0;
    bool has_length_ = false, chunked_ = false;
};

} // namespace loadgen

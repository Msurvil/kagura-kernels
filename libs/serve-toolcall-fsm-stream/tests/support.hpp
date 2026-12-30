#pragma once

#include <toolcall/parser.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

namespace test {

using toolcall::CallId;
using toolcall::WarningCode;

inline void require(bool ok, std::string_view message,
                    std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::cerr << where.file_name() << '(' << where.line() << ") " << message << '\n';
        std::exit(1);
    }
}

enum class Kind { text, reasoning, start, args, end, aborted, warning };

struct Row {
    Kind kind;
    CallId id = 0;
    std::string value{};
    WarningCode code{};
    std::size_t offset = 0;
    bool operator==(const Row&) const = default;
};
using Trace = std::vector<Row>;

inline Row text(std::string_view bytes) { return {Kind::text, 0, std::string(bytes)}; }
inline Row thought(std::string_view bytes) { return {Kind::reasoning, 0, std::string(bytes)}; }
inline Row start(CallId id, std::string_view name) { return {Kind::start, id, std::string(name)}; }
inline Row args(CallId id, std::string_view bytes) { return {Kind::args, id, std::string(bytes)}; }
inline Row end(CallId id) { return {Kind::end, id}; }
inline Row aborted(CallId id) { return {Kind::aborted, id}; }
inline Row warning(WarningCode code, std::size_t offset) {
    return {Kind::warning, 0, {}, code, offset};
}

struct Recorder {
    Trace rows;
    CallId active = 0;

    void operator()(const toolcall::Event& event) {
        std::visit([this](const auto& delta) { this->record(delta); }, event);
    }

    void fragment(Kind kind, CallId id, std::string_view bytes) {
        test::require(id == active && !bytes.empty(), "empty or misordered fragment");
        if (!rows.empty() && rows.back().kind == kind && rows.back().id == id)
            rows.back().value.append(bytes);
        else
            rows.push_back({kind, id, std::string(bytes)});
    }
    void record(toolcall::TextDelta e) { this->fragment(Kind::text, 0, e.text); }
    void record(toolcall::ReasoningDelta e) { this->fragment(Kind::reasoning, 0, e.text); }
    void record(toolcall::ToolArgDelta e) { this->fragment(Kind::args, e.id, e.json_fragment); }
    void record(toolcall::ToolCallStart e) {
        test::require(!active && e.id != 0 && !e.name.empty(), "invalid start");
        active = e.id;
        rows.push_back(test::start(e.id, e.name));
    }
    void record(toolcall::ToolCallEnd e) {
        test::require(active && active == e.id, "unbalanced end");
        active = 0;
        rows.push_back(e.complete ? test::end(e.id) : test::aborted(e.id));
    }
    void record(toolcall::ParseRecoveryWarning e) {
        rows.push_back(test::warning(e.code, e.offset));
    }
};

inline Trace parse(std::string_view input, std::size_t width = std::string_view::npos) {
    Recorder recorder;
    toolcall::Parser parser(recorder);
    test::require(width > 0, "invalid width");
    while (!input.empty()) {
        const auto chunk = input.substr(0, width);
        parser.feed(chunk);
        input.remove_prefix(chunk.size());
    }
    parser.finish();
    test::require(recorder.active == 0, "missing end");
    return std::move(recorder.rows);
}

inline void describe(const Row& row) {
    std::cerr << "kind=" << static_cast<int>(row.kind) << ", id=" << row.id
              << ", code=" << static_cast<int>(row.code) << ", offset=" << row.offset
              << ", bytes=" << row.value.size() << " [" << row.value.substr(0, 100) << "]\n";
}

inline void expect(const Trace& actual, const Trace& expected,
                   std::source_location where = std::source_location::current()) {
    const auto [a, b] = std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
    if (a != actual.end() || b != expected.end()) {
        std::cerr << "First difference at event " << (a - actual.begin()) << '\n';
        if (a != actual.end()) test::describe(*a);
        if (b != expected.end()) test::describe(*b);
        test::require(false, "event traces differ", where);
    }
}

} // namespace test

#include "test.hpp"

#include <limits>
#include <string>
#include <vector>

using namespace test;

namespace {

void wide_trace() {
    constexpr std::size_t count = 137;
    std::array<std::string, count> ids;
    std::vector<Step> trace{user(0)};
    for (std::size_t i = 0; i < count; ++i) {
        ids[i] = "id-" + std::to_string(i);
        trace.push_back(call(trace.size(), ids[i]));
    }
    for (std::size_t i = count; i > 0; --i)
        trace.push_back(result(trace.size(), ids[i - 1]));
    trace.push_back(answer(trace.size()));
    CHECK(verify(trace).verdict == Verdict::accepted);

    auto changed = trace;
    changed[count + 1].id = ids[count - 2];
    const auto report = verify(changed);
    CHECK(report.issues[Code::ORPHAN_CALL] == 1);
    CHECK(report.issues[Code::STRAY_RESULT] == 1);

    changed = trace;
    changed.push_back(user(changed.size()));
    changed.push_back(call(changed.size(), ids.back()));
    changed.push_back(result(changed.size(), ids.back()));
    changed.push_back(answer(changed.size()));
    rejected(changed, Code::DUPLICATE_CALL);

    // Invalid IDs must stay out of the pairing logic even after the cache fills.
    changed = trace;
    changed[count].id = "";
    changed[count + 1].id = "";
    const auto missing_ids = verify(changed);
    CHECK(missing_ids.issues[Code::INVALID_STEP] == 2);
    CHECK(missing_ids.issues[Code::STRAY_RESULT] == 1);
    CHECK(missing_ids.issues[Code::ORPHAN_CALL] == 0);

    trace.resize(1 + count);
    CHECK(verify(trace).issues[Code::ORPHAN_CALL] == count);
}

void wide_object() {
    std::array<std::string, 75> names;
    std::array<Field, 75> fields{};
    std::string json = "{ ";
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i != 0) json += " , ";
        names[i] = std::to_string(i);
        fields[i] = {names[i], Type::array};
        json += "\"" + names[i] + "\" : [{\"nested\":true}]";
    }
    const ToolSchema schema[]{{"lookup", fields, false}};
    CHECK(arguments(json + " }", {schema}).verdict == Verdict::accepted);
    CHECK(arguments(json + ", \"\\u0037\\u0034\": []}", {schema}).issues[Code::SCHEMA_MISMATCH] == 1);
    CHECK(arguments(json + ", \"0\": []}").issues[Code::SCHEMA_MISMATCH] == 1);
}

void depth_limit() {
    for (auto n : {max_json_depth - 1, max_json_depth, std::size_t{100000}}) {
        const auto args = std::string("{\"v\":") + std::string(n, '[') + "null"
                        + std::string(n, ']') + "}";
        Diagnostic diagnostic[1];
        const auto report = arguments(args, {}, diagnostic);
        if (n == max_json_depth - 1) {
            CHECK(report.verdict == Verdict::accepted);
        } else {
            CHECK(report.issues[Code::JSON_DEPTH_LIMIT] == 1);
            CHECK(diagnostic[0].byte == 5 + max_json_depth - 1);
        }
    }
}

} // namespace

int main() {
    wide_trace();
    wide_object();
    depth_limit();
    constexpr auto max_index = std::numeric_limits<std::uint64_t>::max();
    constexpr auto earliest = std::numeric_limits<std::int64_t>::min();
    constexpr auto latest = std::numeric_limits<std::int64_t>::max();
    Step extreme[]{{Role::user, 0, earliest, "q"}, {Role::assistant, max_index, latest, "a"}};
    CHECK(verify(extreme).verdict == Verdict::accepted);
    extreme[0].timestamp = latest;
    extreme[1].timestamp = earliest;
    rejected(extreme, Code::NON_MONOTONIC_TS);
    extreme[0].role = static_cast<Role>(99);
    rejected(extreme, Code::INVALID_STEP);

    using namespace std::literals;
    const Step binary_ids[]{user(0), call(1, "a\0b"sv), call(2, "a\0c"sv),
                            result(3, "a\0b"sv), result(4, "a\0c"sv), answer(5)};
    CHECK(verify(binary_ids).verdict == Verdict::accepted);
    const std::string large_string(100000, 'x');
    CHECK(arguments("{\"s\":\"" + large_string + "\"}").verdict == Verdict::accepted);
}

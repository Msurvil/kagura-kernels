#include "test.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <string>
#include <vector>

using namespace test;

namespace {

constexpr Field fields[]{{"n", Type::integer}};
constexpr ToolSchema schemas[]{{"lookup", fields, false}};
constexpr Options options{schemas, true};
constexpr auto valid_args = R"({"n":17})";

std::vector<Step> make_trace(const std::vector<std::string_view>& order) {
    std::vector<Step> trace{user(0), call(1, "seed", valid_args), result(2, "seed"),
                            answer(3), user(4)};
    constexpr std::string_view ids[]{"a", "b", "c", "d", "e", "f"};
    for (std::size_t i = 0; i < order.size(); ++i)
        trace.push_back(call(trace.size(), ids[i], valid_args));
    for (const auto id : order) trace.push_back(result(trace.size(), id));
    trace.push_back(call(trace.size(), "last", valid_args));
    trace.push_back(result(trace.size(), "last"));
    trace.push_back(answer(trace.size()));
    return trace;
}

void inject(std::vector<Step>& trace, Code code, std::size_t width) {
    static const auto deep = std::string("{\"n\":") + std::string(max_json_depth, '[')
                           + std::string(max_json_depth, ']') + "}";
    switch (code) {
    case Code::ORPHAN_CALL: trace.erase(trace.begin() + 5 + width); break;
    case Code::STRAY_RESULT: trace.erase(trace.begin() + 5); break;
    case Code::INVALID_JSON_ARGS: trace[5].arguments = "{\"n\":3,}"; break;
    case Code::SCHEMA_MISMATCH: trace[5].arguments = "{\"n\":true}"; break;
    case Code::NON_MONOTONIC_TS: trace[5].timestamp = -1; break;
    case Code::NON_MONOTONIC_TURN: trace[5].turn_index = 1; break;
    case Code::EMPTY_TERMINAL: trace.back().text = " \t"; break;
    case Code::DUPLICATE_CALL: trace[5].id = "seed"; break;
    case Code::INVALID_STEP: trace[5].tool = ""; break;
    case Code::INVALID_SEQUENCE: trace[4] = answer(4); break;
    case Code::JSON_DEPTH_LIMIT: trace[5].arguments = deep; break;
    case Code::count: CHECK(false);
    }
}

void check_numeric_parity() {
    std::uint64_t state = 17;
    for (int i = 0; i < 4096; ++i) {
        state = state * 6364136223846793005ULL + 1;
        const auto n = std::bit_cast<std::int64_t>(state);
        char bytes[32];
        const auto written = std::to_chars(bytes, bytes + sizeof(bytes), n);
        CHECK(written.ec == std::errc{});
        const std::string number(bytes, written.ptr);
        const auto arg = std::string("{\"n\":") + number + "}";
        CHECK(arguments(arg, options).verdict == Verdict::accepted);
        const auto decimal = std::string("{\"n\":") + number + ".0}";
        CHECK(arguments(decimal, options).issues[Code::SCHEMA_MISMATCH] == 1);
    }
}

} // namespace

int main() {
    check_numeric_parity();
    DatasetHealth valid, faults;
    std::array<std::size_t, code_count> detected{};
    std::vector<std::string_view> order;
    for (auto next : {"a", "b", "c", "d", "e", "f"}) {
        order.push_back(next);
        do {
            const auto original = make_trace(order);
            valid.add(verify(original, options));
            for (std::size_t i = 0; i < code_count; ++i) {
                const auto code = static_cast<Code>(i);
                auto broken = original;
                inject(broken, code, order.size());
                Diagnostic log[32];
                const auto report = verify(broken, options, log);
                const auto repeat = verify(broken, options);
                CHECK(report.verdict == repeat.verdict);
                CHECK(report.issue_count == repeat.issue_count);
                CHECK(report.issues.values == repeat.issues.values);
                CHECK(report.issue_count == report.written);
                Counts observed;
                for (std::size_t n = 0; n < report.written; ++n)
                    ++observed.values[static_cast<std::size_t>(log[n].code)];
                CHECK(observed.values == report.issues.values);
                if (report.verdict == Verdict::rejected && report.issues[code] > 0)
                    ++detected[i];
                faults.add(report);
            }
        } while (std::next_permutation(order.begin(), order.end()));
    }
    CHECK(valid.trajectories == 873 && valid.accepted == valid.trajectories);
    CHECK(faults.rejected == valid.trajectories * code_count);
    for (auto hits : detected) CHECK(hits == valid.trajectories);
    std::printf("valid=%zu false_rejections=%zu faults=%zu detected_per_code=%zu codes=%zu\n",
                valid.trajectories, valid.rejected, faults.rejected, detected.front(), code_count);
}

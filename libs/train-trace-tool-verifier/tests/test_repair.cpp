#include "test.hpp"

using namespace test;

constexpr Options repair{{}, false, Mode::trim_incomplete_turn};

void trimmed(std::span<const Step> trace, std::size_t kept) {
    const auto strict = verify(trace);
    CHECK(strict.verdict == Verdict::rejected);
    const auto report = verify(trace, repair);
    CHECK(report.verdict == Verdict::repaired);
    CHECK(report.issues.values == strict.issues.values);
    CHECK(report.input_steps == trace.size() && report.kept_steps == kept);
    CHECK(verify(trace.first(report.kept_steps)).verdict == Verdict::accepted);
}

int main() {
    const Step trace[]{user(0), answer(1), user(2), call(3), call(4, "b"),
                       result(5, "b"), result(6), answer(7), user(8), call(9, "c")};
    const std::span<const Step> steps(trace);
    for (std::size_t n = 3; n < 8; ++n) trimmed(steps.first(n), 2);
    for (std::size_t n = 9; n <= 10; ++n) trimmed(steps.first(n), 8);
    CHECK(verify(steps.first(8), repair).verdict == Verdict::accepted);
    CHECK(verify(steps.first(5), repair).issues[Code::ORPHAN_CALL] == 2);

    const Step blank[]{user(0), answer(1), user(2), {Role::assistant, 3, 3, " "}};
    trimmed(blank, 2);
    const Step only_dangling[]{user(0), call(1)};
    rejected(only_dangling, Code::ORPHAN_CALL, repair);
    rejected({}, Code::EMPTY_TERMINAL, repair);

    const Step mid[]{user(0), answer(1), user(2), call(3), answer(4), user(5)};
    rejected(mid, Code::ORPHAN_CALL, repair);
    const Step missing[]{user(0), answer(1), user(2), call(3), user(4), answer(5)};
    rejected(missing, Code::INVALID_SEQUENCE, repair);
    const Step stray[]{user(0), answer(1), user(2), result(3)};
    rejected(stray, Code::STRAY_RESULT, repair);
    const Step bad_args[]{user(0), answer(1), user(2), call(3, "x", "{")};
    rejected(bad_args, Code::INVALID_JSON_ARGS, repair);
    const Step clock[]{user(0), answer(1), user(2), call(0)};
    rejected(clock, Code::NON_MONOTONIC_TS, repair);
    const Step blank_mid[]{user(0), answer(1), user(2), {Role::assistant, 3, 3, ""}, user(4)};
    rejected(blank_mid, Code::EMPTY_TERMINAL, repair);
    const Field required[]{{"id", Type::string}};
    const ToolSchema schema[]{{"lookup", required}};
    rejected(steps.first(4), Code::SCHEMA_MISMATCH, {schema, true, repair.mode});

    // Every reported repair on a prefix must pass strict verification from scratch.
    for (std::size_t n = 0; n <= steps.size(); ++n) {
        const auto report = verify(steps.first(n), repair);
        if (report.verdict != Verdict::rejected)
            CHECK(verify(steps.first(report.kept_steps)).verdict == Verdict::accepted);
    }
}

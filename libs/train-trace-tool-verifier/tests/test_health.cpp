#include "test.hpp"

#include <iterator>

using namespace test;

int main() {
    const Step valid[]{user(0), answer(1)};
    const Step tail[]{user(0), answer(1), user(2), call(3), call(4, "b")};
    const Step broken[]{user(0), result(1), result(2), call(3), answer(4)};
    const auto accepted = verify(valid);
    const auto repaired = verify(tail, {{}, false, Mode::trim_incomplete_turn});
    Diagnostic limited[1];
    const auto rejected_report = verify(broken, {}, limited);
    CHECK(rejected_report.issue_count == 3 && rejected_report.written == 1);
    CHECK(limited[0].step == 1 && limited[0].code == Code::STRAY_RESULT);
    CHECK(limited[0].byte == no_position);
    CHECK(repaired.issue_count == 3 && repaired.written == 0);

    Diagnostic full[4];
    const auto replay = verify(broken, {}, full);
    CHECK(replay.written == 3 && replay.issues.values == rejected_report.issues.values);
    CHECK(full[2].code == Code::ORPHAN_CALL && full[2].step == 3);
    const auto unfinished = verify(tail, {}, full);
    CHECK(unfinished.written == 3);
    CHECK(full[2].code == Code::EMPTY_TERMINAL && full[2].step == 5);

    DatasetHealth health;
    health.add(accepted);
    health.add(repaired);
    health.add(rejected_report);
    CHECK(health.trajectories == 3 && health.accepted == 1);
    CHECK(health.repaired == 1 && health.rejected == 1);
    CHECK(health.input_steps == 12 && health.kept_steps == 4);
    CHECK(health.issues[Code::ORPHAN_CALL] == 3 && health.affected[Code::ORPHAN_CALL] == 2);
    CHECK(health.issues[Code::STRAY_RESULT] == 2 && health.affected[Code::STRAY_RESULT] == 1);
    CHECK(health.issues[Code::EMPTY_TERMINAL] == 1 && health.affected[Code::EMPTY_TERMINAL] == 1);
    CHECK(health.issues[Code::INVALID_STEP] == 0);

    constexpr std::string_view expected[]{
        "ORPHAN_CALL", "STRAY_RESULT", "INVALID_JSON_ARGS", "SCHEMA_MISMATCH",
        "NON_MONOTONIC_TS", "NON_MONOTONIC_TURN", "EMPTY_TERMINAL", "DUPLICATE_CALL",
        "INVALID_STEP", "INVALID_SEQUENCE", "JSON_DEPTH_LIMIT"
    };
    static_assert(std::size(expected) == code_count);
    for (std::size_t i = 0; i < code_count; ++i)
        CHECK(code_name(static_cast<Code>(i)) == expected[i]);
    CHECK(code_name(Code::count) == "UNKNOWN");
    CHECK(health.issues[Code::count] == 0);
}

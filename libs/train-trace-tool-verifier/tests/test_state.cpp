#include "test.hpp"

#include <algorithm>

using namespace test;

namespace {

void check_short_sequences() {
    // u/a are user/assistant. Lowercase p and q are calls, uppercase are results.
    // Enumerate every legal word through length six independently of the verifier.
    constexpr std::array<std::string_view, 15> legal{
        "ua", "uaua", "upPa", "uqQa",
        "uauaua", "uaupPa", "uauqQa", "upPaua", "uqQaua",
        "upPqQa", "uqQpPa", "upqPQa", "upqQPa", "uqpPQa", "uqpQPa"
    };
    constexpr std::string_view alphabet = "uapqPQ";
    constexpr Options trim{{}, false, Mode::trim_incomplete_turn};
    std::array<Step, 6> trace;
    std::array<char, 6> word;
    std::size_t combinations = 1;
    for (std::size_t length = 1; length <= trace.size(); ++length) {
        combinations *= alphabet.size();
        for (std::size_t n = 0; n < combinations; ++n) {
            auto digits = n;
            for (std::size_t i = 0; i < length; ++i) {
                word[i] = alphabet[digits % alphabet.size()];
                digits /= alphabet.size();
                switch (word[i]) {
                case 'u': trace[i] = user(i); break;
                case 'a': trace[i] = answer(i); break;
                case 'p': trace[i] = call(i, "p"); break;
                case 'q': trace[i] = call(i, "q"); break;
                case 'P': trace[i] = result(i, "p"); break;
                case 'Q': trace[i] = result(i, "q"); break;
                }
            }
            const std::string_view key(word.data(), length);
            const bool expected = std::find(legal.begin(), legal.end(), key) != legal.end();
            const auto report = verify(std::span(trace).first(length), trim);
            CHECK((report.verdict == Verdict::accepted) == expected);
            if (report.verdict == Verdict::repaired) {
                const auto prefix = key.substr(0, report.kept_steps);
                CHECK(std::find(legal.begin(), legal.end(), prefix) != legal.end());
                CHECK(key[report.kept_steps] == 'u');
            }
        }
    }
}

} // namespace

int main() {
    check_short_sequences();
    const Step conversational[]{user(0), answer(1), user(2), answer(3)};
    CHECK(verify(conversational).verdict == Verdict::accepted);

    Step valid[]{
        {Role::system, 0, -1, "instructions"}, user(1),
        call(2), call(3, "b"), result(4, "b"), result(5),
        call(6, "c"), result(7, "c"), answer(8), user(9), answer(10)
    };
    valid[3].timestamp = valid[2].timestamp;
    auto report = verify(valid);
    CHECK(report.verdict == Verdict::accepted);
    CHECK(report.issue_count == 0 && report.kept_steps == 11);

    const Step interleaved[]{user(0), call(1), call(2, "b"), result(3),
                             call(4, "c"), result(5, "b"), result(6, "c"), answer(7)};
    CHECK(verify(interleaved).verdict == Verdict::accepted);

    const Step mismatch[]{user(0), call(1), result(2, "b"), answer(3)};
    Diagnostic diagnostics[3];
    report = verify(mismatch, {}, diagnostics);
    CHECK(report.verdict == Verdict::rejected);
    CHECK(report.issue_count == 2 && report.written == 2);
    CHECK(diagnostics[0].code == Code::STRAY_RESULT && diagnostics[0].step == 2);
    CHECK(diagnostics[1].code == Code::ORPHAN_CALL && diagnostics[1].step == 1);

    const Step early[]{user(0), result(1), call(2), answer(3)};
    rejected(early, Code::STRAY_RESULT);
    rejected(early, Code::ORPHAN_CALL);
    const Step duplicate[]{user(0), call(1), call(2), result(3), answer(4)};
    rejected(duplicate, Code::DUPLICATE_CALL);
    const Step twice[]{user(0), call(1), result(2), result(3), answer(4)};
    rejected(twice, Code::STRAY_RESULT);
    const Step reuse[]{user(0), call(1), result(2), answer(3),
                       user(4), call(5), result(6), answer(7)};
    rejected(reuse, Code::DUPLICATE_CALL);
    const Step late[]{user(0), call(1), answer(2), user(3), result(4), answer(5)};
    rejected(late, Code::ORPHAN_CALL);
    rejected(late, Code::STRAY_RESULT);

    const Step outside[]{call(0), result(1), answer(2)};
    rejected(outside, Code::INVALID_SEQUENCE);
    const Step repeated_user[]{user(0), user(1), answer(2)};
    rejected(repeated_user, Code::INVALID_SEQUENCE);
    const Step repeated_answer[]{user(0), answer(1), answer(2)};
    rejected(repeated_answer, Code::INVALID_SEQUENCE);
    const Step system_late[]{user(0), {Role::system, 1, 1, ""}, answer(2)};
    rejected(system_late, Code::INVALID_SEQUENCE);
    const Step no_id[]{user(0), call(1, "  "), result(2, "  "), answer(3)};
    rejected(no_id, Code::INVALID_STEP);
    const Step blank_answer[]{user(0), {Role::assistant, 1, 1, "\t \r\n"}};
    rejected(blank_answer, Code::EMPTY_TERMINAL);
    rejected({}, Code::EMPTY_TERMINAL);

    valid[3].timestamp = 1;
    rejected(valid, Code::NON_MONOTONIC_TS);
    valid[3].timestamp = 2;
    valid[3].turn_index = 2;
    rejected(valid, Code::NON_MONOTONIC_TURN);
    valid[3].turn_index = 0;
    rejected(valid, Code::NON_MONOTONIC_TURN);
}

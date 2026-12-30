#include "check.hpp"

#include <string>

int main() {
    using reward_core::CodeError;
    using reward_core::Format;
    struct Sample {
        std::string_view text;
        reward_core::TestSummary expected;
        Format format;
    };
    constexpr Sample samples[] = {
        {"TAP version 13\r\n1..3\r\nok 1 - green\r\nnot ok 2\r\nok 3 # skip later", {3,1,1}, Format::tap},
        {"# suite\nok\nnot ok - broken\n  ---\n  expected: 2\n  ...\n1..2", {2,1,0}, Format::tap},
        {"TAP version 14\nok 1\nnot ok 2 # TODO fix\nok 3 # SKIP\n1..3", {3,0,2}, Format::tap},
        {"ok 1 - tests passed, see log\nnot ok 2", {2,1,0}, Format::tap},
        {"ok - first\nnot ok - second\n", {2,1,0}, Format::tap},
        {"Test project .\n67% tests passed, 1 tests failed out of 3\nTotal Test time = 0.04 sec", {3,1,0}, Format::ctest},
        {"100% tests passed, 0 tests failed out of 1234", {1234,0,0}, Format::ctest},
        {"0% tests passed, 2 tests failed out of 2", {2,2,0}, Format::ctest},
        {"100% tests passed, 0 tests failed out of 3\nThe following tests did not run:\n 2 - slow (Skipped)", {3,0,1}, Format::ctest},
        {"Tests run: 10, Failures: 2, Errors: 1, Skipped: 3", {10,3,3}, Format::junit},
        {"Tests run: 4, Failures: 2, Errors: 1", {4,3,0}, Format::junit},
        {"<testsuite tests='4294967295' failures='1'/>", {4294967295U,1,0}, Format::junit},
        {"<testsuite skipped=\"1\" errors = '1' tests = \"6\" name='unit > group' failures='2'/>", {6,3,1}, Format::junit},
        {"<?xml version='1.0'?><testsuites><!-- no extra counts -->"
         "<testsuite tests='5' failures='2' errors='1'/>"
         "<testsuite tests='3' skipped='1'><testcase name='t'/></testsuite></testsuites>", {8,3,1}, Format::junit},
        {"<testsuites tests='4' failures='1'><testsuite tests='4' failures='1'>"
         "<system-out><![CDATA[<testsuite tests='100'/>]]></system-out></testsuite></testsuites>", {4,1,0}, Format::junit},
    };
    for (const auto& s : samples) {
        const auto detected = reward_core::parse_report(s.text);
        CHECK_INPUT(s.text, detected && detected.tests == s.expected);
        const auto explicit_format = reward_core::parse_report(s.text, s.format);
        CHECK_INPUT(s.text, explicit_format && explicit_format.tests == s.expected);
    }
    constexpr std::string_view invalid[] = {
        "", "no results", "okey", "notok", "ok 0", "1..0", "1..2\nok", "1..2\nok 1\nok 1",
        "ok\n  ---\nnot ok\n  ...", "not ok\n100% tests passed, 0 tests failed out of 5",
        "ok 1\n1..1\nok 2", "1..1\n1..1\nok", "ok 1\nBail out! fatal", "ok 1\n---",
        "ok 1\nnot ok 4294967296", "TAP version 13\n# no results", std::string_view("ok\0bad",6),
        "100% tests passed, 1 tests failed out of 3", "99% tests passed, 7 tests failed out of 3",
        "50% tests passed, 2 tests failed out of 10", "0% tests passed, 0 tests failed out of 0",
        "100% tests passed, 0 tests failed out of 5\n100% tests passed, 0 tests failed out of 5",
        "Tests run: 4, Failures: 4, Errors: 1", "Tests run: 4, Failures: -1, Errors: 0",
        "<testsuite/>", "<testsuite tests='0'/>", "<testsuite tests='1'>", "<testsuite tests=1/>",
        "<testsuite tests='-1'/>", "<testsuite tests='1.0'/>", "<testsuite tests='4294967296'/>",
        "<testsuite tests='1' failures='1' errors='4294967295'/>", "<testsuite tests='2' skipped='3'/>",
        "<testsuite tests='1' tests='2'/>", "<testsuite tests='1'></testsuites>",
        "<testsuite tests='2'/><testsuite tests='1'/>", "<testsuite tests='1'/> garbage",
        "<testsuites tests='1'><testsuite tests='2'/></testsuites>",
        "<testsuites><testsuite tests='4294967295'/><testsuite tests='1'/></testsuites>",
        "<!DOCTYPE testsuite><testsuite tests='4'/>"
    };
    for (auto text : invalid) {
        CHECK_INPUT(text, !reward_core::parse_report(text));
        CHECK_INPUT(text, reward_core::grade_code(text).reward == 0);
    }
    CHECK(!reward_core::parse_report("ok", Format::junit));
    CHECK(!reward_core::parse_report("ok", Format::ctest));
    std::string nested;
    for (int i = 0; i < 33; ++i) nested += "<testsuites>";
    CHECK(reward_core::parse_report(nested).error == CodeError::limit);
    std::string large(reward_core::max_report_bytes - 2, ' ');
    large += "ok";
    CHECK(reward_core::parse_report(large));
    CHECK(reward_core::parse_report(large + " ").error == CodeError::limit);
}

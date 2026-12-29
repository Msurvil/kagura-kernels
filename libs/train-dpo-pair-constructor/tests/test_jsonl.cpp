#include <dpo/jsonl.hpp>

#include "check.hpp"

#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

struct Comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

int main() {
    using namespace dpo;
    using namespace std::string_view_literals;
    const Candidate rows[]{
        {"h", "a\"", "x\n\\\t\0\x1f"sv, 1.25, 8, Verification::Passed, "\xc3\xa9", "tag"},
        {"h", "b", "\xf0\x9f\x91\x8d", -0.0, 10, Verification::Failed, "\xc3\xa9", "tag"},
    };
    const std::string expected =
        "{\"chosen\":\"x\\u000a\\\\\\u0009\\u0000\\u001f\",\"chosen_id\":\"a\\\"\","
        "\"chosen_length\":8,\"chosen_score\":1.25,\"chosen_verification\":\"passed\","
        "\"margin\":1.25,\"prompt\":\"\xc3\xa9\",\"prompt_hash\":\"h\","
        "\"rejected\":\"\xf0\x9f\x91\x8d\",\"rejected_id\":\"b\",\"rejected_length\":10,"
        "\"rejected_score\":0,\"rejected_verification\":\"failed\",\"stratum\":\"tag\","
        "\"weight\":1}\n";
    Builder builder;
    std::ostringstream train, validation;
    train.imbue(std::locale(std::locale::classic(), new Comma));
    train << std::hex << std::setw(20) << std::setprecision(1);
    write_jsonl(builder.build(rows).pairs, train, validation);
    CHECK(train.str() == expected);
    CHECK(validation.str().empty());
    const auto data = builder.build(rows, {.validation_fraction = 1});
    write_jsonl(data.pairs, train, validation);
    CHECK(train.str() == expected);
    CHECK(validation.str() == expected);
    expect_error([&] { write_jsonl(data.pairs, train, train); });
    validation.setstate(std::ios::badbit);
    expect_error<std::ios_base::failure>([&] { write_jsonl(data.pairs, train, validation); });
}

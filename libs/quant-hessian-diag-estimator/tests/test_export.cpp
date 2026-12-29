#include "check.hpp"
#include "qhess/allocation.hpp"

#include <array>
#include <locale>
#include <span>
#include <string>

namespace test {
struct CommaDecimal : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
} // namespace test

int main() {
    const std::string header =
        "layer,expert_id,sensitivity_score,weight_count,error_1.5,error_2.0,error_4.0,error_8.0,"
        "delta_error_per_byte_1.5,delta_error_per_byte_2.0,delta_error_per_byte_4.0,delta_error_per_byte_8.0\n";
    const qhess::AllocationTable empty(std::span<const qhess::Expert>{});
    test::check(empty.csv() == header && empty.json() == "[]\n");

    const std::array<qhess::Expert, 2> experts{{
        {5, 2, {16, {-0.0, 0, 0, 0}}},
        {0, 9, {8, {6.5, 4, 2, 0.25}}}
    }};
    const qhess::AllocationTable table(experts);
    const std::string expected =
        "[{\"layer\":0,\"expert_id\":9,\"sensitivity_score\":6.5,\"weight_count\":8,"
        "\"error\":{\"1.5\":6.5,\"2.0\":4,\"4.0\":2,\"8.0\":0.25},"
        "\"delta_error_per_byte\":{\"1.5\":0,\"2.0\":5,\"4.0\":1,\"8.0\":0.4375}},"
        "{\"layer\":5,\"expert_id\":2,\"sensitivity_score\":0,\"weight_count\":16,"
        "\"error\":{\"1.5\":0,\"2.0\":0,\"4.0\":0,\"8.0\":0},"
        "\"delta_error_per_byte\":{\"1.5\":0,\"2.0\":0,\"4.0\":0,\"8.0\":0}}]\n";
    const auto previous = std::locale::global(std::locale(std::locale::classic(), new test::CommaDecimal));
    test::check(table.json() == expected);
    test::check(table.csv() == header + "0,9,6.5,8,6.5,4,2,0.25,0,5,1,0.4375\n"
                                       "5,2,0,16,0,0,0,0,0,0,0,0\n");
    std::locale::global(previous);
}

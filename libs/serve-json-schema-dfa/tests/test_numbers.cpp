#include "check.hpp"

int main() {
    using serve_json::Dfa;
    auto num = Dfa::compile(R"({"type":"number"})");
    auto integer = Dfa::compile(R"({"type":"integer"})");
    for (auto v : {"-0", "0", "3", "-10", "0.000e-123", "0.3E1", "1.20e+1", "3.0",
                   "-4500.000e-02", "1200E-0", "9007199254740993", "-0.00012E+005",
                   "1e9999999999999999999999999", "0.0e-99999999999999999999999999"}) {
        test::document(num, v, true);
        test::document(integer, v, true);
    }
    for (auto v : {"0.01", "-2.003e2", "0.1e0", "1200e-3", "0.01e-1", "2.00e-1",
                   "9007199254740993.00000000000000000000000001", "1E-9999999999999999999999"}) {
        test::document(num, v, true);
        test::document(integer, v, false);
    }
    for (auto v : {"", " ", "+1", "- 1", "01", "-00.12", "1.", ".123", "0.E1", "1e", "e1",
                   "1e+", "1e--2", "1e2.3", "0x1", "NaN", "-Infinity", "[1]", "1 2", "3.e2"}) {
        test::document(num, v, false);
        test::document(integer, v, false);
    }
    auto s = test::prefix(integer, "1.234e");
    auto next = integer.next_bytes(s);
    test::check(next.count() == 11 && next['+'] && !next['-']);
    test::check(integer.advance(s, "0") && !integer.accepting(s));
    test::check(!integer.advance(s, " ") && integer.advance(s, "3") && integer.accepting(s));
    s = test::prefix(integer, "200e-");
    next = integer.next_bytes(s);
    test::check(next.count() == 3 && next['0'] && next['1'] && next['2']);
    // Compare exact decimal decisions against a separate rational calculation.
    for (int n = 0; n <= 650; ++n) {
        for (int shift = -4; shift <= 4; ++shift) {
            std::string v = "-" + std::to_string(n / 100) + "." +
                            std::to_string(n / 10 % 10) + std::to_string(n % 10) +
                            "e" + std::to_string(shift);
            int numerator = n, denominator = 100;
            for (int i = 0; i < shift; ++i) numerator *= 10;
            for (int i = shift; i < 0; ++i) denominator *= 10;
            test::check(integer.accepts(v) == (numerator % denominator == 0));
        }
    }
    return 0;
}

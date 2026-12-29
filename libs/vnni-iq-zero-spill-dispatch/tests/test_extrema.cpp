#include "test_support.hpp"

using namespace vnni_iq;

int main() {
    for (auto f : formats) {
        test::Data d(f, 1, 2, max_columns);
        for (int sign : {-1, 1}) {
            const auto code = f == Format::iq1_5 ? (sign > 0 ? 5 : 4) :
                              sign < 0 ? 0 : (f == Format::iq2 ? 3 : 7);
            const int weight = sign * (f == Format::iq1_5 ? 1 : f == Format::iq2 ? 3 : 11);
            std::fill(d.indices.begin(), d.indices.end(), static_cast<std::uint8_t>(code));
            std::fill_n(d.acts.begin(), max_columns, 255);
            std::fill(d.acts.begin() + max_columns, d.acts.end(), 0);
            d.repack();
            const auto expected = static_cast<std::int64_t>(max_columns) * 255 * weight;
            CHECK(gemv(f, d.problem()) == Status::ok);
            CHECK(d.result[0] == expected && d.result[1] == 0);
            CHECK(gemv(f, d.problem(), Backend::scalar) == Status::ok);
            CHECK(d.result[0] == expected && d.result[1] == 0);
        }
    }
}

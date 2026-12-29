#include "test_support.hpp"

using namespace vnni_iq;

int main() {
    constexpr auto invalid = static_cast<Format>(100);
    constexpr auto huge = static_cast<std::size_t>(-1);
    CHECK(gemv(invalid, {}) == Status::invalid_shape);
    CHECK(gemv(Format::iq2, {0, 1, huge, {}, {}, {}}) == Status::invalid_shape);
    CHECK(pack(Format::iq3, 1, max_columns + 1, {}, {}) == Status::invalid_shape);
    CHECK(layout(invalid, 10).bytes_per_row == 0);
    for (auto f : formats) {
        CHECK(gemv(f, {0, 2, 40, {}, {}, {}}) == Status::ok);
        CHECK(gemv(f, {3, 0, 40, {}, {}, {}}) == Status::ok);
        CHECK(gemv(f, {huge, huge, 40, {}, {}, {}}) == Status::short_buffer);
        CHECK(pack(f, huge, 512, {}, {}) == Status::short_buffer);
        test::Data d(f, 5, 2, 512);
        auto p = d.problem();
        p.activations = p.activations.first(p.activations.size() - 1);
        CHECK(gemv(f, p) == Status::short_buffer);
        p = d.problem();
        p.packed = p.packed.first(p.packed.size() - 1);
        CHECK(gemv(f, p) == Status::short_buffer);
        CHECK(pack(f, 5, 512, d.indices, std::span(d.weights).subspan(1)) == Status::short_buffer);
        CHECK(pack(f, 5, 512, std::span(d.indices).subspan(1), d.weights) == Status::short_buffer);
        p = d.problem();
        p.output = p.output.first(9);
        CHECK(gemv(f, p) == Status::short_buffer);
        CHECK(std::all_of(d.result.begin(), d.result.end(), [](int x) { return x == -42; }));
        const auto k = block_columns(f);
        for (auto cols : {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, k-1, k, k+1, k+31, k+32, k+33}) {
            test::Data edge(f, 3, 8, cols);
            const auto expected = edge.reference();
            CHECK(gemv(f, edge.problem()) == Status::ok);
            CHECK(edge.result == expected);
            if (cols == 0)
                CHECK(std::all_of(edge.result.begin(), edge.result.end(), [](int x) { return !x; }));
        }
    }
}

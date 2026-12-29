#include "test_support.hpp"

using namespace vnni_iq;

int main() {
    for (auto f : formats) {
        CHECK(next_tile(f, 0, 4).active_tokens == 0);
        CHECK(next_tile(f, 5, 0).row_unroll == 0);
        CHECK(next_tile(f, 8, 8).active_tokens == 5);
        CHECK(next_tile(f, 3, 8).active_tokens == 3);
        CHECK(next_tile(f, 3, 8).token_tile == 4);
        CHECK(next_tile(f, 6, 8).active_tokens == 4);
        for (unsigned m = 1; m <= 33; ++m) {
            for (unsigned r : {1u, 2u, 3u, 4u, 7u, 9u}) {
                unsigned left = m;
                unsigned passes = 0;
                while (left) {
                    const auto p = next_tile(f, left, r);
                    CHECK(p.row_unroll <= r && p.active_tokens && p.active_tokens <= left);
                    CHECK(YmmRegisterBudgetModel::accepts(f, p.row_unroll, p.token_tile));
                    CHECK(p.live_ymms == YmmRegisterBudgetModel::count(
                        f, p.row_unroll, p.active_tokens).live());
                    CHECK(p.live_ymms <= 15);
                    for (const auto height : row_unrolls)
                        if (height <= r && YmmRegisterBudgetModel::accepts(f, height, p.token_tile))
                            CHECK(p.row_unroll >= height);
                    CHECK(m == 1 || p.active_tokens >= 2);
                    left -= p.active_tokens;
                    ++passes;
                }
                CHECK(passes == (m + 4) / 5);
                test::Data d(f, r, m, block_columns(f) + 17);
                const auto expected = d.reference();
                CHECK(gemv(f, d.problem()) == Status::ok);
                CHECK(d.result == expected);
            }
        }
    }
}

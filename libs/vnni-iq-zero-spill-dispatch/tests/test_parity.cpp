#include "test_support.hpp"
#include "internal.hpp"

using namespace vnni_iq;

int main() {
    for (auto f : formats) {
        for (auto r : row_unrolls) {
            for (auto t : token_tiles) {
                for (unsigned extra : {0u, 47u}) {
                    test::Data d(f, r * 2, t * 2, block_columns(f) * 3 + extra);
                    const auto expected = d.reference();
                    for (auto backend : {Backend::scalar, Backend::avx2, Backend::avx_vnni}) {
                        if (!available(backend)) continue;
                        std::fill(d.result.begin(), d.result.end(), -42);
                        CHECK(detail::forced(f, d.problem(), backend, r, t) == Status::ok);
                        CHECK(d.result == expected);
                        std::fill(d.result.begin(), d.result.end(), -42);
                        const auto status = detail::fixed(f, d.problem(), backend, r, t);
                        if (YmmRegisterBudgetModel::accepts(f, r, t)) {
                            CHECK(status == Status::ok);
                            CHECK(d.result == expected);
                        } else CHECK(status == Status::invalid_tile);
                    }
                }
            }
        }
    }
}

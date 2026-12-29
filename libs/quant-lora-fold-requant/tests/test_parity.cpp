#include "support.hpp"

int main() {
    constexpr std::size_t rows = 7, rank = 5;
    for (const auto cols : {1u, 8u, 15u, 31u, 32u, 33u, 56u, 63u, 96u}) {
        const auto b = test::random_values(rows * rank, 211);
        const auto a = test::random_values(rank * cols, 332);
        const std::array adapters{qlfr::Adapter{rank, 0.7f, b, a}};
        const auto w = test::random_values(rows * cols, 688);
        test::Floats scratch(rows * cols);
        for (const auto f : test::formats) {
            const auto base = test::encode(rows, cols, f, w);
            const qlfr::Matrix m{rows, cols, f, base};
            test::Bytes scalar(base.size()), auto_out(base.size()), simd(base.size());
            const auto s = qlfr::fold(m, adapters, {f, scalar}, scratch, {1, qlfr::Kernel::scalar});
            const auto t = qlfr::fold(m, adapters, {f, auto_out}, scratch, {4});
            const auto u = qlfr::fold(m, adapters, {f, simd}, scratch, {9, qlfr::Kernel::avx2_fma});
            CHECK(s && t && scalar == auto_out && test::same_metrics(s.metrics, t.metrics));
            if (qlfr::avx2_fma_available()) {
                CHECK(u && scalar == simd && test::same_metrics(s.metrics, u.metrics));
            } else {
                CHECK(u.status == qlfr::Status::unsupported_kernel);
            }
        }
    }
}

#include "test_support.hpp"

using namespace vnni_iq;

int main() {
    CHECK(available(best_backend()));
    CHECK(available(Backend::automatic) && available(Backend::scalar));
    CHECK(best_backend() != Backend::automatic);
    test::Data d(Format::iq3, 4, 10, 2048);
    const auto expected = d.reference();
    using Kernel = MicroKernel<Format::iq3, 1, 5>;
    for (auto b : {Backend::scalar, Backend::automatic, Backend::avx2, Backend::avx_vnni,
                   static_cast<Backend>(999)}) {
        std::fill(d.result.begin(), d.result.end(), -42);
        if (available(b)) {
            CHECK(Kernel::run(d.problem(), b) == Status::ok);
            CHECK(d.result == expected);
        } else {
            CHECK(Kernel::run(d.problem(), b) == Status::unsupported_backend);
            CHECK(d.result[0] == -42);
        }
    }
    auto p = d.problem();
    p.tokens = 9;
    CHECK(Kernel::run(p) == Status::invalid_tile);
}

#include "test_support.hpp"
#include "internal.hpp"

using namespace vnni_iq;
using Model = YmmRegisterBudgetModel;

static_assert(Model::physical == 16 && Model::limit == 15);
static_assert(MicroKernel<Format::iq3, 4, 2>::budget.live() == 15);
static_assert(MicroKernel<Format::iq2, 1, 5>::budget.live() == 14);
static_assert(Model::count(Format::iq1_5, 2, 8).accum == 16);
static_assert(!Model::accepts(Format::iq2, 2, 4)); // Exactly 16 violates the reserve.
static_assert(!Model::accepts(Format::iq3, 1, 3));

int main() {
    for (auto f : formats) {
        for (auto r : row_unrolls) {
            for (auto t : token_tiles) {
                auto budget = Model::count(f, r, t);
                CHECK(budget.accum == r * t && budget.act_cache == t && budget.scratch == 2);
                CHECK(budget.lut_unpack == (f == Format::iq2 ? 2 : 3));
                const bool valid = t <= 2 || (r == 1 && t <= 5);
                CHECK(Model::accepts(f, r, t) == valid);
                CHECK(budget.fits() == valid);
                if (available(Backend::avx2))
                    CHECK((detail::avx2_kernel(f, r, t) != nullptr) == valid);
                if (available(Backend::avx_vnni))
                    CHECK((detail::vnni_kernel(f, r, t) != nullptr) == valid);
            }
        }
        CHECK(!Model::accepts(f, 3, 1));
        CHECK(!Model::count(f, ~0u, ~0u).fits());
        CHECK(Model::count(f, 2, 8).live() > 16);
        CHECK(detail::fixed(f, {}, Backend::scalar, 2, 8) == Status::invalid_tile);
    }
}

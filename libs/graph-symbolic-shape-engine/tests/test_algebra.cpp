#include "check.hpp"

int main() {
    using namespace symshape;
    static_assert(B == Dim{1, 0, 0, 0} && S != H);
    static_assert(Dim{-3}.is_constant() && !B.is_constant());
    const Dim expr = 3 * (S + B) - (2 * S - H) + 7;
    CHECK(expr == Dim{3, 1, 1, 7});
    CHECK(expr.coefficients() == std::array<Int, 4>{3, 1, 1, 7});
    CHECK(expr == 7 + H + S + B * 3);
    CHECK(-(B - S) == S - B);
    CHECK(expr - expr == 0);
    CHECK(0 * expr == 0);
    CHECK((B + 2 - B) * S == S + S);
    CHECK((S - S) * (B + H) == 0);
    CHECK((expr * -6) / -3 == expr * 2);
    CHECK((B / 2).error() == Error::non_affine);
    CHECK(((2 * H + 1) / 2).error() == Error::non_affine);
    CHECK((Dim{0} / 0).error() == Error::zero_divisor);

    const Dim invalid = B * (S + 2);
    CHECK(invalid.error() == Error::non_affine);
    CHECK(!invalid.is_constant());
    CHECK((invalid * 0).error() == Error::non_affine);
    CHECK((B + invalid).error() == Error::non_affine);
    CHECK((invalid - invalid).error() == Error::non_affine);
    CHECK(test::failed(invalid.resolve({1, 1, 1}), Error::non_affine));
    return 0;
}

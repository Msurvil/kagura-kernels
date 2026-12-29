#include "support.hpp"

namespace fx {
fx::Bytes vector4(float a, float b, float c, float d) {
    return fx::safe({{"x", "F32", {4}, fx::floats({a, b, c, d})}});
}
} // namespace fx

int main() {
    const auto a = fx::vector4(3, 4, 0, 0);
    const auto b = fx::vector4(3, 0, -2, 0);
    const auto m = fx::metrics(a, b);
    CHECK(m.samples == 4 && m.non_finite == 0 && m.bytes_read == 32);
    CHECK(m.max_abs_err == 4 && fx::near(m.rmse, std::sqrt(5.)));
    CHECK(fx::near(m.cosine, 9. / std::sqrt(325.)));
    CHECK(fx::near(m.sqnr_db, 10 * std::log10(1.25)));
    CHECK(fx::near(fx::metrics(b, a).sqnr_db, 10 * std::log10(13. / 20)));
    const auto zero = fx::vector4(0, 0, 0, 0);
    const auto same = fx::metrics(zero, zero);
    CHECK(same.rmse == 0 && same.max_abs_err == 0 && same.cosine == 1);
    CHECK(std::isinf(same.sqnr_db) && same.sqnr_db > 0);
    const auto from_zero = fx::metrics(zero, a);
    CHECK(from_zero.cosine == 0 && std::isinf(from_zero.sqnr_db) && from_zero.sqnr_db < 0);
    CHECK(fx::metrics(a, zero).sqnr_db == 0);
    CHECK(fx::metrics(a, fx::vector4(-3, -4, 0, 0)).cosine == -1);

    ggdiff::Options opts;
    opts.thresholds = {m.rmse, m.max_abs_err, m.cosine, m.sqnr_db, false};
    CHECK(fx::diff(a, b, opts).passed());
    opts.thresholds = {1., 3., 0.9, 10., false};
    const auto bad = fx::diff(a, b, opts);
    CHECK(bad.failures == 1 && bad.tensors[0].failure == "rmse, max_abs_err, cosine, sqnr_db");
    opts.thresholds.min_cosine = -2.;
    CHECK(fx::rejected([&] { fx::diff(a, a, opts); }));
    opts.thresholds.min_cosine = std::numeric_limits<double>::quiet_NaN();
    CHECK(fx::rejected([&] { fx::diff(a, a, opts); }));

    const auto invalid = fx::vector4(0, std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN(), 1);
    const auto nonfinite = fx::diff(a, invalid);
    CHECK(!nonfinite.passed() && nonfinite.tensors[0].metrics->non_finite == 2);
    CHECK(std::isnan(nonfinite.tensors[0].metrics->rmse));
    constexpr auto high = std::numeric_limits<float>::max();
    const auto extreme = fx::metrics(fx::vector4(high, 0, 0, 0), fx::vector4(-high, 0, 0, 0));
    CHECK(extreme.rmse == high && extreme.max_abs_err == double{high} * 2);
    CHECK(extreme.cosine == -1);
}

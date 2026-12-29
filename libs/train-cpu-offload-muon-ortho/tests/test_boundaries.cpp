#include "support.hpp"

#include <limits>
#include <stdexcept>

using namespace test;

namespace {

template<class Error = std::invalid_argument, class F>
void rejects(F operation, std::source_location where = std::source_location::current()) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    check(false, "invalid operation accepted", where);
}

} // namespace

int main() {
    using muon::Workspace;
    constexpr auto max_size = std::numeric_limits<size_t>::max();
    constexpr auto max_value = std::numeric_limits<float>::max();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();

    rejects([] { Workspace invalid(0, 4); });
    rejects([] { Workspace invalid(5, 0); });
    rejects([] { Workspace invalid(1, 1, static_cast<muon::Backend>(999)); });
    rejects<std::length_error>([] { Workspace overflow(max_size, 2); });
    rejects<std::length_error>([] { Workspace overflow(max_size / sizeof(float), 1); });
    if (!muon::avx2_available()) {
        rejects([] { Workspace unavailable(1, 2, muon::Backend::avx2); });
    }

    Workspace work(2, 3);
    const Buffer original(6, 0.25f);
    Buffer w = original, g = original, v = original;
    Buffer partial(5), extra(7), square(4);
    rejects([&] { work.orthogonalize(partial, w); });
    rejects([&] { work.orthogonalize(g, extra); });
    rejects([&] { work.gram(w, partial); });
    rejects([&] { work.gram(w, std::span(w).subspan(1, 4)); });
    rejects([&] { work.gemm(square, w, w, 2); });
    rejects([&] { work.gemm(w, g, v, 0); });
    rejects<std::length_error>([&] { work.gemm(w, g, v, max_size); });
    rejects([&] { work.step(partial, g, v); });
    rejects([&] { work.step(w, g, extra); });
    rejects([&] { work.step(w, w, v); });
    rejects([&] { work.step(w, g, w); });
    rejects([&] { work.step(w, g, g); });
    rejects([&] { work.step(std::span(extra).first(6), g, std::span(extra).last(6)); });
    for (float bad : {-1.0f, inf, nan}) {
        rejects([&] { work.orthogonalize(g, w, bad); });
        rejects([&] { work.step(w, g, v, {bad}); });
        rejects([&] { work.step(w, g, v, {0.1f, bad}); });
        rejects([&] { work.step(w, g, v, {0.1f, 0.8f, bad}); });
    }
    rejects([&] { work.step(w, g, v, {0.1f, 1.0f}); });
    rejects([&] { work.step(w, g, v, {0.1f, 0.0f, 0.0f, 0.0f}); });
    g.back() = nan;
    rejects<std::domain_error>([&] { work.orthogonalize(g, w); });
    rejects<std::domain_error>([&] { work.step(w, g, v); });
    g.back() = max_value;
    rejects<std::domain_error>([&] { work.step(w, g, v); });
    g = original;
    rejects<std::domain_error>([&] { work.step(w, g, v, {max_value, 0.5f, max_value}); });
    check(w == original && v == original, "rejected operation modified state");

    // Squaring either magnitude in FP32 would overflow or underflow.
    for (float magnitude : {max_value, 1.0e-30f}) {
        Workspace scalar(1, 1);
        Buffer x{magnitude};
        scalar.orthogonalize(x, x, 1.0e-37f);
        check(x[0] > 0.69f && x[0] < 0.70f, "unstable Frobenius normalization");
    }
}

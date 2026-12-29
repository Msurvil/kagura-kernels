#include "test.hpp"

#include <limits>

int main() {
    using qmse::Status;
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    std::array<float, 257> storage{};
    for (std::size_t n = 0; n <= storage.size(); ++n) {
        const auto span = std::span(storage).first(n);
        const bool allowed = n == 32 || n == 64 || n == 128 || n == 256;
        CHECK(qmse::optimize(span).status == (allowed ? Status::ok : Status::invalid_size));
    }
    std::array<float, 32> x{}, weights{};
    CHECK(qmse::optimize(x, {}, storage).status == Status::invalid_importance);
    for (float value : {nan, inf, -inf}) {
        x.back() = value;
        const auto result = qmse::optimize(x);
        CHECK(result.status == Status::invalid_input && result.evaluations == 0);
        x.back() = 0.0f;
        weights.back() = value;
        CHECK(qmse::evaluate(x, 1.0, {}, weights).status == Status::invalid_importance);
    }
    weights.back() = -0.1f;
    CHECK(qmse::optimize(x, {}, weights).status == Status::invalid_importance);
    for (float invalid : {-0.01f, 1.01f, nan, inf, -inf}) {
        CHECK(qmse::evaluate(x, invalid).status == Status::invalid_ratio);
        CHECK(qmse::optimize(x, {.p_min = invalid}).status == Status::invalid_options);
        CHECK(qmse::optimize(x, {.cosine_weight = invalid}).status == Status::invalid_options);
    }
    for (float invalid : {-1.0f, 0.0f, nan, inf}) {
        CHECK(qmse::optimize(x, {.tolerance = invalid}).status == Status::invalid_options);
    }
    for (int invalid : {-1, 0, 1, 5, 6, 7, 9, 32}) {
        CHECK(qmse::optimize(x, {.bits = invalid}).status == Status::invalid_options);
    }
    for (int invalid : {-1, 0, 4097}) {
        CHECK(qmse::optimize(x, {.grid_intervals = invalid}).status == Status::invalid_options);
    }
    for (int invalid : {-1, 0, 257}) {
        CHECK(qmse::optimize(x, {.max_iterations = invalid}).status == Status::invalid_options);
    }
    CHECK(qmse::optimize(x, {.mode = qmse::Mode(99)}).status == Status::invalid_options);
    CHECK(qmse::optimize(x, {.method = qmse::Method(99)}).status == Status::invalid_options);
    CHECK(qmse::optimize(x, {.backend = qmse::Backend(99)}).status == Status::invalid_options);
}

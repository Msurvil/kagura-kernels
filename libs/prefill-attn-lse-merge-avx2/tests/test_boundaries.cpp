#include "check.hpp"

#include <algorithm>
#include <vector>

int main() {
    using prefill::Status;
    std::array<float, 64> row{}, out{};
    std::array<double, 64> gold{};
    row.fill(2);
    out.fill(19);
    const prefill::Split good{row, {0, 1}};
    const prefill::Split short_row{std::span{row}.first(63), {0, 1}};
    const std::array invalid{good, good, good, short_row};
    for (const auto order : test::orders) {
        CHECK(prefill::merge(invalid, out, order).status == Status::invalid_shape);
    }
    CHECK(prefill::merge({}, out, static_cast<prefill::Reduction>(99)).status
          == Status::invalid_reduction);
    CHECK(prefill::merge({}, out, {}, static_cast<prefill::Backend>(99)).status
          == Status::unavailable_backend);
    if (!prefill::avx2_fma_available()) {
        CHECK(prefill::merge({}, out, {}, prefill::Backend::avx2_fma).status
              == Status::unavailable_backend);
    }
    constexpr std::array<std::size_t, 10> bad_dims{0, 1, 63, 65, 127, 193, 320, 511, 513, 1024};
    for (const auto dim : bad_dims) {
        std::vector<float> bad(dim, 17);
        CHECK(prefill::merge({}, bad).status == Status::invalid_dimension);
        CHECK(prefill::attention_chunk({}, {}, bad).status == Status::invalid_dimension);
        CHECK(prefill::Accumulator(dim).add(good) == Status::invalid_dimension);
        CHECK(std::all_of(bad.begin(), bad.end(), [](float x) { return x == 17; }));
    }
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    prefill::Accumulator acc(64);
    CHECK(acc.add(good) == Status::ok);
    for (const auto stats : {prefill::Stats{inf, 1}, prefill::Stats{0, -1},
                             prefill::Stats{0, inf}, prefill::Stats{nan, 1}, prefill::Stats{0, nan}}) {
        CHECK(acc.add({row, stats}) == Status::invalid_metadata);
    }
    CHECK(acc.add(short_row) == Status::invalid_shape);
    CHECK(acc.combine(prefill::Accumulator(128)) == Status::invalid_shape);
    CHECK(acc.finish(std::span{out}.first(32)).status == Status::invalid_shape);
    CHECK(acc.stats().sum_exp == 1 && acc.stats().max == 0);

    const std::array scores{1.0f, 2.0f};
    CHECK(prefill::attention_chunk(scores, row, out).status == Status::invalid_shape);
    CHECK(prefill::attention_reference(scores, row, gold).status == Status::invalid_shape);
    const std::array bad_score{std::numeric_limits<float>::quiet_NaN()};
    CHECK(prefill::attention_chunk(bad_score, row, out).status == Status::invalid_metadata);
    CHECK(prefill::attention_reference(bad_score, row, gold).status == Status::invalid_metadata);
    CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 19; }));
    CHECK(acc.finish(out) && out == row);

    acc.reset();
    const prefill::Split huge{row, {0, std::numeric_limits<double>::max()}};
    CHECK(acc.add(huge) == Status::ok);
    CHECK(acc.add(huge) == Status::invalid_metadata);
    CHECK(acc.stats().sum_exp == huge.stats.sum_exp);
    CHECK(acc.finish(out) && out == row);

    for (const auto dim : test::dimensions) {
        for (const auto backend : test::available_backends()) {
            for (const auto order : test::orders) {
                std::vector<float> storage(dim + 2, 99);
                auto middle = std::span{storage}.subspan(1, dim);
                std::fill(middle.begin(), middle.end(), 4);
                std::vector<float> other(dim, -2);
                const std::array inputs{prefill::Split{middle, {0, 1}},
                                        prefill::Split{other, {0, 1}}};
                CHECK(prefill::merge(inputs, middle, order, backend));
                CHECK(storage.front() == 99 && storage.back() == 99);
                CHECK(std::all_of(middle.begin(), middle.end(), [](float x) { return x == 1; }));
            }
        }
    }
}

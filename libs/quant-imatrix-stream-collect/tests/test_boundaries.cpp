#include "test.hpp"

int main() {
    EXPECT_THROW(std::invalid_argument, imatrix::Tensor(0));
    if constexpr (sizeof(std::size_t) > 4)
        EXPECT_THROW(std::invalid_argument, imatrix::Tensor(std::numeric_limits<std::size_t>::max()));
    EXPECT_THROW(std::invalid_argument, imatrix::Tensor(1, {static_cast<imatrix::Summation>(82)}));
    imatrix::Collector collection;
    EXPECT_THROW(std::invalid_argument, collection.add_tensor("", 1));
    EXPECT_THROW(std::invalid_argument, collection.add_tensor(std::string(65536, 'x'), 2));
    EXPECT_THROW(std::invalid_argument, collection.add_tensor(std::string("a\0b", 3), 3));
    EXPECT_THROW(std::out_of_range, collection.at("missing"));
    collection.add_tensor("layer", 3);
    EXPECT_THROW(std::invalid_argument, collection.add_tensor("layer", 5));

    imatrix::Tensor empty(3);
    empty.add({});
    empty.add_bf16({});
    CHECK(empty.n_tokens() == 0);
    EXPECT_THROW(std::domain_error, empty.importance(0));
    EXPECT_THROW(std::domain_error, empty.diagnose());
    EXPECT_THROW(std::logic_error, empty.variance(0));
    constexpr float good[] = {1, -2, 3};
    if (!imatrix::avx2_available())
        EXPECT_THROW(std::runtime_error, empty.add(good, imatrix::Backend::avx2));
    EXPECT_THROW(std::invalid_argument, empty.add(good, static_cast<imatrix::Backend>(55)));

    for (auto backend : test::backends()) {
        imatrix::Collector stats;
        auto& t = stats.add_tensor("x", 3, {imatrix::Summation::exact, true, true});
        EXPECT_THROW(std::domain_error, t.variance(0));
        t.add(good, backend);
        const auto before = imatrix::encode(stats);
        EXPECT_THROW(std::out_of_range, t.importance(3));
        EXPECT_THROW(std::out_of_range, t.variance(3));
        EXPECT_THROW(std::invalid_argument, t.add(std::span(good).first(2), backend));
        std::vector<std::uint16_t> bf(31, 0);
        EXPECT_THROW(std::invalid_argument, t.add_bf16(bf, backend));
        for (auto index : {0, 15, 32}) {
            for (std::uint16_t raw : {0x7f80, 0xff80, 0x7fc0, 0xff81}) {
                bf.assign(33, 0x3f80);
                bf[index] = raw;
                EXPECT_THROW(std::invalid_argument, t.add_bf16(bf, backend));
                std::vector<float> values(33, 1.0f);
                values[index] = imatrix::from_bf16(raw);
                EXPECT_THROW(std::invalid_argument, t.add(values, backend));
                CHECK(imatrix::encode(stats) == before);
            }
        }
    }

    constexpr float large[] = {std::numeric_limits<float>::max(),
                               std::numeric_limits<float>::denorm_min(), -1};
    imatrix::Collector full;
    auto& t = full.add_tensor("full", 3, {imatrix::Summation::exact, true, true});
    t.add(large);
    imatrix::Tensor one = t;
    for (int i = 0; i < 53; ++i) t.merge(t);
    CHECK(t.n_tokens() == imatrix::Tensor::max_tokens);
    for (std::size_t j = 0; j < 3; ++j) {
        CHECK(t.importance(j) == one.sum_sq()[j]);
        CHECK(t.variance(j) == 0);
    }
    const auto before = imatrix::encode(full);
    CHECK(imatrix::encode(imatrix::decode(before)) == before);
    EXPECT_THROW(std::overflow_error, t.add(good));
    EXPECT_THROW(std::overflow_error, t.merge(one));
    EXPECT_THROW(std::overflow_error, t.merge(t));
    CHECK(imatrix::encode(full) == before);
}

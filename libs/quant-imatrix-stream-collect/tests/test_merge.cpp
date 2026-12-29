#include "test.hpp"

#include <random>

int main() {
    constexpr std::size_t width = 13;
    constexpr std::size_t rows = 379;
    std::vector<float> values(width * rows);
    std::mt19937 rng(43);
    for (float& x : values) {
        const auto bits = static_cast<std::uint32_t>(rng() & 0x807fffffu)
                        | (static_cast<std::uint32_t>(rng() % 200 + 20) << 23);
        x = std::bit_cast<float>(bits);
    }
    imatrix::Collector whole;
    const imatrix::Options opts{imatrix::Summation::exact, false, true};
    whole.add_tensor("proj", width, opts).add(values);
    std::vector<imatrix::Collector> shards;
    std::size_t cursor = 0;
    for (std::size_t count : {1, 0, 13, 54, 201, 96, 14}) {
        imatrix::Collector part;
        part.add_tensor("proj", width, opts).add(
            std::span(values).subspan(cursor, width * count), imatrix::Backend::scalar);
        shards.push_back(imatrix::decode(imatrix::encode(part)));
        cursor += count * width;
    }
    CHECK(cursor == values.size());
    const auto target = imatrix::encode(whole);
    for (int k = 0; k < 10; ++k) {
        std::shuffle(shards.begin(), shards.end(), rng);
        imatrix::Collector total;
        for (auto& shard : shards) total.merge(shard);
        CHECK(imatrix::encode(total) == target);
    }
    auto tree = shards;
    while (tree.size() > 1) {
        tree[tree.size() / 2 - 1].merge(tree.back());
        tree.pop_back();
    }
    CHECK(imatrix::encode(tree.front()) == target);

    constexpr float observations[] = {2, 7, 5, 7, -9, 7, 1, 7, 6, 7, 4, 7};
    for (auto mode : {imatrix::Summation::fp64, imatrix::Summation::exact}) {
        const imatrix::Options all{mode, true, true};
        imatrix::Tensor a(2, all), b(2, all), total(2, all), empty(2, all);
        a.add(std::span(observations).first(4));
        b.add(std::span(observations).subspan(4));
        total.add(observations);
        auto combined = imatrix::merge(a, b);
        combined.merge(empty);
        empty.merge(combined);
        for (const auto* t : {&combined, &empty}) {
            CHECK(t->n_tokens() == total.n_tokens());
            CHECK(test::same(t->sum_sq(), total.sum_sq()));
            CHECK(test::same(t->max_abs(), total.max_abs()));
            for (int j = 0; j < 2; ++j) {
                CHECK(test::close(t->mean()[j], total.mean()[j]));
                CHECK(test::close(t->variance(j), total.variance(j)));
            }
        }
        combined.merge(combined);
        CHECK(combined.n_tokens() == 12);
        CHECK(combined.sum_sq()[0] == 2 * total.sum_sq()[0]);
        CHECK(test::close(combined.variance(0), total.variance(0)));
    }

    imatrix::Collector a, b;
    a.add_tensor("a", 2).add(observations);
    a.add_tensor("z", 2);
    b.add_tensor("a", 2).add(observations);
    b.add_tensor("b", 3).add(observations);
    auto both = imatrix::merge(a, b);
    CHECK(both.tensors().size() == 3);
    CHECK(both.at("a").n_tokens() == 12 && both.at("b").n_tokens() == 4);
    const auto before = imatrix::encode(a);
    b.add_tensor("z", 3);
    EXPECT_THROW(std::invalid_argument, a.merge(b));
    CHECK(imatrix::encode(a) == before);
    EXPECT_THROW(std::invalid_argument, a.at("a").merge(imatrix::Tensor(2, {imatrix::Summation::fp64})));
    EXPECT_THROW(std::invalid_argument, a.at("a").merge(imatrix::Tensor(2, {imatrix::Summation::exact, true})));
    a.merge(a);
    CHECK(a.at("a").n_tokens() == 12);
}

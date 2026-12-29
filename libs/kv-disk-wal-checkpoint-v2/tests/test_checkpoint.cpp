#include "support.hpp"

#include <random>

using namespace test;

static void compare_model() {
    MemoryStorage io;
    const auto opt = options(7, 18);
    Store store(io, opt);
    std::array<std::vector<unsigned>, 9> model;
    std::mt19937 rng(1024);
    Bytes out(alignment);
    for (unsigned trial = 0; trial < 600; ++trial) {
        std::array<unsigned, 12> refs{};
        unsigned total = 0;
        for (const auto& s : model)
            for (unsigned x : s) {
                ++refs[x];
                ++total;
            }
        auto key = rng() % model.size();
        std::vector<unsigned> next(rng() % 6);
        Bytes input;
        auto pinned = refs;
        for (auto& value : next) {
            value = rng() % refs.size();
            ++pinned[value];
            input.insert(input.end(), alignment, static_cast<std::byte>(value));
        }
        const bool fits = total - model[key].size() + next.size() <= opt.max_links &&
            std::count_if(pinned.begin(), pinned.end(), [](auto n) { return n != 0; }) <= 7;
        CHECK(store.checkpoint(key, input) == fits);
        if (fits) {
            for (auto x : model[key]) { --refs[x]; --total; }
            for (auto x : next) { ++refs[x]; ++total; }
            model[key] = next;
        }
        if (trial % 31 == 0) store.compact();
        if (trial % 11 == 0) store.recover();
        auto stats = store.stats();
        CHECK(stats.links == total);
        CHECK(stats.resident - stats.unreferenced ==
              std::count_if(refs.begin(), refs.end(), [](auto n) { return n != 0; }));
        for (std::size_t i = 0; i < model.size(); ++i) {
            CHECK(store.page_count(i) == model[i].size());
            std::uint32_t j = 0;
            for (auto x : model[i]) {
                CHECK(store.references(i, j) == refs[x]);
                CHECK(store.read(i, j++, out));
                CHECK(std::all_of(out.begin(), out.end(),
                                  [x](std::byte b) { return b == static_cast<std::byte>(x); }));
            }
        }
    }
}

int main() {
    MemoryStorage io;
    Store store(io, options(8));
    CHECK(store.checkpoint(0, pages({1, 2, 3, 1})));
    CHECK(store.checkpoint(UINT64_MAX, pages({1, 2, 4})));
    CHECK(store.stats().resident == 4 && store.stats().links == 7);
    CHECK(store.references(0, 0) == 3 && store.references(UINT64_MAX, 1) == 2);
    CHECK(io.size(File::slab) == 5 * alignment);
    CHECK(store.checkpoint(0, pages({2, 4, 4})));
    store.recover();
    expect(store, 0, {2, 4, 4});
    expect(store, UINT64_MAX, {1, 2, 4});
    CHECK(store.references(0, 2) == 3);
    CHECK(store.erase(UINT64_MAX));
    CHECK(!store.erase(UINT64_MAX));
    CHECK(store.references(UINT64_MAX, 0) == 0);
    CHECK(store.stats().unreferenced == 2);
    store.compact();
    store.recover();
    expect(store, 0, {2, 4, 4});
    CHECK(store.checkpoint(0, {}));
    CHECK(store.stats().unreferenced == 4);
    compare_model();
}

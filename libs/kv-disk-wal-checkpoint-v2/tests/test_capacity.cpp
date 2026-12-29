#include "support.hpp"

using namespace test;

namespace {
class Bounded final : public MemoryStorage {
public:
    std::uint64_t limit = 0;
    unsigned replacements = 0;

    void resize(File file, std::uint64_t bytes) override {
        MemoryStorage::resize(file, bytes);
        std::uint64_t used = 0;
        for (auto f : {File::slab, File::wal, File::staging})
            used += (size(f) + alignment - 1) / alignment * alignment;
        CHECK(used <= limit);
    }

    void replace_wal() override {
        MemoryStorage::replace_wal();
        ++replacements;
    }
};
}

int main() {
    Bounded io;
    auto opt = options(3, 5);
    io.limit = opt.disk_bytes;
    Store store(io, opt);
    CHECK(store.stats().capacity == 3);
    CHECK(opt.disk_bytes == 6 * alignment);
    CHECK(store.checkpoint(1, pages({1, 2, 3})));
    CHECK(!store.checkpoint(1, pages({4})));
    expect(store, 1, {1, 2, 3});
    CHECK(store.erase(1));
    CHECK(store.checkpoint(2, pages({1})));
    CHECK(store.erase(2));
    store.compact();
    store.recover();
    // Reuse 2 later in this batch. Of the remaining idle pages 3 is oldest.
    const auto before = store.stats().wal_bytes / frame_size;
    CHECK(store.checkpoint(3, pages({4, 2})));
    auto victim = frame(io.image(File::wal), static_cast<std::size_t>(before));
    CHECK(victim.op == Op::EvictPage && victim.index == 2);
    CHECK(store.checkpoint(4, pages({1, 1, 1})));
    const auto stable = io.image(File::wal);
    CHECK(!store.checkpoint(5, pages({2})));
    CHECK(!store.checkpoint(4, pages({1, 2, 1, 2})));
    CHECK(!store.checkpoint(4, pages({1, 1, 1, 1, 1, 1})));
    CHECK(io.image(File::wal) == stable);
    CHECK(store.erase(4));
    for (unsigned n = 0; n < 200; ++n) {
        CHECK(store.checkpoint(5, pages({10 + n})));
        CHECK(store.erase(5));
        CHECK(store.stats().wal_bytes <= store.stats().wal_limit);
        if (n % 10 == 0) store.recover();
        expect(store, 3, {4, 2});
    }
    CHECK(io.replacements > 10);

    MemoryStorage wide;
    Store many(wide, options(131, 140));
    Bytes batch;
    for (unsigned i = 0; i < 131; ++i)
        batch.insert(batch.end(), alignment, static_cast<std::byte>(i));
    CHECK(many.checkpoint(1, batch));
    many.recover();
    CHECK(many.stats().resident == 131);
    CHECK(!many.checkpoint(2, pages({140})));
    CHECK(many.erase(1));
    CHECK(many.checkpoint(2, pages({140})));
    expect(many, 2, {140});

    for (auto bad : {options(0), options(1, 0), options(2, 1, 0), options(2, 1, 8191),
                     options(2, 1, 257 * 1024), Options{alignment, 1, UINT64_MAX}}) {
        MemoryStorage disk;
        throws<std::invalid_argument>([&] { Store rejected(disk, bad); });
        CHECK(disk.size(File::slab) == 0);
    }
    auto tight = options(2, 1, 256 * 1024);
    --tight.disk_bytes;
    MemoryStorage disk;
    Store single(disk, tight);
    CHECK(single.stats().capacity == 1);
    CHECK(single.checkpoint(7, pages({10}, tight.page_bytes)));
    expect(single, 7, {10}, tight.page_bytes);
    throws<std::invalid_argument>([&] { (void)single.checkpoint(7, pages({1})); });
    throws<std::invalid_argument>([&] { (void)single.read(7, 0, {}); });
    throws<std::length_error>([&] { disk.write(File::wal, UINT64_MAX, pages({1})); });
    throws<std::runtime_error>([&] { disk.read(File::wal, UINT64_MAX, {}); });
}

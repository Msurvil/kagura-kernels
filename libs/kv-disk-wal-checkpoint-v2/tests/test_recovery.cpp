#include "support.hpp"

using namespace test;

static void all_tail_offsets() {
    const auto opt = options(6);
    MemoryStorage complete;
    {
        Store store(complete, opt);
        CHECK(store.checkpoint(1, pages({1, 2}))); // Frames 1..5
        CHECK(store.checkpoint(2, pages({1, 3}))); // Frames 6..9
        CHECK(store.checkpoint(1, pages({3})));    // Frames 10..11
        CHECK(store.erase(2));                    // Frame 12
    }
    const auto size = complete.size(File::wal);
    CHECK(size == 12 * frame_size);
    for (std::size_t cut = 0; cut <= size; ++cut) {
        for (bool flip : {false, true}) {
            auto disk = complete;
            auto& wal = disk.image(File::wal);
            if (flip && cut < size) wal[cut] ^= std::byte{0x80};
            else wal.resize(cut);
            const auto n = cut / frame_size;
            const unsigned good = n >= 12 ? 12 : n >= 11 ? 11 : n >= 9 ? 9 : n >= 5 ? 5 : 0;
            Store store(disk, opt);
            CHECK(wal.size() == good * frame_size);
            CHECK(store.stats().last_lsn == good);
            if (good >= 11) expect(store, 1, {3});
            else if (good >= 5) expect(store, 1, {1, 2});
            else expect(store, 1, {});
            if (good >= 9 && good < 12) expect(store, 2, {1, 3});
            else expect(store, 2, {});
            CHECK(store.stats().resident == (good >= 9 ? 3U : good >= 5 ? 2U : 0U));
            CHECK(store.checkpoint(9, pages({8, 8})));
            store.recover();
            expect(store, 9, {8, 8});
            CHECK(store.references(9, 0) == 2);
        }
    }
}

static void invalid_records() {
    MemoryStorage disk;
    Store store(disk, options(4, 2));
    CHECK(store.checkpoint(1, pages({7})));
    const auto valid = disk.image(File::wal);
    auto bad = [&](std::initializer_list<Frame> records) {
        for (auto f : records) append(disk.image(File::wal), f);
        store.recover();
        expect(store, 1, {7});
        CHECK(disk.image(File::wal) == valid);
    };
    bad({{Op::CommitCheckpoint, 3, 1, 0}});
    bad({{Op::CommitCheckpoint, 5, 1, 0}});
    bad({{Op::AllocPage, 4, 0, 4}});
    bad({{Op::AllocPage, 4, 0, 0}});
    bad({{Op::AllocPage, 4, 0, 1}, {Op::AllocPage, 5, 0, 1}});
    bad({{Op::LinkPrefix, 4, 9, 1}, {Op::CommitCheckpoint, 5, 9, 1}});
    bad({{Op::LinkPrefix, 4, 9, 0}, {Op::CommitCheckpoint, 5, 8, 1}});
    bad({{Op::LinkPrefix, 4, 9, 0}, {Op::CommitCheckpoint, 5, 9, 2}});
    bad({{Op::LinkPrefix, 4, 9, 0}, {Op::LinkPrefix, 5, 9, 0}, {Op::CommitCheckpoint, 6, 9, 2}});
    bad({{Op::EvictPage, 4, frame(valid, 0).value, 0}});
    bad({{Op::EvictPage, 4, 0, UINT32_MAX}});
}

static void data_integrity() {
    MemoryStorage io;
    Store store(io, options(5));
    CHECK(store.checkpoint(1, pages({1, 2})));
    CHECK(store.checkpoint(2, pages({2, 3})));
    CHECK(store.checkpoint(3, pages({3})));
    io.image(File::slab)[2 * alignment + 33] ^= std::byte{1};
    Bytes buffer(alignment);
    throws<std::runtime_error>([&] { (void)store.read(2, 0, buffer); });
    store.recover();
    store.recover();
    CHECK(store.stats().resident == 2 && store.stats().unreferenced == 1);
    expect(store, 1, {});
    expect(store, 2, {});
    expect(store, 3, {3});
    CHECK(store.checkpoint(1, pages({7})));
    CHECK(io.size(File::slab) == 4 * alignment);
    io.resize(File::slab, 4 * alignment - 1);
    store.recover();
    expect(store, 1, {7});
    expect(store, 3, {});
    io.image(File::slab)[6] ^= std::byte{1};
    throws<std::runtime_error>([&] { store.recover(); });
}

static void verify_hash_hits() {
    MemoryStorage io;
    Store store(io, options(2));
    CHECK(store.checkpoint(1, pages({8})));
    // The cached fingerprint still matches 8, while the bytes differ.
    io.image(File::slab).back() ^= std::byte{1};
    CHECK(store.checkpoint(2, pages({8})));
    CHECK(store.stats().resident == 2);
    CHECK(store.references(2, 0) == 1);
    store.recover();
    expect(store, 1, {});
    expect(store, 2, {8});
    CHECK(store.checkpoint(3, pages({8})));
    CHECK(store.references(2, 0) == 2);
}

static void snapshot_offsets() {
    MemoryStorage io;
    Store store(io, options(3));
    CHECK(store.checkpoint(0, pages({4, 5})));
    CHECK(store.checkpoint(1, pages({5})));
    store.compact();
    const auto log = io.image(File::wal);
    CHECK(log.size() == 8 * frame_size);
    for (std::size_t cut = 0; cut <= log.size(); ++cut) {
        io.image(File::wal).assign(log.begin(), log.begin() + static_cast<std::ptrdiff_t>(cut));
        store.recover();
        if (cut >= 6 * frame_size) expect(store, 0, {4, 5});
        else expect(store, 0, {});
        if (cut == log.size()) expect(store, 1, {5});
        else expect(store, 1, {});
        CHECK(store.stats().resident == (cut >= 3 * frame_size ? 2U : 0U));
    }
}

static void reused_slot() {
    MemoryStorage io;
    Store store(io, options(1, 3));
    CHECK(store.checkpoint(9, pages({1})));
    CHECK(store.erase(9));
    CHECK(store.checkpoint(10, pages({2})));
    auto& wal = io.image(File::wal);
    CHECK(frame(wal, 4).op == Op::EvictPage);
    const auto saved = wal;
    for (std::size_t cut = 0; cut <= saved.size(); ++cut) {
        wal.assign(saved.begin(), saved.begin() + static_cast<std::ptrdiff_t>(cut));
        store.recover();
        // Even truncation into previously synced history cannot expose stale data.
        expect(store, 9, {});
        if (cut == saved.size()) expect(store, 10, {2});
        else expect(store, 10, {});
    }
}

int main() {
    all_tail_offsets();
    invalid_records();
    data_integrity();
    verify_hash_hits();
    snapshot_offsets();
    reused_slot();
}

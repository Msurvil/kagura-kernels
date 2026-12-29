#include "support.hpp"

using namespace test;

namespace {
struct PowerCut {};

class Device final : public MemoryStorage {
    void step() {
        if (++events == stop) throw PowerCut{};
    }

public:
    MemoryStorage stable;
    unsigned events = 0, stop = 0;
    bool tear = false;

    void write(File file, std::uint64_t offset, std::span<const std::byte> bytes) override {
        if (file == File::slab && offset >= alignment) {
            // This workload allocates exactly one page per checkpoint.
            const auto& wal = stable.image(File::wal);
            auto intent = frame(wal, wal.size() / frame_size - 1);
            CHECK(intent.op == Op::AllocPage);
            CHECK(offset == alignment * (1 + intent.index));
        }
        if (tear && events + 1 == stop) {
            // Only a prefix of this write reaches persistent storage.
            stable.write(file, offset, bytes.first(bytes.size() / 2));
            throw PowerCut{};
        }
        MemoryStorage::write(file, offset, bytes);
        step();
    }
    void resize(File file, std::uint64_t bytes) override {
        MemoryStorage::resize(file, bytes);
        step();
    }
    void sync(File file) override {
        stable.image(file) = image(file);
        step();
    }
    void replace_wal() override {
        CHECK(stable.image(File::staging) == image(File::staging));
        stable.replace_wal();
        MemoryStorage::replace_wal();
        step();
    }
};
}

static void cut_each_event(bool compact, bool tear) {
    const auto opt = options(3, 6);
    for (unsigned stop = 1; stop < 64; ++stop) {
        Device io;
        Store store(io, opt);
        CHECK(store.checkpoint(1, pages({1})));
        CHECK(store.checkpoint(2, pages({2})));
        CHECK(store.checkpoint(3, pages({3})));
        CHECK(store.erase(3));
        io.events = 0;
        io.stop = stop;
        io.tear = tear;
        bool success = false;
        try {
            if (compact) store.compact();
            else CHECK(store.checkpoint(1, pages({4, 2})));
            success = true;
        } catch (PowerCut&) {
            throws<std::logic_error>([&] { (void)store.stats(); });
        }
        Store recovered(io.stable, opt);
        expect(recovered, 2, {2});
        expect(recovered, 3, {});
        if (compact || recovered.page_count(1) == 1) {
            expect(recovered, 1, {1});
            CHECK(!success || compact);
        } else {
            expect(recovered, 1, {4, 2});
            CHECK(recovered.references(2, 0) == 2);
        }
        CHECK(io.stable.size(File::staging) == 0);
        if (success) return;
    }
    CHECK(false);
}

int main() {
    for (bool compact : {false, true})
        for (bool tear : {false, true}) cut_each_event(compact, tear);

    MemoryStorage io;
    Store store(io, options(2, 2200));
    CHECK(store.checkpoint(1, pages({8})));
    const Bytes batch(2100 * alignment, std::byte{1});
    CHECK(store.checkpoint(2, batch));
    const auto last = store.stats().last_lsn;
    store.compact();
    CHECK(frame(io.image(File::wal), 0).lsn == last + 1);
    store.recover();
    CHECK(store.references(2, 2099) == 2100);
    io.resize(File::wal, io.size(File::wal) - 1);
    store.recover();
    expect(store, 1, {8});
    expect(store, 2, {});
    CHECK(store.stats().unreferenced == 1);
}

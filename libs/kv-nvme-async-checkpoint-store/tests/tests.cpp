#include <kv/store.hpp>
#include "hash.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string_view>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
namespace fs = std::filesystem;
using namespace kv;
using namespace std::chrono;
constexpr auto sector = page_size;
constexpr auto MiB = 1ULL << 20;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + " failed: " #condition); } while (false)

template<class Error, class F>
void expect(F action) {
    try { action(); } catch (const Error&) { return; }
    throw std::runtime_error("expected exception was not raised");
}

struct Sandbox {
    fs::path dir;
    explicit Sandbox(std::string_view test)
        : dir("kv-test-" + std::string(test) + "-" +
              std::to_string(steady_clock::now().time_since_epoch().count())) {
        CHECK(fs::create_directory(dir));
    }
    ~Sandbox() {
        std::error_code error;
        fs::remove_all(dir, error);
    }
    fs::path wal() const { return dir / "index.wal"; }
    fs::path data() const { return dir / "blocks.bin"; }
    auto open(Options opts = {}) const { return Store::open_and_recover(dir, opts); }
};

Bytes pages(std::size_t count, std::uint64_t seed) {
    Bytes result(count * sector);
    std::mt19937_64 generator(seed);
    for (std::size_t i = 0; i < result.size(); i += 8) {
        const std::uint64_t value = generator();
        std::memcpy(result.data() + i, &value, 8);
    }
    return result;
}

void flip(const fs::path& path, std::uint64_t offset) {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.seekg(static_cast<std::streamoff>(offset));
    char byte;
    file.read(&byte, 1);
    byte ^= 1;
    file.seekp(static_cast<std::streamoff>(offset));
    file.write(&byte, 1);
    file.close();
}

void fingerprints(const Sandbox&) {
    std::array<std::byte, sector> page{};
    auto check = [&](std::uint64_t low, std::uint64_t high) {
        const auto id = detail::fingerprint(page);
        CHECK(id.low == low && id.high == high);
    };
    check(0x93d76fe148c689baULL, 0x3ee8dc4f9e7ee495ULL);
    CHECK(detail::crc32c(page) == 0x98f94189U);
    for (std::size_t i = 0; i < sector; ++i) page[i] = std::byte(i & 255);
    check(0xeb4b7c3707879151ULL, 0x03916578969f7a66ULL);
    page.fill(std::byte{255});
    check(0x074cfac273851dd6ULL, 0x5d26b21d7e0140bdULL);
    for (std::size_t i = 0; i < sector; ++i) page[i] = std::byte((i * 73 + i / 7) & 255);
    check(0x17c150cf2cb58797ULL, 0x2125b6b670367f13ULL);
    constexpr std::string_view sample = "123456789";
    CHECK(detail::crc32c(std::as_bytes(std::span(sample))) == 0xe3069283U);
    CHECK(detail::crc32c({}) == 0);
}

void round_trip(const Sandbox& box) {
    auto store = box.open();
    const auto big = pages(1536, 11);
    auto partial = pages(780, 23);
    partial.resize(partial.size() - 109);
    const std::string key("kv\0prefix", 9);
    store->put("big", big).get();
    store->put(key, partial).get();
    store->put("", {}).get();
    CHECK(store->get("big").get() == big);
    store.reset();
    store = box.open();
    CHECK(store->get(key).get() == partial);
    CHECK(store->get("").get().empty());
    CHECK(store->get("big").get() == big);
    CHECK(store->stats().get().logical_bytes == big.size() + partial.size());
    expect<std::out_of_range>([&] { store->get("missing").get(); });
    store->put(key, Bytes(1, std::byte{1})).get();
    CHECK(store->get(key).get() == Bytes(1, std::byte{1}));
}

void async_ordering(const Sandbox& box) {
    auto store = box.open({32 * MiB, false});
    const auto first = pages(32, 4), second = pages(32, 5);
    auto write = store->put("x", first);
    auto read = store->get("x");
    auto update = store->put("x", second);
    auto final = store->get("x");
    store.reset();
    write.get();
    update.get();
    CHECK(read.get() == first);
    CHECK(final.get() == second);

    store = box.open();
    CHECK(store->get("x").get() == second);
    std::vector<std::future<void>> producers;
    for (int i = 0; i < 4; ++i) {
        producers.push_back(std::async(std::launch::async, [&, i] {
            for (int j = 0; j < 5; ++j) {
                auto data = pages(5, 10*i + j);
                auto key = std::to_string(i);
                auto put = store->put(key, data);
                auto get = store->get(key);
                put.get();
                CHECK(get.get() == data);
            }
        }));
    }
    for (auto& producer : producers) producer.get();
    CHECK(store->stats().get().checkpoints == 5);
}

void dedup_refcounts(const Sandbox& box) {
    auto store = box.open();
    const auto a = pages(1000, 1);
    auto b = pages(1000, 2);
    std::copy_n(a.begin(), 800 * sector, b.begin());
    store->put("a", a).get();
    store->put("b", b).get();
    auto stats = store->stats().get();
    CHECK(stats.unique_pages == 1200 && stats.references == 2000);
    CHECK(stats.data_file_bytes == 1200 * sector);
    store.reset();
    CHECK(fs::file_size(box.data()) == 1200 * sector);
    store = box.open();
    store->erase("a").get();
    CHECK(store->stats().get().unique_pages == 1000);
    store->put("c", pages(200, 3)).get();
    CHECK(store->stats().get().data_file_bytes == 1200 * sector);
    CHECK(store->get("b").get() == b);
    store->put("zeros", Bytes(17 * sector)).get();
    store->put("partial", Bytes(7)).get();
    store.reset();
    store = box.open();
    stats = store->stats().get();
    CHECK(stats.unique_pages == 1201 && stats.references == 1218);
    store->erase("zeros").get();
    CHECK(store->stats().get().unique_pages == 1201);
    CHECK(store->get("partial").get() == Bytes(7));
    store->erase("partial").get();
    CHECK(store->stats().get().unique_pages == 1200);
}

void torn_wal(const Sandbox& box) {
    const auto before = pages(320, 10), other = pages(13, 20);
    auto store = box.open();
    store->put("value", before).get();
    store->put("other", other).get();
    for (int mode = 0; mode < 5; ++mode) {
        const auto good = store->stats().get().wal_bytes;
        store->put("value", pages(340, 30 + mode)).get();
        const auto end = store->stats().get().wal_bytes;
        CHECK(end >= good + 2 * sector);
        store.reset();
        if (mode == 0) fs::resize_file(box.wal(), good + 1);
        if (mode == 1) fs::resize_file(box.wal(), good + sector);
        if (mode == 2) fs::resize_file(box.wal(), end - 1);
        if (mode == 3) flip(box.wal(), good + 72); // full length, bad CRC
        if (mode == 4) flip(box.wal(), good + 8); // torn frame length
        store = box.open();
        const auto stats = store->stats().get();
        CHECK(stats.wal_bytes == good);
        CHECK(stats.data_file_bytes == before.size() + other.size());
        CHECK(store->get("value").get() == before);
        CHECK(store->get("other").get() == other);
    }
    store->put("after", pages(3, 1)).get();
    store.reset();
    CHECK(box.open()->get("after").get() == pages(3, 1));
}

void orphan_blocks(const Sandbox& box) {
    auto store = box.open();
    auto original = pages(18, 26);
    store->put("stable", original).get();
    store.reset();
    fs::resize_file(box.data(), original.size() + 37*sector + 127);
    fs::copy_file(box.wal(), box.dir / "index.next");
    store = box.open();
    CHECK(store->stats().get().data_file_bytes == original.size());
    CHECK(!fs::exists(box.dir / "index.next"));
    CHECK(store->get("stable").get() == original);
    store->erase("stable").get();
    store.reset();
    store = box.open();
    CHECK(store->stats().get().data_file_bytes == 0);
    CHECK(store->stats().get().checkpoints == 0);
    store.reset();
    fs::resize_file(box.data(), 3*sector);
    fs::resize_file(box.wal(), 0);
    CHECK(box.open()->stats().get().data_file_bytes == 0);
}

void payload_bitflip(const Sandbox& box) {
    auto store = box.open();
    auto bad = pages(800, 200), good = pages(600, 400);
    store->put("a", bad).get();
    store->put("alias", bad).get();
    store->put("safe", good).get();
    store.reset();
    flip(box.data(), 19 * sector + 911);
    store = box.open();
    for (auto key : {"a", "alias"}) expect<Corruption>([&] { store->get(key).get(); });
    CHECK(store->get("safe").get() == good);
    store->erase("a").get();
    store->erase("alias").get();
    store->put("a", bad).get();
    CHECK(store->get("a").get() == bad);
    CHECK(store->get("safe").get() == good);
}

constexpr Options small{9 * sector, true}; // six data slots, two for staging
void check_budget(Store& store) {
    const auto s = store.stats().get();
    CHECK(s.data_capacity_bytes == 6 * sector);
    CHECK(s.unique_pages * sector + s.staging_bytes <= s.data_capacity_bytes);
    CHECK(s.data_file_bytes + s.wal_bytes <= small.max_disk_bytes);
}
void lru_budget(const Sandbox& box) {
    auto store = box.open(small);
    auto a = pages(2, 1), b = pages(2, 2), c = pages(2, 3);
    store->put("a", a).get();
    store->put("b", b).get();
    CHECK(store->get("a").get() == a);
    store.reset();
    store = box.open(small);
    store->put("c", c).get();
    expect<std::out_of_range>([&] { store->get("b").get(); });
    CHECK(store->get("a").get() == a);
    CHECK(store->get("c").get() == c);
    check_budget(*store);
    // Reuse the first page of the LRU victim. Only its second page goes free.
    auto shared = pages(2, 4);
    std::copy_n(a.begin(), sector, shared.begin());
    store->put("shared", shared).get();
    expect<std::out_of_range>([&] { store->get("a").get(); });
    CHECK(store->get("shared").get() == shared);
    CHECK(store->get("c").get() == c);
    for (int i = 0; i < 32; ++i) {
        store->put(std::to_string(i), pages(2, 100 + i)).get();
        check_budget(*store);
    }
    store.reset();
    CHECK(fs::file_size(box.data()) + fs::file_size(box.wal()) <= small.max_disk_bytes);
}

void pins_atomicity(const Sandbox& box) {
    auto store = box.open(small);
    store->put("a", pages(2, 1), true).get();
    store->put("b", pages(2, 2)).get();
    store->pin("b").get();
    store.reset();
    store = box.open(small);
    const auto before = store->stats().get();
    expect<BudgetExceeded>([&] { store->put("c", pages(2, 3)).get(); });
    expect<BudgetExceeded>([&] { store->put("a", pages(7, 4)).get(); });
    expect<BudgetExceeded>([&] { store->put(std::string(sector, 'x'), {}).get(); });
    CHECK(store->stats().get().wal_bytes == before.wal_bytes);
    CHECK(store->stats().get().data_file_bytes == before.data_file_bytes);
    store->pin("b", false).get();
    store->put("c", pages(2, 3)).get();
    expect<std::out_of_range>([&] { store->get("b").get(); });
    CHECK(store->get("a").get() == pages(2, 1));
    CHECK(store->get("c").get() == pages(2, 3));
    check_budget(*store);
}

void wal_rotation(const Sandbox& box) {
    auto store = box.open(small);
    for (int i = 0; i < 12; ++i) {
        store->put("k", pages(2, i)).get();
        CHECK(store->stats().get().wal_bytes <= 2 * sector);
        check_budget(*store);
    }
    store.reset();
    CHECK(!fs::exists(box.dir / "index.next"));
    CHECK(fs::file_size(box.wal()) == 2 * sector);
    fs::resize_file(box.wal(), sector + 90);
    store = box.open(small);
    CHECK(store->get("k").get() == pages(2, 10));
    store->put("next", pages(2, 12)).get();
    CHECK(store->get("k").get() == pages(2, 10));
    store.reset();
    store = box.open();
    // Even with a large budget, tiny records must not build up indefinitely.
    for (int i = 0; i < 260; ++i) store->pin("next", i % 2 == 0).get();
    CHECK(store->stats().get().wal_bytes < 10 * sector);
    store.reset();
    CHECK(box.open()->get("next").get() == pages(2, 12));
}

void interrupted_eviction(const Sandbox& box) {
    auto store = box.open(small);
    store->put("a", pages(2, 1)).get();
    store->put("b", pages(2, 2)).get();
    store->put("c", pages(2, 3)).get(); // evicts a
    store.reset();
    fs::resize_file(box.wal(), sector + 512);
    store = box.open(small);
    CHECK(store->get("a").get() == pages(2, 1));
    CHECK(store->get("b").get() == pages(2, 2));
    expect<std::out_of_range>([&] { store->get("c").get(); });
    store->put("c", pages(2, 3)).get();
    store->put("d", pages(2, 4)).get(); // reuses a's slots and evicts b
    store.reset();
    flip(box.wal(), sector + 300);
    store = box.open(small);
    CHECK(store->get("b").get() == pages(2, 2));
    CHECK(store->get("c").get() == pages(2, 3));
    expect<std::out_of_range>([&] { store->get("d").get(); });
    store->put("e", pages(2, 5)).get();
    CHECK(store->get("e").get() == pages(2, 5));
    check_budget(*store);
}

#ifndef _WIN32
void interrupted_process(const Sandbox& box) {
    // Let the kernel short-write the WAL at a real file-size limit. The alias
    // needs no new data slots, so the failure occurs during the commit append.
    const auto child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        try {
            auto store = box.open();
            store->put("durable", pages(1, 1)).get();
            struct rlimit limit{sector + 512, sector + 512};
            if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR || setrlimit(RLIMIT_FSIZE, &limit))
                _exit(2);
            expect<std::system_error>([&] { store->put("alias", pages(1, 1)).get(); });
            expect<std::runtime_error>([&] { store->stats().get(); });
            _exit(0); // no destructors or cleanup
        } catch (...) { _exit(3); }
    }
    int status{};
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(fs::file_size(box.wal()) == sector + 512);
    auto store = box.open();
    CHECK(store->stats().get().wal_bytes == sector);
    CHECK(store->get("durable").get() == pages(1, 1));
    expect<std::out_of_range>([&] { store->get("alias").get(); });
    store->put("after", pages(2, 4)).get();
    CHECK(store->get("after").get() == pages(2, 4));
}
#endif

void warm_start(const Sandbox& box) {
    auto store = box.open();
    for (int i = 0; i < 8; ++i) store->put(std::to_string(i), pages(1024, i)).get();
    store.reset();
    const auto start = steady_clock::now();
    store = box.open();
    const auto ms = duration<double, std::milli>(steady_clock::now() - start).count();
    std::cout << "32 MiB, 8192 pages, recovery " << ms << " ms\n";
    CHECK(ms < 1000);
    const auto stats = store->stats().get();
    CHECK(stats.unique_pages == 8192 && stats.checkpoints == 8);
    CHECK(store->get("2").get() == pages(1024, 2));
}

void exclusive_open(const Sandbox& box) {
    auto store = box.open();
    expect<std::system_error>([&] { box.open(); });
    store->put("survives", pages(3, 9)).get();
    store.reset();
    expect<BudgetExceeded>([&] { box.open({5*sector}); });
    CHECK(box.open()->get("survives").get() == pages(3, 9));
}

void malformed_index(const Sandbox& box) {
    auto store = box.open();
    store->put("key", pages(1, 4)).get();
    store.reset();
    fs::resize_file(box.data(), sector-1);
    expect<Corruption>([&] { box.open(); });
    fs::resize_file(box.data(), sector);
    // Even a well-framed record must have matching slot counts and references.
    std::array<std::byte, sector> record{};
    std::ifstream input(box.wal(), std::ios::binary);
    CHECK(input.read(reinterpret_cast<char*>(record.data()), sector));
    input.close();
    record[56] = std::byte{2};
    std::fill_n(record.begin() + 28, 4, std::byte{});
    auto crc = detail::crc32c(record);
    for (int i = 0; i < 4; ++i) record[28+i] = std::byte((crc >> (8*i)) & 255);
    std::ofstream output(box.wal(), std::ios::binary);
    CHECK(output.write(reinterpret_cast<const char*>(record.data()), sector));
    output.close();
    expect<Corruption>([&] { box.open(); });
    CHECK(fs::file_size(box.wal()) == sector);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view requested = argv[1];
    struct Test { std::string_view name; void (*run)(const Sandbox&); };
    const Test tests[] = {
        {"fingerprints", fingerprints}, {"round_trip", round_trip}, {"async_ordering", async_ordering},
        {"dedup_refcounts", dedup_refcounts}, {"torn_wal", torn_wal}, {"orphan_blocks", orphan_blocks},
        {"payload_bitflip", payload_bitflip}, {"lru_budget", lru_budget}, {"pins_atomicity", pins_atomicity},
        {"wal_rotation", wal_rotation}, {"warm_start", warm_start}, {"exclusive_open", exclusive_open},
        {"malformed_index", malformed_index}, {"interrupted_eviction", interrupted_eviction},
#ifndef _WIN32
        {"interrupted_process", interrupted_process},
#endif
    };
    try {
        for (auto test : tests) {
            if (test.name != requested) continue;
            const Sandbox box(requested);
            test.run(box);
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << requested << " failed: " << e.what() << '\n';
        return 1;
    }
    return 2;
}

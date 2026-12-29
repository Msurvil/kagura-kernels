#include "wal/wal.hpp"
#include "../support/temp_dir.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <ranges>
#include <vector>

namespace {
namespace fs = std::filesystem;
using wal::ErrorCode;
using wal::Record;
using wal::Wal;
using namespace std::string_literals;
using u64 = std::uint64_t;
using u32 = std::uint32_t;
static_assert(std::ranges::input_range<wal::RecordRange>);

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #condition); } while (false)

template<class F>
void expect_error(ErrorCode expected, F call) {
    try {
        call();
    } catch (const wal::Error& error) {
        CHECK(error.code() == expected);
        return;
    }
    throw std::runtime_error("expected a WAL error");
}

std::string load(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    CHECK(in.good());
    return {std::istreambuf_iterator<char>(in), {}};
}

void store(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    CHECK(out.good());
}

std::vector<u64> lsns(const Wal& log, u64 from = 1) {
    std::vector<u64> result;
    log.replay(from, [&](const Record& record) { result.push_back(record.lsn); });
    return result;
}

// Independent bit-at-a-time reference for checking the encoded wire bytes.
u32 checksum(std::string_view bytes) {
    u32 crc = 0xffffffffu;
    for (char byte : bytes) {
        crc ^= static_cast<unsigned char>(byte);
        for (int i = 0; i < 8; ++i) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
        }
    }
    return ~crc;
}

void framing() {
    TempDir dir;
    const auto file = dir.path / "wal_000001.log";
    const std::string binary = "a\0b\xff" "cdefghij"s;
    const std::string big(131077, 'q');
    {
        auto log = Wal::open_and_recover(dir.path);
        CHECK(log.last_lsn() == 0);
        CHECK(lsns(log).empty());
        CHECK(log.append(binary, 0xfedcba98) == 1);
        CHECK(log.append("") == 2);
        // Split a header across a 64 KiB read boundary.
        CHECK(log.append(std::string(65535 - 72 - binary.size(), 'a')) == 3);
        CHECK(log.append(big, 123) == 4);
        CHECK(log.append("", 5) == 5);
        log.sync();
    }
    const auto bytes = load(file);
    const std::string prefix = "WAL1\x0c\0\0\0\x01\0\0\0\0\0\0\0\x98\xba\xdc\xfe"s;
    CHECK(bytes.substr(0, 20) == prefix);
    CHECK(bytes.substr(24, binary.size()) == binary);
    CHECK(checksum("123456789") == 0xe3069283u);
    const auto crc = checksum(prefix + binary);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(static_cast<unsigned char>(bytes[20 + i]) == ((crc >> (8 * i)) & 255));
    }
    auto log = Wal::open_and_recover(dir.path);
    CHECK(log.last_lsn() == 5);
    auto it = log.records(0).begin();
    CHECK(it->lsn == 1 && it->payload == binary && it->flags == 0xfedcba98);
    ++it;
    CHECK(it->lsn == 2 && it->payload.empty() && it->flags == 0);
    ++it;
    CHECK(it->lsn == 3 && it->payload.size() == 65535 - 72 - binary.size());
    ++it;
    CHECK(it->lsn == 4 && it->payload == big && it->flags == 123);
    ++it;
    CHECK(it->lsn == 5 && it->payload.empty() && it->flags == 5);
    ++it;
    CHECK(it == std::default_sentinel);
}

void rotation() {
    TempDir dir;
    expect_error(ErrorCode::InvalidArgument, [&] { (void)Wal::open_and_recover(dir.path, {23}); });
    {
        auto log = Wal::open_and_recover(dir.path, {96});
        for (u32 i = 1; i <= 10; ++i) {
            CHECK(log.append(std::string(8, static_cast<char>(i)), i) == i);
        }
        CHECK(fs::file_size(dir.path / "wal_000001.log") == 96);
        CHECK(fs::file_size(dir.path / "wal_000002.log") == 96);
        CHECK(fs::file_size(dir.path / "wal_000003.log") == 96);
        CHECK(fs::file_size(dir.path / "wal_000004.log") == 32);
        expect_error(ErrorCode::RecordTooLarge, [&] { log.append(std::string(73, 'x')); });
        CHECK(log.last_lsn() == 10);
        const auto snapshot = log.records(6);
        CHECK(log.append("extra") == 11);
        u64 expected = 6;
        for (const auto& record : snapshot) {
            CHECK(record.lsn == expected && record.flags == expected);
            CHECK(record.payload == std::string(8, static_cast<char>(expected)));
            ++expected;
        }
        CHECK(expected == 11);
        log.sync();
    }
    auto log = Wal::open_and_recover(dir.path, {24});
    CHECK(log.last_lsn() == 11);
    CHECK(log.discarded_tail_bytes() == 0);
    CHECK(lsns(log, 12).empty());
    CHECK(lsns(log, 8) == std::vector<u64>({8, 9, 10, 11}));
    CHECK(log.append("") == 12);
    CHECK(fs::file_size(dir.path / "wal_000005.log") == 24);
    CHECK(lsns(log).size() == 12);

    // Reproduce a retained prefix boundary where lexicographic ordering breaks.
    TempDir high;
    {
        auto first = Wal::open_and_recover(high.path, {24});
        first.append("");
        first.sync();
    }
    fs::rename(high.path / "wal_000001.log", high.path / "wal_999999.log");
    {
        auto next = Wal::open_and_recover(high.path, {24});
        CHECK(next.append("") == 2);
        next.sync();
    }
    CHECK(fs::exists(high.path / "wal_1000000.log"));
    CHECK(lsns(Wal::open_and_recover(high.path)) == std::vector<u64>({1, 2}));
}

void checkpoint() {
    TempDir dir;
    {
        auto log = Wal::open_and_recover(dir.path, {50});
        for (int n = 0; n < 7; ++n) {
            log.append("x");
        }
        CHECK(log.truncate_before(2) == 0);
        CHECK(log.truncate_before(3) == 1);
        CHECK(!fs::exists(dir.path / "wal_000001.log"));
        CHECK(log.truncate_before(6) == 1);
        CHECK(!fs::exists(dir.path / "wal_000002.log"));
        CHECK(fs::exists(dir.path / "wal_000003.log"));
        CHECK(lsns(log) == std::vector<u64>({5, 6, 7}));
    }
    // A crash during the very first append to a rotated file.
    fs::resize_file(dir.path / "wal_000004.log", 11);
    {
        auto log = Wal::open_and_recover(dir.path, {50});
        CHECK(log.discarded_tail_bytes() == 11);
        CHECK(log.last_lsn() == 6);
        CHECK(log.truncate_before(100) == 0);
        CHECK(lsns(log) == std::vector<u64>({5, 6}));
    }
    {
        auto log = Wal::open_and_recover(dir.path, {50});
        CHECK(log.append("y") == 7);
        CHECK(log.truncate_before(100) == 1);
        CHECK(log.truncate_before(100) == 0);
    }
    auto log = Wal::open_and_recover(dir.path);
    CHECK(lsns(log) == std::vector<u64>({7}));
    CHECK(log.append("z") == 8);
}

void torn_tail() {
    TempDir dir;
    const auto file = dir.path / "wal_000001.log";
    const std::string last = "torn payload";
    {
        auto log = Wal::open_and_recover(dir.path);
        log.append("first");
        log.append("");
        log.append(last);
        log.sync();
    }
    const auto full = load(file);
    const auto final_size = 24 + last.size();
    const auto prefix = full.substr(0, full.size() - final_size);
    for (std::size_t cut = 1; cut <= final_size; ++cut) {
        store(file, full);
        fs::resize_file(file, full.size() - cut);
        auto log = Wal::open_and_recover(dir.path);
        CHECK(log.discarded_tail_bytes() == final_size - cut);
        CHECK(fs::file_size(file) == prefix.size());
        CHECK(lsns(log) == std::vector<u64>({1, 2}));
        CHECK(log.append("replacement") == 3);
    }
    auto bad_crc = full.substr(prefix.size());
    bad_crc.back() ^= 1;
    for (const auto& suffix : {"?"s, "WAL1"s, std::string(24, '\0'), std::string(65539, 'W'),
                               bad_crc, "WAL1"s + std::string(40, '\xff')}) {
        store(file, prefix + suffix);
        {
            auto log = Wal::open_and_recover(dir.path);
            CHECK(log.last_lsn() == 2);
            CHECK(log.discarded_tail_bytes() == suffix.size());
        }
        CHECK(load(file) == prefix);
        auto log = Wal::open_and_recover(dir.path);
        CHECK(log.discarded_tail_bytes() == 0);
        CHECK(log.append(last) == 3);
    }
    CHECK(load(file) == full);
    store(file, "WAL");
    auto log = Wal::open_and_recover(dir.path);
    CHECK(log.last_lsn() == 0 && log.discarded_tail_bytes() == 3);
    CHECK(log.append("") == 1);
}

void corruption() {
    TempDir dir;
    const auto file = dir.path / "wal_000001.log";
    {
        auto log = Wal::open_and_recover(dir.path);
        log.append("a");
        log.append(std::string(65511, 'm'));
        log.append("z");
        log.sync();
    }
    const auto good = load(file);
    auto reject = [&](const std::string& damaged) {
        store(file, damaged);
        expect_error(ErrorCode::CorruptMidLog, [&] { (void)Wal::open_and_recover(dir.path); });
        CHECK(load(file) == damaged);
    };
    // Include a length claiming bytes beyond EOF and a successor split over reads.
    for (auto index : std::array<std::size_t, 9>{0, 4, 7, 8, 16, 20, 24, 4096, 65534}) {
        auto flipped = good;
        flipped[25 + index] ^= 1;
        reject(flipped);
    }
    auto torn_after_damage = good.substr(0, good.size() - 9); // Only 16 bytes of frame 3 remain.
    torn_after_damage[25 + 7] ^= 1;
    reject(torn_after_damage);
    reject(good.substr(0, 25) + "garbage" + good.substr(25));
    reject(good.substr(0, 25) + good.substr(0, 25)); // CRC-valid duplicate LSN
    reject(good.substr(25));                         // Missing first LSN
    store(file, "");
    {
        auto log = Wal::open_and_recover(dir.path, {25});
        log.append("x");
        log.append("y");
        log.append("z");
        log.sync();
    }
    const auto first = load(file);
    auto bad = first;
    bad.back() ^= 1;
    reject(bad);  // Last record of a sealed segment.
    reject(first.substr(0, 12));
    reject("");
    store(file, first);
    fs::remove(dir.path / "wal_000002.log");
    expect_error(ErrorCode::CorruptMidLog, [&] { (void)Wal::open_and_recover(dir.path); });
}

void restart() {
    TempDir dir;
    const auto a = dir.path / "a" / "nested";
    const auto b = dir.path / "b";
    for (u64 restart = 1; restart <= 5; ++restart) {
        auto left = Wal::open_and_recover(a, {30});
        auto right = Wal::open_and_recover(b);
        expect_error(ErrorCode::Locked, [&] { (void)Wal::open_and_recover(a); });
        CHECK(left.append("left") == restart);
        CHECK(right.append("right") == restart * 2 - 1);
        CHECK(right.append("") == restart * 2);
        left.sync();
        right.sync();
    }
    auto left = Wal::open_and_recover(a);
    auto right = Wal::open_and_recover(b);
    CHECK(lsns(left).size() == 5);
    CHECK(lsns(right).size() == 10);
    left.replay(1, [](const Record& record) { CHECK(record.payload == "left"); });
    right.replay(1, [](const Record& record) {
        CHECK(record.payload == (record.lsn % 2 == 0 ? "" : "right"));
    });
}
}  // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view test(argv[1]);
        if (test == "framing") framing();
        else if (test == "rotation") rotation();
        else if (test == "checkpoint") checkpoint();
        else if (test == "torn_tail") torn_tail();
        else if (test == "corruption") corruption();
        else if (test == "restart") restart();
        else throw std::runtime_error("unknown test");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

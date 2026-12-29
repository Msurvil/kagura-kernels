// SPDX-License-Identifier: MIT
#include <prompt_cache/disk_cache.hpp>

#include "../support/temp_directory.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace prompt_cache;
namespace fs = std::filesystem;
using Buffer = std::vector<std::byte>;
using enum ErrorCode;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #condition); } while (false)

constexpr std::uint64_t model = 17;
constexpr auto frame = DiskCache::header_bytes;
constexpr Key128 a{1, 10}, b{2, 10}, c{1, 11}, d{0, 0};

Buffer blob(std::size_t n, unsigned seed = 0) {
    Buffer data(n);
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = static_cast<std::byte>((seed + 37 * i) & 255u);
    }
    return data;
}

fs::path file(const fs::path& dir, Key128 key, std::uint64_t fingerprint = model) {
    std::ostringstream name;
    name << "pc-" << std::hex << std::setfill('0') << std::setw(16) << fingerprint
         << '-' << std::setw(16) << key.hi << std::setw(16) << key.lo << ".kv";
    return dir / name.str();
}

fs::path temp(fs::path path) { return path += ".tmp"; }

void flip(const fs::path& path, std::streamoff offset) {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    char ch;
    stream.seekg(offset).get(ch);
    stream.seekp(offset).put(static_cast<char>(ch ^ 1));
    stream.close();
}

void expect(DiskCache& cache, Key128 key, const Buffer& payload) {
    Buffer out = blob(3);
    CHECK(cache.get(key, out) == ok);
    CHECK(out == payload);
}

void check_disk(const DiskCache& cache, const fs::path& dir, std::uint64_t limit) {
    std::uint64_t total = 0;
    std::size_t count = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        CHECK(entry.path().extension() == ".kv");
        total += entry.file_size();
        ++count;
    }
    CHECK(total <= limit);
    CHECK(cache.used_bytes() == total);
    CHECK(cache.size() == count);
}

void round_trip(const fs::path& root) {
    const auto dir = root / "nested" / "cache";
    DiskCache cache(dir, model, 2'000'000);
    Buffer out = blob(17);
    CHECK(cache.get(a, out) == miss);
    CHECK(out == blob(17));
    CHECK(cache.put(d, {}) == ok);
    expect(cache, d, {});
    const auto large = blob(1'048'577);
    CHECK(cache.put(a, large) == ok);
    expect(cache, a, large);
    CHECK(cache.recover_directory() == ok);
    expect(cache, a, large);
    CHECK(cache.put(a, blob(11)) == ok);
    CHECK(cache.used_bytes() == 2 * frame + 11);
    expect(cache, a, blob(11));
    CHECK(cache.size() == 2);
    check_disk(cache, dir, 2'000'000);
}

void format(const fs::path& dir) {
    constexpr Key128 key{0x0807060504030201ULL, 0x100f0e0d0c0b0a09ULL};
    constexpr auto fingerprint = 0x1817161514131211ULL;
    DiskCache cache(dir, fingerprint, 128);
    constexpr std::string_view text = "123456789";
    CHECK(cache.put(key, std::as_bytes(std::span(text))) == ok);
    // Independent golden frame, including the standard CRC-32 check vector.
    constexpr std::array<unsigned char, 57> golden{
        'P','C','K','V', 1,0,0,0, 1,2,3,4,5,6,7,8, 9,10,11,12,13,14,15,16,
        17,18,19,20,21,22,23,24, 9,0,0,0,0,0,0,0,
        0x26,0x39,0xf4,0xcb, 0x9e,0xbd,0xb3,0x0c, '1','2','3','4','5','6','7','8','9'
    };
    std::ifstream stream(file(dir, key, fingerprint), std::ios::binary);
    std::array<unsigned char, golden.size()> actual{};
    CHECK(stream.read(reinterpret_cast<char*>(actual.data()), actual.size()));
    CHECK(actual == golden);
    CHECK(stream.peek() == std::char_traits<char>::eof());
}

void models(const fs::path& dir) {
    constexpr auto quota = 2 * (frame + 8);
    Buffer out;
    {
        DiskCache cache(dir, model, quota);
        CHECK(cache.put(a, blob(8)) == ok);
    }
    {
        DiskCache other(dir, model + 1, quota);
        CHECK(other.get(a, out) == model_mismatch);
        CHECK(other.pin(a) == model_mismatch);
        CHECK(other.put(a, blob(8, 19)) == ok);
        expect(other, a, blob(8, 19));
        CHECK(other.size() == 2);
        // A valid frame from the wrong model must also fail on a live read.
        fs::copy_file(file(dir, a), file(dir, a, model + 1), fs::copy_options::overwrite_existing);
        CHECK(other.get(a, out) == model_mismatch);
        CHECK(other.size() == 1);
        CHECK(other.put(a, blob(8, 19)) == ok);
    }
    DiskCache cache(dir, model, quota);
    expect(cache, a, blob(8));
    CHECK(cache.put(c, blob(8)) == ok);
    CHECK(!fs::exists(file(dir, a, model + 1)));
    expect(cache, a, blob(8));
    check_disk(cache, dir, quota);
}

void budget(const fs::path& dir) {
    constexpr auto quota = 3 * (frame + 10);
    Buffer out;
    {
        DiskCache cache(dir, model, quota);
        for (auto key : {a, b, c}) {
            CHECK(cache.put(key, blob(10)) == ok);
        }
        CHECK(cache.used_bytes() == quota);
        expect(cache, a, blob(10));
        CHECK(cache.put(d, blob(10)) == ok);
        CHECK(cache.get(b, out) == miss);
        CHECK(!fs::exists(file(dir, b)));
        CHECK(cache.put(a, blob(quota - frame + 1)) == too_large);
        expect(cache, a, blob(10));
        CHECK(cache.put(d, blob(quota - frame)) == ok);
        CHECK(cache.size() == 1);
        CHECK(cache.used_bytes() == quota);
        check_disk(cache, dir, quota);
    }
    DiskCache disabled(dir, model, 0);
    CHECK(disabled.put(a, {}) == too_large);
    check_disk(disabled, dir, 0);
}

void pins(const fs::path& dir) {
    constexpr auto quota = 2 * (frame + 10);
    DiskCache cache(dir, model, quota);
    CHECK(cache.pin(a) == miss);
    CHECK(cache.put(a, blob(10)) == ok);
    CHECK(cache.pin(a) == ok);
    CHECK(cache.pin(a) == ok);
    CHECK(cache.put(b, blob(10)) == ok);
    CHECK(cache.recover_directory() == ok);
    CHECK(cache.put(c, blob(10)) == ok);
    CHECK(!fs::exists(file(dir, b)));
    CHECK(cache.put(b, blob(11)) == no_space);
    CHECK(cache.pin(c) == ok);
    CHECK(cache.put(c, blob(11)) == no_space);
    expect(cache, c, blob(10));
    CHECK(cache.put(a, blob(5)) == ok);
    CHECK(cache.put(c, blob(15)) == ok);
    CHECK(cache.put(b, {}) == no_space);
    CHECK(cache.unpin(c) == ok);
    CHECK(cache.unpin(c) == ok);
    CHECK(cache.put(b, blob(15)) == ok);
    expect(cache, a, blob(5));
    CHECK(!fs::exists(file(dir, c)));
    check_disk(cache, dir, quota);
}

void corruption(const fs::path& dir) {
    DiskCache cache(dir, model, 1024);
    const auto path = file(dir, a);
    Buffer out = blob(3);
    for (auto offset : {0, 4, 9, 24, 32, 40, 44, 48, 59}) {
        CHECK(cache.put(a, blob(12)) == ok);
        CHECK(cache.pin(a) == ok);
        flip(path, offset);
        CHECK(cache.get(a, out) == corrupt);
        CHECK(out == blob(3));
        CHECK(cache.get(a, out) == miss);
        CHECK(!fs::exists(path));
        CHECK(cache.used_bytes() == 0);
    }
    for (auto length : {0u, 47u, 48u, 59u, 61u}) {
        CHECK(cache.put(a, blob(12)) == ok);
        fs::resize_file(path, length);
        CHECK(cache.get(a, out) == corrupt);
        CHECK(!fs::exists(path));
    }
    CHECK(cache.put(a, blob(12)) == ok);
    CHECK(cache.put(b, blob(12)) == ok);
    fs::copy_file(file(dir, b), path, fs::copy_options::overwrite_existing);
    CHECK(cache.get(a, out) == corrupt);
    fs::remove(file(dir, b));
    CHECK(cache.get(b, out) == miss);
    check_disk(cache, dir, 0);
}

void recovery(const fs::path& dir) {
    {
        DiskCache cache(dir, model, 8192);
        for (auto key : {a, b, c, d}) {
            CHECK(cache.put(key, blob(400)) == ok);
        }
    }
    // A fully written temp is still uncommitted and must never be promoted.
    fs::copy_file(file(dir, a), temp(file(dir, a)));
    std::ofstream(temp(file(dir, b))) << "partial";
    fs::resize_file(file(dir, b), 31);
    flip(file(dir, c), frame + 173);
    flip(file(dir, d), 44);
    fs::copy_file(file(dir, a), file(dir, a, model + 1));
    std::ofstream(dir / "unrelated.tmp") << "other";
    std::ofstream(dir / "notes.kv") << "other";
    DiskCache cache(dir, model, 8192);
    CHECK(cache.size() == 1);
    CHECK(cache.used_bytes() == frame + 400);
    CHECK(!fs::exists(temp(file(dir, a))));
    CHECK(!fs::exists(temp(file(dir, b))));
    CHECK(!fs::exists(file(dir, a, model + 1)));
    for (auto key : {b, c, d}) {
        CHECK(!fs::exists(file(dir, key)));
    }
    CHECK(fs::exists(dir / "unrelated.tmp"));
    CHECK(fs::exists(dir / "notes.kv"));
    expect(cache, a, blob(400));
    CHECK(cache.recover_directory() == ok);
    CHECK(cache.size() == 1);
}

void restart(const fs::path& dir) {
    constexpr auto unit = frame + 17;
    {
        DiskCache cache(dir, model, 3 * unit);
        CHECK(cache.put(a, blob(17, 1)) == ok);
        CHECK(cache.put(b, blob(17, 2)) == ok);
        CHECK(cache.put(c, blob(17, 3)) == ok);
        CHECK(cache.pin(b) == ok);
        expect(cache, a, blob(17, 1));
    }
    {
        DiskCache cache(dir, model, 2 * unit);
        CHECK(!fs::exists(file(dir, b)));
        expect(cache, a, blob(17, 1));
        expect(cache, c, blob(17, 3));
        check_disk(cache, dir, 2 * unit);
    }
    DiskCache cache(dir, model, unit);
    expect(cache, c, blob(17, 3));
    check_disk(cache, dir, unit);
}

void io_failure(const fs::path& dir) {
    DiskCache cache(dir, model, 256);
    CHECK(cache.put(a, blob(64)) == ok);
    // Exclusive temp creation fails before replacing an existing snapshot.
    std::ofstream(temp(file(dir, a))) << "unfinished";
    CHECK(cache.put(a, blob(20)) == io_error);
    expect(cache, a, blob(64));
    CHECK(cache.used_bytes() == frame + 64);
    CHECK(cache.recover_directory() == ok);
    CHECK(cache.put(a, blob(20)) == ok);
    // A directory in the destination slot forces failure after the flush.
    fs::create_directory(file(dir, b));
    CHECK(cache.put(b, blob(100)) == io_error);
    CHECK(!fs::exists(temp(file(dir, b))));
    CHECK(cache.pin(b) == miss);
    CHECK(cache.size() == 1);
    CHECK(cache.recover_directory() == ok);
    CHECK(fs::is_directory(file(dir, b)));
    fs::remove(file(dir, b));
    expect(cache, a, blob(20));
    check_disk(cache, dir, 256);
}

// Slow reference model. Recalculate costs and scan all slots for the
// oldest eligible timestamp independently of the implementation's list.
void stress(const fs::path& dir) {
    struct Slot {
        Buffer data;
        unsigned last = 0;
        bool pinned = false;
        std::uint64_t cost() const { return last == 0 ? 0 : frame + data.size(); }
    };
    std::array<Slot, 23> slots{};
    constexpr auto quota = 2048u;
    DiskCache cache(dir, model, quota);
    std::mt19937_64 rng(0x3553'7ec2);
    const auto used = [&] {
        std::uint64_t sum = 0;
        for (const auto& s : slots) {
            sum += s.cost();
        }
        return sum;
    };
    const auto key = [](std::size_t i) -> Key128 { return {i % 7, i / 7}; };
    Buffer out;
    for (unsigned step = 1; step <= 2000; ++step) {
        const auto i = static_cast<std::size_t>(rng() % slots.size());
        auto& s = slots[i];
        const auto op = rng() % 100;
        if (op < 35) {
            const auto n = static_cast<std::size_t>(rng() % 401);
            auto payload = blob(n, step);
            std::uint64_t required = frame + n;
            for (const auto& other : slots) {
                if (&other != &s && other.pinned) {
                    required += other.cost();
                }
            }
            if (required > quota) {
                CHECK(cache.put(key(i), payload) == no_space);
            } else {
                CHECK(cache.put(key(i), payload) == ok);
                s.data = std::move(payload);
                s.last = step;
                while (used() > quota) {
                    Slot* victim = nullptr;
                    for (auto& other : slots) {
                        if (other.last && !other.pinned && (!victim || other.last < victim->last)) {
                            victim = &other;
                        }
                    }
                    CHECK(victim && victim != &s);
                    *victim = {};
                }
            }
        } else if (op < 79) {
            if (s.last == 0) {
                CHECK(cache.get(key(i), out) == miss);
            } else {
                expect(cache, key(i), s.data);
                s.last = step;
            }
        } else if (op < 87) {
            CHECK(cache.pin(key(i)) == (s.last ? ok : miss));
            s.pinned = s.last != 0;
        } else if (op < 99) {
            CHECK(cache.unpin(key(i)) == (s.last ? ok : miss));
            if (s.pinned) {
                s.last = step;
                s.pinned = false;
            }
        } else {
            CHECK(cache.recover_directory() == ok);
        }
        CHECK(cache.used_bytes() == used());
        CHECK(cache.used_bytes() <= quota);
        if (step % 50 == 0) {
            check_disk(cache, dir, quota);
        }
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].last) {
            expect(cache, key(i), slots[i].data);
        } else {
            CHECK(cache.get(key(i), out) == miss);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)(const fs::path&);
    };
    constexpr Test tests[] = {
        {"round_trip", round_trip}, {"format", format}, {"models", models},
        {"budget", budget}, {"pins", pins}, {"corruption", corruption},
        {"recovery", recovery}, {"restart", restart}, {"io_failure", io_failure},
        {"stress", stress}
    };
    try {
        for (const auto& test : tests) {
            if (argc == 2 && test.name == argv[1]) {
                TempDirectory dir;
                test.run(dir.path());
                return 0;
            }
        }
        std::cerr << "Expected a CTest scenario name\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
    }
    return 1;
}

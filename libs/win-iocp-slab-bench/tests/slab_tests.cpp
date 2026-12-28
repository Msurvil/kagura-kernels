// SPDX-License-Identifier: MIT
#include "slab_io/slab_reader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#elif defined(__linux__)
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef SLAB_TRACK_HEAP
std::size_t heap_calls() noexcept;
#endif

namespace {
using namespace slab_io;
using Bytes = std::span<const std::byte>;
using enum std::errc;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #condition); } while (false)

template<class Exception, class Function>
void expect_throw(Function&& f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

std::vector<std::byte> pattern(std::size_t size) {
    std::mt19937 rng(42);
    std::vector<std::byte> data(size);
    for (auto& b : data) b = static_cast<std::byte>(rng() & 255);
    return data;
}

std::uint32_t crc32(Bytes data) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t i = 0; i < values.size(); ++i) {
            auto v = i;
            for (int bit = 0; bit < 8; ++bit)
                v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0u);
            values[i] = v;
        }
        return values;
    }();
    std::uint32_t crc = 0xffffffffu;
    for (auto b : data)
        crc = table[(crc ^ std::to_integer<unsigned>(b)) & 255] ^ (crc >> 8);
    return ~crc;
}

void check_data(const Completion& c, const ReadReq& req, Bytes expected) {
    CHECK(!c.error());
    CHECK(c.request().id == req.id);
    CHECK(c.request().offset == req.offset);
    CHECK(c.request().length == req.length);
    CHECK(c.bytes().size() == req.length);
    CHECK(reinterpret_cast<std::uintptr_t>(c.bytes().data()) % sector_size == req.offset % sector_size);
    CHECK(crc32(c.bytes()) == crc32(expected));
    CHECK(std::ranges::equal(c.bytes(), expected));
}

void check_slice(const Completion& c, const ReadReq& req, Bytes source) {
    check_data(c, req, source.subspan(static_cast<std::size_t>(req.offset), req.length));
}

constexpr ReaderOptions small{4, 16385, 11};
constexpr std::array<std::size_t, 3> splits{1, 2, 4};

void edges_and_errors(SlabReader& reader, Bytes data) {
    CHECK(!reader.wait_one());
    CHECK(!reader.wait_one(123));
    CHECK(!reader.poll_completed());
    CHECK(reader.submit_batch({}) == 0);
    reader.wait_all();
    const std::array<ReadReq, 11> reqs{{
        {0, 0, 1}, {1, 0, 4096}, {2, 1, 4096}, {3, 4095, 2}, {4, 4095, 16385},
        {5, 4096, 1}, {6, 4097, 8191}, {7, 4095, 1}, {8, data.size() - 1, 1},
        {9, data.size() - 9012, 9012}, {10, 4095, 8194}
    }};
    CHECK(reader.submit_batch(reqs) == reqs.size());
    CHECK(reader.available() == 0);
    reader.wait_all();
    reader.wait_all();
    CHECK(reader.outstanding() == reqs.size());
    CHECK(!reader.wait_one(90));
    {
        auto selected = reader.wait_one(5);
        CHECK(selected);
        check_slice(*selected, reqs[5], data);
        CHECK(!reader.wait_one(5));
    }
    std::array<bool, reqs.size()> seen{};
    seen[5] = true;
    auto count = reader.poll_completed([&](Completion result) {
        const auto id = static_cast<std::size_t>(result.request().id);
        CHECK(id < seen.size() && !seen[id]);
        seen[id] = true;
        check_slice(result, reqs[id], data);
    });
    CHECK(count == reqs.size() - 1);
    CHECK(reader.available() == small.buffer_count);
    CHECK(reader.outstanding() == 0);

    constexpr auto high = std::numeric_limits<std::uint64_t>::max();
    const std::array<ReadReq, 10> bad{{
        {1, 0, 0}, {2, 0, small.max_read_size + 1}, {3, high - 7, 32},
        {4, high >> 1, 1}, {5, data.size(), 1}, {6, data.size() - 4, 5},
        {7, data.size() + 8192, 5}, {8, 63, 33},
        {9, data.size() - 16384, 16385}, {10, data.size() - 4097, 16385}
    }};
    CHECK(reader.submit_batch(bad) == bad.size());
    for (const auto& req : bad) {
        auto c = reader.wait_one(req.id);
        CHECK(c && c->request().id == req.id);
        if (req.id == 8) check_slice(*c, req, data);
        else {
            CHECK(c->bytes().empty());
            CHECK(c->error() == (req.id < 3 ? invalid_argument :
                                (req.id < 5 ? value_too_large : result_out_of_range)));
        }
    }
    CHECK(reader.available() == small.buffer_count);
}

void poll_only(SlabReader& reader, Bytes data) {
    // No blocking waits or follow-up submissions may be needed for progress.
    std::array<ReadReq, small.buffer_count> batch{};
    for (std::size_t i = 0; i < batch.size(); ++i) batch[i] = {i, i * 4101, 8193};
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (int round = 0; round < 8; ++round) {
        CHECK(reader.submit_batch(batch) == batch.size());
        std::size_t count = 0;
        while (count < batch.size()) {
            if (auto item = reader.poll_completed()) {
                check_slice(*item, batch.at(static_cast<std::size_t>(item->request().id)), data);
                ++count;
            } else {
                CHECK(std::chrono::steady_clock::now() < stop);
                std::this_thread::yield();
            }
        }
        CHECK(reader.outstanding() == 0);
    }
}

void randomized(SlabReader& reader, Bytes data) {
    std::mt19937 rng(12345);
    std::array<ReadReq, 1024> reqs{};
    for (std::size_t id = 0; id < reqs.size(); ++id) {
        const auto n = 1 + rng() % small.max_read_size;
        reqs[id] = {id, rng() % (data.size() - n + 1), n};
    }
    std::array<bool, reqs.size()> seen{};
    std::size_t submitted = 0, received = 0;
    auto check = [&](Completion c) {
        const auto id = static_cast<std::size_t>(c.request().id);
        CHECK(id < submitted && !seen[id]);
        check_slice(c, reqs[id], data);
        seen[id] = true;
        ++received;
    };
#ifdef SLAB_TRACK_HEAP
    const auto before = heap_calls();
    CHECK(before > 0);
#endif
    while (received < reqs.size()) {
        const auto count = std::min<std::size_t>(reqs.size() - submitted, 1 + rng() % 19);
        const auto available = reader.available();
        const auto n = reader.submit_batch(std::span(reqs).subspan(submitted, count));
        CHECK(n == std::min(available, count));
        submitted += n;
        CHECK(reader.outstanding() == submitted - received);
        CHECK(reader.outstanding() + reader.available() == small.buffer_count);
        if (rng() % 11 == 0) reader.wait_all();
        if (rng() % 4 == 0) {
            reader.poll_completed(check);
        } else {
            auto c = (n && rng() % 3 == 0) ? reader.wait_one(submitted - 1) : reader.wait_one();
            CHECK(c);
            check(std::move(*c));
        }
    }
    CHECK(reader.available() == small.buffer_count);
    CHECK(!reader.poll_completed());
#ifdef SLAB_TRACK_HEAP
    CHECK(heap_calls() == before);
#endif
}

void leases(Bytes data) {
    static_assert(!std::is_copy_constructible_v<Completion>);
    static_assert(std::is_nothrow_move_constructible_v<Completion>);
    const std::array<ReadReq, 3> reqs{{{0, 0, 64}, {1, 23, 84}, {2, 0, 92}}};
    std::optional<Completion> saved;
    {
        SlabReader r(MockBackend{data}, {1, 100, 2});
        CHECK(r.submit_batch(reqs) == 2);
        CHECK(r.submit_batch(reqs) == 0);
        auto first = r.wait_one();
        auto second = r.wait_one();
        CHECK(first && second && r.available() == 0 && r.outstanding() == 0);
        CHECK(!r.wait_one());
        CHECK(r.submit_batch(reqs) == 0);
        const auto* base = first->bytes().data();
        *first = std::move(*second);
        CHECK(second->bytes().empty());
        CHECK(r.available() == 1);
        CHECK(r.submit_batch(std::span(reqs).last(1)) == 1);
        saved = r.wait_one();
        CHECK(saved && saved->bytes().data() == base);
        check_slice(*first, reqs[1], data);
        std::thread releaser([c = std::move(*first)]() mutable { c.release(); c.release(); });
        releaser.join();
        CHECK(r.available() == 1);
        CHECK(r.submit_batch(reqs) == 1);
    }
    check_slice(*saved, reqs[2], data);
    saved->release();
    CHECK(saved->bytes().empty());
}

MockPlan script(const ReadReq& req, std::uint64_t seq) noexcept {
    constexpr std::array<unsigned, 5> delays{9, 2, 2, 1, 0};
    return {delays[seq % delays.size()], req.id == 3 ? std::make_error_code(io_error)
                                                    : std::error_code{}};
}

void deterministic(Bytes data) {
    const std::array<ReadReq, 5> reqs{{{0, 1, 1}, {1, 2, 2}, {2, 3, 3}, {3, 4, 4}, {4, 5, 5}}};
    for (int i = 0; i < 10; ++i) {
        SlabReader r(MockBackend{data, script}, {3, 100, 5});
        CHECK(r.backend() == Backend::mock);
        CHECK(r.submit_batch(reqs) == 5);
        CHECK(!r.wait_one(100) && r.mock_ticks() == 0);
        CHECK(!r.poll_completed() && r.mock_ticks() == 1);
        auto first = r.poll_completed();
        CHECK(first && first->request().id == 1 && r.mock_ticks() == 2);
        const std::array<unsigned, 4> order{2, 4, 3, 0};
        const std::array<unsigned, 4> times{2, 2, 3, 9};
        std::size_t n = 0;
        r.wait_all([&](const Completion& c) {
            CHECK(c.request().id == order.at(n));
            CHECK(r.mock_ticks() == times.at(n));
            if (order[n] == 3) CHECK(c.error() == io_error && c.bytes().empty());
            else check_slice(c, reqs[order[n]], data);
            ++n;
        });
        CHECK(n == 4 && r.available() == 4);
    }
    SlabReader r(MockBackend{data}, {4, 100});
    CHECK(r.submit_batch(reqs) == 4);
    auto selected = r.wait_one(0);
    CHECK(selected && selected->request().id == 0 && r.mock_ticks() == 4);
    for (unsigned id = 3; id != 0; --id) {
        auto c = r.poll_completed();
        CHECK(c && c->request().id == id);
    }
    selected.reset();
    CHECK(r.submit_batch(reqs) == 4);
    expect_throw<int>([&] { r.wait_all([](Completion) { throw 1; }); });
    CHECK(r.available() == 1 && r.outstanding() == 3);
    r.wait_all([](Completion c) { CHECK(!c.error()); });
    CHECK(r.available() == 4);
}

// Identical checks against Mock, all Linux engines and native Windows files.
template<class Source>
void exercise(const Source& source, ReaderOptions opts, Bytes data) {
    const std::array<ReadReq, 4> reqs{{
        {0, 4095, 16385}, {1, 1, 16384}, {2, data.size() - 15777, 15777}, {3, 17, 12289}
    }};
    for (auto split : splits) {
        opts.sub_split = split;
        SlabReader reader(source, opts);
        edges_and_errors(reader, data);
        poll_only(reader, data);
        randomized(reader, data);

        auto tight = opts;
        tight.max_qd = 2;
        tight.buffer_count = 2;
        const auto alignment = reader.alignment();
        CHECK(alignment >= sector_size && (alignment & (alignment - 1)) == 0);
        const auto stride = ((tight.max_read_size + 2 * alignment - 2) / alignment) * alignment;
        std::vector<std::byte> arena(2 * stride + alignment);
        void* ptr = arena.data();
        auto space = arena.size();
        CHECK(std::align(alignment, 2 * stride, ptr, space));
        tight.pinned_buffer = {static_cast<std::byte*>(ptr), 2 * stride};
        std::optional<Completion> saved;
        {
            SlabReader r(source, tight);
            CHECK(r.submit_batch(reqs) == 2 && r.submit_batch(reqs) == 0);
            saved = r.wait_one(1);
            auto held = r.wait_one(0);
            CHECK(saved && held && r.available() == 0 && r.outstanding() == 0);
            CHECK(saved->bytes().data() == tight.pinned_buffer.data() + 1);
            CHECK(r.submit_batch(reqs) == 0);
            held.reset();
            CHECK(r.submit_batch(std::span(reqs).last(2)) == 1);
            auto next = r.wait_one();
            CHECK(next);
            check_slice(*next, reqs[2], data);
            CHECK(r.outstanding() == 0);
        }
        check_slice(*saved, reqs[1], data);
        saved.reset();
        tight.pinned_buffer = {};
#ifdef _WIN32
        DWORD before{};
        CHECK(::GetProcessHandleCount(::GetCurrentProcess(), &before));
#endif
        for (int round = 0; round < 50; ++round) {
            tight.skip_completion_on_success = round % 2 == 0;
            SlabReader r(source, tight);
            CHECK(r.submit_batch(reqs) == 2);
            if (round % 2) {
                auto one = r.wait_one(1);
                CHECK(one);
                check_slice(*one, reqs[1], data);
                one.reset();
                CHECK(r.submit_batch(std::span(reqs).last(1)) == 1);
            }
            // Immediately abandon pending and possibly already queued I/O.
        }
#ifdef _WIN32
        DWORD after{};
        CHECK(::GetProcessHandleCount(::GetCurrentProcess(), &after));
        CHECK(after == before);
#endif
    }
}

void split_schedules(Bytes data) {
    const std::array<ReadReq, 2> reqs{{{5, 1, 16382}, {6, 4095, 12290}}};
    for (auto split : splits) {
        ReaderOptions opts{.max_qd = 2 * split, .sub_split = split};
        opts.max_read_size = 16384;
        opts.buffer_count = 2 * split;
        const auto reorder = [](const ReadReq& req, std::uint64_t seq) noexcept -> MockPlan {
            if (req.id == 6) return {2, {}};
            return {seq ? 1U : 9U, seq == 0 ? std::error_code{} : std::make_error_code(io_error)};
        };
        SlabReader r(MockBackend{data, reorder}, opts);
        CHECK(r.submit_batch(reqs) == 2);
        auto first = r.wait_one();
        CHECK(first && r.mock_ticks() == 2 && r.outstanding() == 1);
        check_slice(*first, reqs[1], data);
        CHECK(r.available() == opts.buffer_count - 2);
        auto last = r.wait_one();
        CHECK(last && last->request().id == 5 && r.mock_ticks() == 9 && !r.wait_one());
        if (split == 1) check_slice(*last, reqs[0], data);
        else CHECK(last->error() == io_error && last->bytes().empty());

        const auto short_first = [](const ReadReq&, std::uint64_t seq) noexcept -> MockPlan {
            // One byte missing in the first part, despite extra final padding.
            if (!seq) return {1, {}, 4095};
            return {1, {}};
        };
        opts.max_qd = 1;
        opts.buffer_count = 1;
        SlabReader serial(MockBackend{data, short_first}, opts);
        CHECK(serial.submit_batch(reqs) == 1);
        auto error = serial.wait_one();
        CHECK(error && error->error() == result_out_of_range && error->bytes().empty());
        CHECK(serial.mock_ticks() == split && serial.submit_batch(reqs) == 0);
        error.reset();
        CHECK(serial.submit_batch(reqs) == 1);
        auto good = serial.wait_one();
        CHECK(good && serial.mock_ticks() == 2 * split);
        check_slice(*good, reqs[0], data);

        opts.max_qd = 32;
        opts.buffer_count = 32;
        SlabReader parallel(MockBackend{data, [](const ReadReq&, std::uint64_t) noexcept {
            return MockPlan{1, {}};
        }}, opts);
        CHECK(parallel.submit_batch(reqs) == 2);
        parallel.wait_all();
        CHECK(parallel.mock_ticks() == 1);
    }
}

void mock_tests(Bytes data) {
    constexpr std::string_view known = "123456789";
    CHECK(crc32(std::as_bytes(std::span(known))) == 0xcbf43926u);
    auto invalid = [&](ReaderOptions options) { SlabReader r(MockBackend{data}, options); };
    expect_throw<std::invalid_argument>([&] { invalid({0, 100}); });
    expect_throw<std::invalid_argument>([&] { invalid({1, 0}); });
    expect_throw<std::invalid_argument>([&] { invalid({3, 100, 2}); });
    expect_throw<std::invalid_argument>([&] { invalid({1, std::numeric_limits<std::size_t>::max()}); });
    expect_throw<std::length_error>([&] { invalid({1, 1, std::numeric_limits<std::size_t>::max()}); });
    expect_throw<std::invalid_argument>([&] { invalid({1, 1, 1, Backend::pread}); });
    expect_throw<std::invalid_argument>([&] { invalid({33, 100}); });
    expect_throw<std::invalid_argument>([&] { invalid({.max_qd = 0}); });
    expect_throw<std::invalid_argument>([&] { invalid({.max_qd = 33}); });
    for (auto split : {0U, 3U, 8U})
        expect_throw<std::invalid_argument>([&] { invalid({.sub_split = split}); });
    alignas(sector_size) std::array<std::byte, 3 * sector_size> memory{};
    expect_throw<std::invalid_argument>([&] {
        invalid({.queue_depth = 1, .max_read_size = 2, .pinned_buffer = std::span(memory).first(4096)});
    });
    expect_throw<std::invalid_argument>([&] {
        invalid({.queue_depth = 1, .max_read_size = 2, .pinned_buffer = std::span(memory).subspan(1)});
    });
    leases(data);
    deterministic(data);
    split_schedules(data);
    exercise(MockBackend{data}, small, data);
}

#ifdef __linux__
class Fixture {
public:
    Fixture() : fd_(::mkstemp(name_)) {
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "mkstemp");
    }
    ~Fixture() {
        ::close(fd_);
        ::unlink(name_);
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    void write(std::uint64_t start, Bytes data) const {
        while (!data.empty()) {
            const auto n = ::pwrite(fd_, data.data(), data.size(), static_cast<off_t>(start));
            if (n < 0 && errno == EINTR) continue;
            CHECK(n > 0);
            data = data.subspan(static_cast<std::size_t>(n));
            start += static_cast<std::uint64_t>(n);
        }
        CHECK(::fsync(fd_) == 0);
    }

    const char* path() const { return name_; }

private:
    char name_[32] = "./slab-fixture-XXXXXX";
    int fd_;
};

bool unsupported_ring(const std::error_code& ec) {
    return ec == function_not_supported || ec == operation_not_permitted ||
           ec == permission_denied || ec == not_supported || ec == operation_not_supported;
}

#elif defined(_WIN32)
class Fixture {
public:
    Fixture() {
        CHECK(::GetTempFileNameW(L".", L"slb", 0, name_));
    }
    ~Fixture() { ::DeleteFileW(name_); }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    void write(std::uint64_t start, Bytes data) {
        const auto file = ::CreateFileW(name_, GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
        CHECK(file != INVALID_HANDLE_VALUE);
        DWORD n{};
        if (!start) {
            sparse = ::DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0,
                                       &n, nullptr) != FALSE;
        }
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<LONGLONG>(start);
        const bool ok = ::SetFilePointerEx(file, pos, nullptr, FILE_BEGIN) &&
                        ::WriteFile(file, data.data(), static_cast<DWORD>(data.size()), &n, nullptr) &&
                        n == data.size() && ::FlushFileBuffers(file);
        ::CloseHandle(file);
        CHECK(ok);
    }
    const wchar_t* path() const { return name_; }
    bool sparse{};
private:
    wchar_t name_[MAX_PATH]{};
};
#endif

#if defined(__linux__) || defined(_WIN32)
int file_tests(Bytes data, Backend backend, bool direct) {
    Fixture fixture;
    fixture.write(0, data);
    auto opts = small;
    opts.backend = backend;
    opts.direct_io = direct;
#ifdef __linux__
    if (direct) {
        const int fd = ::open(fixture.path(), O_DIRECT | O_RDONLY);
        if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
            std::cout << "SKIP filesystem lacks O_DIRECT\n";
            return 77;
        }
        CHECK(fd >= 0);
        ::close(fd);
    }
    try {
        SlabReader reader(fixture.path(), opts);
        if (backend == Backend::automatic) {
            auto force = opts;
            force.backend = Backend::io_uring;
            try {
                SlabReader ring(fixture.path(), force);
                CHECK(reader.backend() == Backend::io_uring);
            } catch (const std::system_error& e) {
                CHECK(unsupported_ring(e.code()));
                CHECK(reader.backend() == Backend::pread);
            }
        } else CHECK(reader.backend() == backend);
    } catch (const std::system_error& e) {
        if (backend != Backend::io_uring || !unsupported_ring(e.code())) throw;
        std::cout << "SKIP " << e.what() << '\n';
        return 77;
    }
    if (!direct) {
        for (auto split : splits) {
            opts.sub_split = split;
            SlabReader directory(".", opts);
            const std::array<ReadReq, 1> req{{{17, 0, 16384}}};
            CHECK(directory.submit_batch(req) == 1);
            auto error = directory.wait_one();
            CHECK(error && error->error() == is_a_directory && error->bytes().empty());
        }
    }
#else
    opts.skip_completion_on_success = backend == Backend::automatic;
    CHECK(SlabReader(fixture.path(), opts).backend() == Backend::iocp);
    expect_throw<std::system_error>([&] { SlabReader directory(".", opts); });
#endif
    for (auto split : splits) {
        opts.sub_split = split;
        expect_throw<std::system_error>([&] { SlabReader missing("", opts); });
    }
    exercise(std::filesystem::path(fixture.path()), opts, data);

    std::uint64_t offset = (300ULL << 30) + 4095;
#ifdef _WIN32
    if (!fixture.sparse) offset = (1ULL << 20) + 4095;
#endif
    constexpr std::size_t slab_size = 15 * 1024 * 1024 / 2;
    const auto large = pattern(slab_size);
    fixture.write(offset, large);
    const std::array<ReadReq, 3> requests{{
        {0, offset, slab_size}, {1, offset + 123, 6920602}, {2, offset + 1, slab_size}
    }};
    opts.max_read_size = slab_size;
    opts.queue_depth = 2;
    opts.buffer_count = 3;
    for (auto split : splits) {
        opts.sub_split = split;
        std::optional<Completion> retained;
        {
            SlabReader big(fixture.path(), opts);
            CHECK(big.submit_batch(requests) == 3);
            retained = big.wait_one(0);
            auto slice = big.wait_one(1);
            CHECK(slice);
            check_data(*slice, requests[1], Bytes(large).subspan(123, 6920602));
            auto short_read = big.wait_one(2);
            CHECK(short_read && short_read->error() == result_out_of_range);
            slice.reset();
            short_read.reset();
            CHECK(big.submit_batch(requests) == 2); // destroy with active I/O
        }
        CHECK(retained);
        check_data(*retained, requests[0], large);
    }
    return 0;
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        const auto data = pattern(256 * 1024 + 37);
        const std::string_view mode = argc > 1 ? argv[1] : "mock";
        if (mode == "mock") {
            mock_tests(data);
            return 0;
        }
#if defined(__linux__) || defined(_WIN32)
        const bool direct = argc > 2 && std::string_view(argv[2]) == "direct";
        if (mode == "auto") return file_tests(data, Backend::automatic, direct);
#ifdef _WIN32
        if (mode == "iocp") return file_tests(data, Backend::iocp, direct);
#else
        if (mode == "pread") return file_tests(data, Backend::pread, direct);
        if (mode == "io_uring") return file_tests(data, Backend::io_uring, direct);
#endif
#endif
        throw std::invalid_argument("unknown test mode");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

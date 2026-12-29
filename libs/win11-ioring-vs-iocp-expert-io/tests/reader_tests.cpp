#include "allocation_counter.hpp"
#include "test_file.hpp"
#include <expert_io/reader.hpp>

#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace expert_io;
using fixture::mib;
using Path = std::filesystem::path;
constexpr std::uint32_t file_mb = 12;
constexpr std::uint32_t file_bytes = file_mb * mib;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("check failed: " #expr); } while (false)

template<class Exception, class Function>
void rejects(Function test) {
    try { test(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("expected exception");
}

std::uint32_t crc32c(std::span<const std::byte> bytes) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> entries{};
        for (std::uint32_t i = 0; i < entries.size(); ++i) {
            auto x = i;
            for (int bit = 0; bit < 8; ++bit) x = (x >> 1) ^ (x & 1 ? 0x82f63b78u : 0u);
            entries[i] = x;
        }
        return entries;
    }();
    std::uint32_t crc = 0xffffffff;
    for (const auto byte : bytes)
        crc = table[(crc ^ std::to_integer<unsigned>(byte)) & 255] ^ (crc >> 8);
    return ~crc;
}

struct Reference {
    std::vector<std::byte> data = std::vector<std::byte>(file_bytes);

    explicit Reference(const Path& path) {
        std::ifstream stream(path, std::ios::binary);
        stream.read(reinterpret_cast<char*>(data.data()), file_bytes);
        CHECK(stream.good());
    }

    void verify(const Request& req, const Result& result) const {
        CHECK(result.status == Status::complete && result.native_error == 0);
        CHECK(result.data.size() == req.length);
        CHECK(reinterpret_cast<std::uintptr_t>(result.data.data()) % sector == 0);
        const auto expected = std::span(data).subspan(static_cast<std::size_t>(req.offset), req.length);
        CHECK(std::memcmp(result.data.data(), expected.data(), expected.size()) == 0);
        CHECK(crc32c(result.data) == crc32c(expected));
    }

    void check_batch(Reader& reader, std::span<const Request> batch) const {
        reader.submit(batch);
        CHECK(reader.busy());
        const auto results = reader.wait();
        CHECK(!reader.busy() && results.size() == batch.size());
        for (std::size_t i = 0; i < batch.size(); ++i) verify(batch[i], results[i]);
    }
};

void alignment(const Path& path, Backend backend) {
    Reader r(path, {backend, 2, 2, 4 * sector});
    for (const auto req : {Request{1, 2 * sector}, Request{sector, 2 * sector + 1},
                           Request{0, 0}, Request{0, sector}, Request{0, 5 * sector},
                           Request{file_bytes - sector, 2 * sector},
                           Request{std::numeric_limits<std::uint64_t>::max() - sector + 1, 2 * sector}}) {
        const std::array batch{Request{0, 2 * sector}, req};
        rejects<std::invalid_argument>([&] { r.submit(batch); });
        CHECK(!r.busy() && r.io_calls() == 0);
    }
    const std::array valid{Request{sector, 3 * sector}, Request{file_bytes - 2 * sector, 2 * sector}};
    Reference(path).check_batch(r, valid);
}

void limits(const Path& path, Backend backend) {
    for (const auto cfg : {Options{backend, 0, 1, sector}, Options{backend, 33, 1, sector},
                           Options{backend, 1, 0, sector}, Options{backend, 1, 3, 4 * sector},
                           Options{backend, 1, 4, 3 * sector}, Options{backend, 1, 1, sector + 1}}) {
        rejects<std::invalid_argument>([&] { Reader bad(path, cfg); });
    }
    Reader r(path, {backend, 1, 1, sector});
    rejects<std::invalid_argument>([&] { r.submit({}); });
    rejects<std::invalid_argument>([&] { r.submit(std::array{Request{0, sector}, Request{sector, sector}}); });
    CHECK(!r.busy());
    rejects<std::system_error>([&] { Reader bad(path / "missing", {backend, 1, 1, sector}); });
}

void state(const Path& path, Backend backend) {
    Reader r(path, {backend, 1, 1, sector});
    r.cancel();
    rejects<std::logic_error>([&] { r.wait(); });
    std::array req{Request{0, sector}};
    r.submit(req);
    req[0].offset = sector;
    rejects<std::logic_error>([&] { r.submit(req); });
    Reference ref(path);
    ref.verify({0, sector}, r.wait().front());
    rejects<std::logic_error>([&] { r.wait(); });
    ref.check_batch(r, req);
#ifndef _WIN32
    std::filesystem::resize_file(path, sector);
    r.submit(req);
    const auto result = r.wait().front();
    CHECK(result.status == Status::short_read && result.data.empty());
#endif
}

void probe(const Path& path, Backend backend) {
    Reader r(path, {backend, 1, 1, sector});
    Reference(path).check_batch(r, std::array{Request{sector, sector}});
#ifdef _WIN32
    if (backend == Backend::iocp) {
        CHECK(r.backend() == Backend::iocp && !r.fallback_error() && r.backend_name() == "IOCP");
    } else if (r.backend() == Backend::io_ring) {
        CHECK(!r.fallback_error() && r.backend_name() == "IoRing");
    } else {
        CHECK(r.backend() == Backend::iocp && r.fallback_error() && r.backend_name() == "IOCP (fallback)");
#ifdef EXPERT_IO_REQUIRE_IORING
        throw std::runtime_error("IoRing required, probe error " + std::to_string(r.fallback_error()));
#endif
    }
#else
    CHECK(r.backend() == Backend::posix && r.backend_name() == "POSIX pread");
    for (auto preferred : {Backend::io_ring, Backend::iocp}) {
        Reader portable(path, {preferred, 1, 1, sector});
        CHECK(portable.backend() == Backend::posix);
    }
#endif
    std::cout << "backend = " << r.backend_name() << ", probe code = " << r.fallback_error() << '\n';
}

void split_reads(const Path& path, Backend backend, std::uint32_t split) {
    Reader r(path, {backend, 4, split, 10 * mib});
    const std::array batch{Request{sector, 7 * mib + 3 * sector}, Request{2 * mib, 10 * mib},
                           Request{31 * sector, 5 * sector}, Request{0, 4 * sector}};
    Reference(path).check_batch(r, batch);
    if (r.backend() == Backend::posix) CHECK(r.io_calls() == batch.size() * split);
    else if (r.backend() == Backend::iocp) CHECK(r.io_calls() > batch.size() * split);
    else CHECK(r.io_calls() >= 1 && r.io_calls() <= 1 + batch.size() * split);
}

void batches(const Path& path, Backend backend, bool cancel) {
    constexpr auto length = 64 * sector;
    Reader r(path, {backend, max_depth, 4, length});
    Reference ref(path);
    std::array<Request, max_depth> reqs{};
    for (std::uint32_t i = 0; i < max_depth; ++i)
        reqs[i] = {((i * 67u) % 2000u) * sector, length - (i % 5) * sector};
    if (cancel) {
        for (int round = 0; round < 3; ++round) {
            r.submit(reqs);
            r.cancel();
            r.cancel();
            CHECK(r.busy());
            const auto results = r.wait();
            CHECK(results.size() == max_depth && !r.busy());
            for (std::size_t i = 0; i < results.size(); ++i) {
                const auto& result = results[i];
                if (result.status == Status::cancelled) CHECK(result.data.empty());
                else ref.verify(reqs[i], result);
            }
            ref.check_batch(r, std::span(reqs).first(2));
        }
    }
    for (const auto n : {32u, 1u, 13u, 32u}) {
        ref.check_batch(r, std::span(reqs).first(n));
        if (r.backend() == Backend::posix) CHECK(r.io_calls() == n * 4);
    }
}

void allocation_test(const Path& path, Backend backend) {
    Reader r(path, {backend, 8, 4, sector * 4});
    std::array<Request, 8> batch{};
    for (std::uint32_t i = 0; i < batch.size(); ++i) batch[i] = {i * sector, sector * 4};
    r.submit(batch);
    r.wait();
    allocations::count = 0;
    allocations::watching = true;
    for (int i = 0; i < 32; ++i) {
        r.submit(batch);
        for (const auto& result : r.wait()) CHECK(result.status == Status::complete);
    }
    allocations::watching = false;
    CHECK(allocations::count.load() == 0);
}

void run(std::string_view test, const Path& path, Backend backend) {
    if (test == "alignment") alignment(path, backend);
    else if (test == "limits") limits(path, backend);
    else if (test == "state") state(path, backend);
    else if (test == "probe") probe(path, backend);
    else if (test == "crc32c") {
        CHECK(crc32c(std::as_bytes(std::span("123456789", 9))) == 0xe3069283u);
        Reader reader(path, {backend, 1, 1, file_bytes});
        Reference(path).check_batch(reader, std::array{Request{0, file_bytes}});
    } else if (test == "split_1") split_reads(path, backend, 1);
    else if (test == "split_2") split_reads(path, backend, 2);
    else if (test == "split_4") split_reads(path, backend, 4);
    else if (test == "batch") batches(path, backend, false);
    else if (test == "cancellation") batches(path, backend, true);
    else if (test == "allocations") allocation_test(path, backend);
    else if (test == "shutdown") {
        for (int i = 0; i < 3; ++i) {
            Reader reader(path, {backend, 4, 4, mib});
            std::array<Request, 4> batch{};
            batch.fill({sector, mib});
            reader.submit(batch);
            if (i == 1) reader.cancel();
        }
    } else throw std::invalid_argument("unknown test");
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc != 2) throw std::invalid_argument("expected one test name");
        fixture::TestFile file(std::filesystem::temp_directory_path(), file_mb);
#ifdef _WIN32
        run(argv[1], file.path(), Backend::io_ring);
        run(argv[1], file.path(), Backend::iocp);
#else
        run(argv[1], file.path(), Backend::posix);
#endif
        file.remove();
        CHECK(!std::filesystem::exists(file.path()));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

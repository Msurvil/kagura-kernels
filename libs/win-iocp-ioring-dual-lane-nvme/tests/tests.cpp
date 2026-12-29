// SPDX-License-Identifier: MIT
#include "file.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

namespace audit {
void reset() noexcept;
std::size_t allocations() noexcept;
}

namespace {
using namespace nvme;
using namespace support;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
constexpr auto demand = Lane::Demand;
constexpr auto prefetch = Lane::Prefetch;
constexpr auto file_size = 16 * MiB;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #condition); } while (false)

std::uint32_t crc32c(std::span<const std::byte> data) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> entries{};
        for (std::uint32_t i = 0; i < entries.size(); ++i) {
            auto v = i;
            for (int bit = 0; bit < 8; ++bit) v = (v >> 1) ^ ((v & 1) ? 0x82f63b78u : 0u);
            entries[i] = v;
        }
        return entries;
    }();
    auto crc = UINT32_MAX;
    for (auto b : data) crc = (crc >> 8) ^ table[(crc ^ std::to_integer<unsigned>(b)) & 255u];
    return ~crc;
}

struct Chunk {
    std::uint64_t id;
    std::uint32_t index;
    std::uint64_t offset;
    std::uint32_t bytes;
    std::byte* data;
    std::uint32_t crc;
};

struct Trace : Handler {
    std::array<Chunk, 128> events{};
    std::atomic<unsigned> chunks{0};
    std::atomic<unsigned> done{0};
    std::atomic<bool> hold{false};
    bool checksum = false;
    bool late = false;
    std::uint64_t last_id = 0;
    Result result{};

    void on_chunk(std::uint64_t id, std::uint32_t index, std::uint64_t offset,
                  std::uint32_t bytes, std::byte* data) noexcept override {
        const auto n = chunks.load();
        if (done.load()) late = true;
        if (n < events.size())
            events[n] = {id, index, offset, bytes, data, checksum ? crc32c({data, bytes}) : 0u};
        ++chunks;
        while (hold.load()) std::this_thread::sleep_for(100us);
    }

    void on_done(std::uint64_t id, Result r) noexcept override {
        last_id = id;
        result = r;
        ++done;
    }

    void verify(const Request& req, std::size_t chunk_size, bool ordered = false) const {
        CHECK(done == 1 && last_id == req.id && !late);
        CHECK(result.status == Status::success && result.bytes == req.buffer.size());
        CHECK(chunks == (req.buffer.size() + chunk_size - 1) / chunk_size);
        CHECK(chunks <= events.size());
        std::array<bool, 128> seen{};
        for (unsigned i = 0; i < chunks; ++i) {
            const auto& e = events[i];
            CHECK(e.id == req.id && e.index < chunks && !seen[e.index]);
            seen[e.index] = true;
            if (ordered) CHECK(e.index == i);
            const auto pos = e.index * chunk_size;
            CHECK(e.offset == req.offset + pos && e.data == req.buffer.data() + pos);
            CHECK(e.bytes == std::min(chunk_size, req.buffer.size() - pos));
            if (checksum) CHECK(e.crc == crc32c(req.buffer.subspan(pos, e.bytes)));
        }
    }
};

struct Fixture {
    TemporaryFile file{std::filesystem::temp_directory_path(), file_size};
    AlignedBuffer fg{12 * MiB};
    AlignedBuffer bg{12 * MiB};
    std::array<Trace, 16> traces{};
    Options options;
    std::unique_ptr<Reader> reader;

    explicit Fixture(Options o) : options(o),
        reader(std::make_unique<Reader>(file.path(), fg.span(), bg.span(), o)) {}

    Request request(Lane lane, std::size_t n, std::size_t length, std::size_t pos = 0) {
        auto region = lane == demand ? fg.span() : bg.span();
        return {100 + n, 3 * alignment, region.subspan(pos, length), &traces[n],
                lane == demand ? 0 : reader->prefetch_generation()};
    }

    void accept(Lane lane, const Request& req) {
        CHECK(reader->submit(lane, req) == Submit::accepted);
    }
};

template<class Predicate>
void eventually(Predicate ready) {
    const auto deadline = Clock::now() + 5s;
    while (!ready()) {
        CHECK(Clock::now() < deadline);
        std::this_thread::sleep_for(100us);
    }
}

// Deliberately stall just one poller. Always release it on assertion failure.
struct Gate {
    explicit Gate(Trace& t) : trace(t) { trace.hold = true; }
    ~Gate() { release(); }
    void entered() const { eventually([this] { return trace.chunks != 0; }); }
    void release() { trace.hold = false; }
    Trace& trace;
};

void backend_test(Fixture& f) {
    auto req = f.request(demand, 0, alignment);
    f.accept(demand, req);
    f.reader->wait_idle(demand);
    f.traces[0].verify(req, f.options.chunk_size);
}

void alignment_test(Fixture& f) {
    auto req = f.request(demand, 0, alignment);
    auto invalid = [&](auto offset, auto buffer) {
        auto r = req;
        r.offset = offset;
        r.buffer = buffer;
        CHECK(f.reader->submit(demand, r) == Submit::invalid);
    };
    invalid(1, req.buffer);
    invalid(UINT64_MAX - alignment + 1, req.buffer);
    invalid(0, req.buffer.first(0));
    invalid(0, req.buffer.first(2048));
    invalid(0, f.fg.span().subspan(1, alignment));
    invalid(0, f.bg.span().first(alignment));
    req.handler = nullptr;
    CHECK(f.reader->submit(demand, req) == Submit::invalid);
    CHECK(f.traces[0].done == 0 && f.traces[0].chunks == 0);
    backend_test(f);
}

void configuration_test(Fixture& f) {
    auto reject = [&](Options o, auto a, auto b) {
        try { Reader r(f.file.path(), a, b, o); }
        catch (const std::invalid_argument&) { return; }
        CHECK(false);
    };
    auto a = f.fg.span(), b = f.bg.span();
    reject(f.options, a, a.last(alignment));
    reject(f.options, a.subspan(1, alignment), b);
    reject(f.options, a.first(0), b);
    for (auto size : {0u, 1u, 4097u}) {
        auto o = f.options;
        o.chunk_size = size;
        reject(o, a, b);
    }
    auto o = f.options;
    o.queue_depth = 0;
    reject(o, a, b);
    o.queue_depth = 257;
    reject(o, a, b);
    o.queue_depth = 1;
    o.max_requests = 0;
    reject(o, a, b);
}

void crc_test(Fixture& f) {
    CHECK(crc32c(std::as_bytes(std::span{"123456789", 9})) == 0xe3069283u);
    CHECK(f.options.chunk_size == 512 * KiB && f.options.queue_depth == 16);
    auto fg = f.request(demand, 0, 10 * MiB, alignment);
    auto bg = f.request(prefetch, 1, 7 * MiB, 2 * alignment);
    bg.offset = 8 * MiB;
    f.traces[0].checksum = f.traces[1].checksum = true;
    f.accept(demand, fg);
    f.accept(prefetch, bg);
    f.reader->wait_idle(demand);
    f.reader->wait_idle(prefetch);
    f.traces[0].verify(fg, f.options.chunk_size);
    f.traces[1].verify(bg, f.options.chunk_size);
    for (const auto& req : {fg, bg}) {
        AlignedBuffer expected(req.buffer.size());
        pattern(expected.span(), req.offset);
        CHECK(crc32c(expected.span()) == crc32c(req.buffer));
        CHECK(std::memcmp(expected.span().data(), req.buffer.data(), req.buffer.size()) == 0);
    }
}

void streaming_test(Fixture& f) {
    auto req = f.request(demand, 0, 7 * MiB);
    auto& t = f.traces[0];
    Gate gate(t);
    std::fill(req.buffer.begin(), req.buffer.end(), std::byte{0x55});
    f.accept(demand, req);
    gate.entered();
    CHECK(t.chunks == 1 && !t.done);
    // At depth one the next chunk cannot be issued until this callback returns.
    CHECK(req.buffer[f.options.chunk_size] == std::byte{0x55});
    gate.release();
    f.reader->wait_idle(demand);
    t.verify(req, f.options.chunk_size, true);
}

void tail_test(Fixture& f) {
    auto req = f.request(demand, 0, 7 * MiB + alignment);
    f.accept(demand, req);
    f.reader->wait_idle(demand);
    f.traces[0].verify(req, 128 * KiB);
}

void eof_test(Fixture& f) {
    auto req = f.request(demand, 0, 2 * alignment);
    req.offset = file_size - alignment;
    f.accept(demand, req);
    f.reader->wait_idle(demand);
    auto& t = f.traces[0];
    CHECK(t.done == 1 && !t.chunks && !t.result.bytes);
    CHECK(t.result.status == Status::short_read || t.result.status == Status::io_error);
    auto next = f.request(demand, 1, alignment);
    f.accept(demand, next);
    f.reader->wait_idle(demand);
    f.traces[1].verify(next, f.options.chunk_size);
}

void cancellation_test(Fixture& f) {
    auto first = f.request(prefetch, 0, 10 * MiB);
    auto pending = f.request(prefetch, 1, MiB, 10 * MiB);
    auto& t = f.traces[0];
    Gate gate(t);
    f.accept(prefetch, first);
    f.accept(prefetch, pending);
    gate.entered();
    const auto start = Clock::now();
    const auto generation = f.reader->cancel_prefetch();
    const auto elapsed = Clock::now() - start;
    CHECK(generation == first.generation + 1 && elapsed < 100ms);
    CHECK(f.reader->submit(prefetch, pending) == Submit::stale);
    auto fresh = f.request(prefetch, 2, MiB, 11 * MiB);
    f.accept(prefetch, fresh);
    gate.release();
    f.reader->wait_idle(prefetch);
    CHECK(t.chunks == 1 && t.done == 1 && t.result.status == Status::cancelled);
    CHECK(t.result.bytes == f.options.chunk_size);
    CHECK(f.traces[1].done == 1 && !f.traces[1].chunks);
    CHECK(f.traces[1].result.status == Status::cancelled);
    f.traces[2].verify(fresh, f.options.chunk_size);
    std::cout << "cancel returned in " << std::chrono::duration<double, std::micro>(elapsed).count()
              << " us, drained in " << std::chrono::duration<double, std::micro>(Clock::now() - start).count()
              << " us\n";
}

void reuse_test(Fixture& f) {
    struct CancelFirst final : Trace {
        Reader* reader = nullptr;
        void on_chunk(std::uint64_t id, std::uint32_t index, std::uint64_t offset,
                      std::uint32_t bytes, std::byte* data) noexcept override {
            Trace::on_chunk(id, index, offset, bytes, data);
            if (chunks == 1) reader->cancel_prefetch();
        }
    };
    for (unsigned i = 0; i < 16; ++i) {
        CancelFirst handler;
        handler.reader = f.reader.get();
        auto req = f.request(prefetch, 0, 7 * MiB);
        req.handler = &handler;
        req.id = i;
        f.accept(prefetch, req);
        f.reader->wait_idle(prefetch);
        CHECK(handler.chunks == 1 && handler.done == 1 && handler.last_id == i);
        CHECK(handler.result.status == Status::cancelled);
        CHECK(handler.result.bytes == f.options.chunk_size);
        CHECK(f.reader->prefetch_generation() == req.generation + 1);
    }
    auto req = f.request(prefetch, 0, 7 * MiB);
    f.accept(prefetch, req);
    f.reader->wait_idle(prefetch);
    f.traces[0].verify(req, f.options.chunk_size);
}

void isolation_test(Fixture& f) {
    Gate gate(f.traces[0]);
    f.accept(prefetch, f.request(prefetch, 0, 10 * MiB));
    gate.entered();
    auto foreground = f.request(demand, 1, 7 * MiB);
    f.accept(demand, foreground);
    eventually([&] { return f.traces[1].done == 1; });
    CHECK(!f.traces[0].done);
    f.traces[1].verify(foreground, f.options.chunk_size);
    gate.release();
    f.reader->wait_idle(prefetch);
}

void saturation_test(Fixture& f) {
    std::atomic<unsigned> cycles{0};
    std::atomic<bool> failed{false};
    std::jthread producer([&](std::stop_token stop) {
        auto background = f.request(prefetch, 0, 10 * MiB);
        while (!stop.stop_requested()) {
            if (f.reader->submit(prefetch, background) != Submit::accepted) {
                failed = true;
                return;
            }
            f.reader->wait_idle(prefetch);
            if (f.traces[0].result.status != Status::success) failed = true;
            ++cycles;
        }
    });
    eventually([&] { return cycles.load() >= 1; });
    const auto start = Clock::now();
    auto foreground = f.request(demand, 1, 64 * KiB);
    auto worst = Clock::duration::zero();
    for (unsigned i = 0; i < 96; ++i) {
        foreground.offset = (i * 37u % 250u) * 64 * KiB;
        const auto before = Clock::now();
        f.accept(demand, foreground);
        f.reader->wait_idle(demand);
        worst = std::max(worst, Clock::now() - before);
        CHECK(f.traces[1].result.status == Status::success);
    }
    producer.request_stop();
    producer.join();
    CHECK(!failed && cycles >= 2 && f.traces[1].done == 96 && f.traces[1].chunks == 96);
    CHECK(worst < 5s);
    std::cout << cycles << " background reads, 96 demand reads in "
              << std::chrono::duration<double, std::milli>(Clock::now() - start).count()
              << " ms, max " << std::chrono::duration<double, std::milli>(worst).count() << " ms\n";
}

void backpressure_test(Fixture& f) {
    Gate gate(f.traces[0]);
    f.accept(demand, f.request(demand, 0, MiB));
    gate.entered();
    f.accept(demand, f.request(demand, 1, MiB, MiB));
    auto next = f.request(demand, 2, MiB, 2 * MiB);
    CHECK(f.reader->submit(demand, next) == Submit::full);
    gate.release();
    f.reader->wait_idle(demand);
    f.accept(demand, next);
    f.reader->wait_idle(demand);
    f.traces[2].verify(next, f.options.chunk_size);
}

void concurrent_test(Fixture& f) {
    std::atomic<unsigned> accepted{0};
    std::vector<std::jthread> threads;
    for (std::size_t i = 0; i < 16; ++i) {
        threads.emplace_back([&, i] {
            auto req = f.request(demand, i, 512 * KiB, i * 512 * KiB);
            req.offset = req.buffer.size() * i;
            if (f.reader->submit(demand, req) == Submit::accepted) ++accepted;
        });
    }
    threads.clear();
    f.reader->wait_idle(demand);
    CHECK(accepted == 16);
    for (std::size_t i = 0; i < 16; ++i) {
        auto req = f.request(demand, i, 512 * KiB, i * 512 * KiB);
        req.offset = req.buffer.size() * i;
        f.traces[i].verify(req, f.options.chunk_size);
    }
}

void allocation_test(Fixture& f) {
    for (const auto lane : {demand, prefetch}) {
        const auto req = f.request(lane, lane == demand ? 0 : 1, alignment);
        f.accept(lane, req);
        f.reader->wait_idle(lane);
        audit::reset();
        for (unsigned i = 0; i < 100; ++i) {
            f.accept(lane, req);
            f.reader->wait_idle(lane);
        }
        CHECK(audit::allocations() == 0);
    }
}

void shutdown_test(Fixture& f) {
    auto fg = f.request(demand, 0, 10 * MiB);
    f.accept(demand, fg);
    f.accept(prefetch, f.request(prefetch, 1, 7 * MiB));
    f.reader.reset();
    f.traces[0].verify(fg, f.options.chunk_size);
    CHECK(f.traces[1].done == 1 && !f.traces[1].late);
    const auto status = f.traces[1].result.status;
    CHECK(status == Status::success || status == Status::cancelled);
}

struct Case { std::string_view name; void (*run)(Fixture&); };
constexpr Case cases[] = {
    {"backend", backend_test}, {"alignment", alignment_test}, {"configuration", configuration_test},
    {"crc32c", crc_test}, {"streaming", streaming_test}, {"tail", tail_test},
    {"eof", eof_test}, {"cancellation", cancellation_test}, {"reuse", reuse_test},
    {"isolation", isolation_test},
    {"saturation", saturation_test}, {"backpressure", backpressure_test},
    {"concurrent", concurrent_test}, {"allocations", allocation_test}, {"shutdown", shutdown_test}
};
} // namespace

int main(int argc, char** argv) try {
    CHECK(argc == 3);
    const std::string_view backend = argv[1], name = argv[2];
    Options options;
    if (backend == "IoRing") options.backend = Backend::IoRing;
    else if (backend == "IOCP") options.backend = Backend::IOCP;
    else CHECK(backend == "PosixFallback");
    if (name == "reuse") options.queue_depth = 12;
    if (name == "streaming") options.queue_depth = 1;
    if (name == "tail" || name == "concurrent") options.chunk_size = 128 * KiB;
    if (name == "backpressure") options.max_requests = 2;

    Fixture fixture(options);
    const auto actual = fixture.reader->backend();
    if (options.backend == Backend::IoRing && actual == Backend::IOCP) {
        std::cout << "IoRing unavailable, selected IOCP\n";
        if (name != "backend") return 77;
    } else CHECK(actual == options.backend);
    for (auto test : cases) {
        if (test.name == name) {
            test.run(fixture);
            return 0;
        }
    }
    throw std::runtime_error("unknown test");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

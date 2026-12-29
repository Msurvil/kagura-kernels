#include "state.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace expert_io {

detail::State::State(Options config) : options(config), actual(config.backend) {
    const auto depth = config.queue_depth;
    const auto split = config.split_chunks;
    const auto bytes = config.max_read_bytes;
    if (!depth || depth > max_depth || (split != 1 && split != 2 && split != 4)
        || bytes % sector || bytes < split * sector
        || bytes > std::numeric_limits<std::size_t>::max() / depth) {
        throw std::invalid_argument("invalid queue depth, split count, or slot size");
    }
    const auto total = static_cast<std::size_t>(depth) * bytes;
#ifdef _WIN32
    pool = static_cast<std::byte*>(VirtualAlloc(nullptr, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!pool) throw std::bad_alloc();
#else
    void* storage{};
    if (posix_memalign(&storage, sector, total) != 0) throw std::bad_alloc();
    pool = static_cast<std::byte*>(storage);
#endif
}

detail::State::~State() {
#ifdef _WIN32
    VirtualFree(pool, 0, MEM_RELEASE);
#else
    std::free(pool);
#endif
}

Reader::Reader(const std::filesystem::path& file, Options options)
    : state_(detail::open_reader(file, options)) {}

Reader::~Reader() {
    if (busy()) {
        cancel();
        state_->drain();
    }
}

Backend Reader::backend() const noexcept { return state_->actual; }
std::uint32_t Reader::fallback_error() const noexcept { return state_->fallback_error; }
bool Reader::busy() const noexcept { return state_->batch_size != 0; }
std::uint64_t Reader::io_calls() const noexcept { return state_->last_calls; }

std::string_view Reader::backend_name() const noexcept {
    switch (backend()) {
    case Backend::io_ring: return "IoRing";
    case Backend::iocp: return fallback_error() ? "IOCP (fallback)" : "IOCP";
    default: return "POSIX pread";
    }
}

void Reader::submit(std::span<const Request> batch) {
    auto& s = *state_;
    if (busy()) throw std::logic_error("batch already outstanding");
    if (batch.empty() || batch.size() > s.options.queue_depth)
        throw std::invalid_argument("empty or oversized batch");
    const auto split = s.options.split_chunks;
    for (const auto& [offset, length] : batch) {
        if (offset % sector || length % sector || length < split * sector
            || length > s.options.max_read_bytes || offset > s.file_size
            || length > s.file_size - offset) {
            throw std::invalid_argument("invalid alignment, length, or file range");
        }
    }

    s.cancelling = false;
    s.calls = 0;
    s.batch_size = static_cast<std::uint32_t>(batch.size());
    s.chunk_count = 0;
    for (std::uint32_t i = 0; i < s.batch_size; ++i) {
        const auto [offset, length] = batch[i];
        s.results[i] = {Status::complete, {s.buffer(i), length}, 0};
        // Distribute whole sectors, including remainders, into adjacent destinations.
        const auto sectors = length / sector;
        std::uint32_t displacement = 0;
        for (std::uint32_t j = 0; j < split; ++j) {
            const auto bytes = (sectors / split + (j < sectors % split)) * sector;
            s.chunks[s.chunk_count++] = {offset + displacement, bytes, i, displacement};
            displacement += bytes;
        }
    }
    s.start();
}

void Reader::cancel() noexcept {
    if (busy() && !state_->cancelling) {
        state_->cancelling = true;
        state_->cancel();
    }
}

std::span<const Result> Reader::wait() {
    if (!busy()) throw std::logic_error("no outstanding batch");
    auto& s = *state_;
    s.drain();
    for (std::uint32_t i = 0; i < s.chunk_count; ++i) {
        const auto& chunk = s.chunks[i];
        auto& result = s.results[chunk.slot];
        // A transfer error takes precedence over short reads and cancellation.
        if (chunk.status > result.status) result = {chunk.status, {}, chunk.error};
    }
    s.last_calls = s.calls;
    const auto count = s.batch_size;
    s.batch_size = 0;
    return {s.results.data(), count};
}

} // namespace expert_io

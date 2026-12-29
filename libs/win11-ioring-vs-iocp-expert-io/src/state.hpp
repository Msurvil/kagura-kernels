#pragma once

#include <expert_io/reader.hpp>

#include <array>

namespace expert_io::detail {

inline constexpr std::uint32_t max_chunks = 4 * max_depth;

struct Chunk {
    std::uint64_t offset;
    std::uint32_t length;
    std::uint32_t slot;
    std::uint32_t displacement;
    Status status = Status::complete;
    std::uint32_t error = 0;
};

struct State {
    explicit State(Options options);
    virtual ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    virtual void start() noexcept = 0;
    virtual void cancel() noexcept = 0;
    virtual void drain() noexcept = 0;

    std::byte* buffer(std::uint32_t slot) const noexcept {
        return pool + static_cast<std::size_t>(slot) * options.max_read_bytes;
    }
    std::byte* destination(const Chunk& chunk) const noexcept {
        return buffer(chunk.slot) + chunk.displacement;
    }

    const Options options;
    Backend actual;
    std::uint32_t fallback_error{};
    std::uint64_t file_size{};
    std::byte* pool{};
    std::array<Chunk, max_chunks> chunks{};
    std::array<Result, max_depth> results{};
    std::uint32_t batch_size{};
    std::uint32_t chunk_count{};
    bool cancelling{};
    std::uint64_t calls{};
    std::uint64_t last_calls{};
};

std::unique_ptr<State> open_reader(const std::filesystem::path& path, Options options);

} // namespace expert_io::detail

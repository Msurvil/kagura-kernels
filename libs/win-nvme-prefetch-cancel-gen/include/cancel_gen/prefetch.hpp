#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace cancel_gen {

struct Config {
    std::uint32_t capacity = 32;
    std::uint32_t slot_bytes = 65536;
    std::uint64_t initial_generation = 0;
};

struct Request {
    std::uint32_t layer_id;
    std::uint64_t generation;
    std::uint64_t offset;
    std::uint32_t bytes;
    bool operator==(const Request&) const = default;
};

struct Ticket {
    std::uint32_t index{};
    std::uint64_t sequence{};
    bool operator==(const Ticket&) const = default;
};

struct Completion {
    Request request{};
    Ticket ticket{};
    std::uint32_t bytes{};
    std::uint32_t error{}; // Zero on success, including short reads at EOF.
};

enum class Submit { accepted, stale, full, invalid };
enum class Receive { ready, empty, too_short };

struct Statistics {
    std::uint64_t submitted{};
    std::uint64_t completed_useful{};
    std::uint64_t canceled_before_start{};
    std::uint64_t canceled_in_flight{};
    std::uint64_t late_completions_discarded{};
    std::uint64_t wasted_bytes_saved{};
    std::uint64_t failed{};
    std::uint64_t cancel_attempts{};
    std::uint64_t cancel_not_found{};
    std::uint64_t cancel_errors{};
    std::uint32_t available{}, queued{}, in_flight{}, quarantined{}, ready{};
};

class Prefetcher {
public:
    Prefetcher(Config config, const std::filesystem::path& file);
    ~Prefetcher();
    Prefetcher(const Prefetcher&) = delete;
    Prefetcher& operator=(const Prefetcher&) = delete;

    std::uint64_t generation() const noexcept;
    // Only strictly increasing generations are accepted. Never waits for I/O.
    bool advance_generation(std::uint64_t new_gen) noexcept;
    Submit submit(Request request, Ticket* ticket = nullptr);
    // On too_short, reports the required byte count in result and retains the slot.
    Receive try_receive(std::span<std::byte> destination, Completion& result);
    Statistics statistics() const;

private:
    friend class Mock;
    explicit Prefetcher(Config config);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cancel_gen

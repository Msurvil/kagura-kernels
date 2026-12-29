#pragma once

#include "prefetch.hpp"

namespace cancel_gen {

// Manual completion port. Source memory must remain valid and immutable.
class Mock {
public:
    enum class Outcome { automatic, success, aborted, failure };

    Mock(Config config, std::span<const std::byte> source);
    Prefetcher io;

    // Sweep stale work and issue the remaining queued requests.
    void dispatch();
    // Queue one completion without releasing its buffer. A forced success models
    // a read that beats cancellation. An abort may include a transferred prefix.
    bool post(Ticket ticket, Outcome outcome = Outcome::automatic,
              std::uint32_t partial_bytes = 0);
    std::size_t drain(std::size_t limit = static_cast<std::size_t>(-1));

private:
    std::span<const std::byte> source_;
};

} // namespace cancel_gen

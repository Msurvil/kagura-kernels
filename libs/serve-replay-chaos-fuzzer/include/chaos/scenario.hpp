#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace chaos {

using Tick = std::uint32_t;
inline constexpr std::size_t max_requests = 1U << 20;
inline constexpr std::uint32_t tiny_tokens = 32;
inline constexpr std::uint32_t huge_tokens = 32'768;
inline constexpr std::uint32_t stream_tokens = 16;
inline constexpr Tick max_interval = 64;
inline constexpr Tick max_arrival = UINT32_MAX - (stream_tokens + 1) * max_interval;

enum class Arrivals { mixed, poisson, simultaneous };
enum class Kind { stream, disconnect, drip, timeout, bad_json, bad_http, bad_sse, count };
enum class Fault { none, slot_leak, page_leak, fd_leak, wrong_error, cross_client, count };

struct Injection {
    Fault fault = Fault::none;
    std::uint32_t target = 0;  // Zero selects the first eligible client.
    bool operator==(const Injection&) const = default;
};

// One event schedules an entire client. Times are absolute across subset replay.
struct Event {
    std::uint32_t id = 1;
    Tick at = 0;
    std::uint32_t tokens = tiny_tokens;
    Kind kind = Kind::stream;
    Tick read_every = 1;
    std::uint32_t trigger = 1;  // Frame for disconnect/bad_sse or ticks for timeout.
    std::uint32_t mutation = 0;
    bool operator==(const Event&) const = default;
};

struct Script {
    std::uint64_t seed = 0;
    std::vector<Event> events;
    Injection injection;
    bool operator==(const Script&) const = default;
};

std::string_view name(Kind kind);
std::string_view name(Fault fault);
Fault parse_fault(std::string_view text);
void validate(std::span<const Event> events, Injection injection = {});

class ChaosScenarioGenerator {
public:
    explicit ChaosScenarioGenerator(std::uint64_t seed, Arrivals arrivals = Arrivals::mixed);
    void fill(std::span<Event> events) const;
    Script generate(std::size_t count, Injection injection = {}) const;

private:
    std::uint64_t seed_;
    Arrivals arrivals_;
};

} // namespace chaos

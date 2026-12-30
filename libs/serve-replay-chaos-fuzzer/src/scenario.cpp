#include "chaos/scenario.hpp"

#include <array>
#include <stdexcept>

namespace chaos {
namespace {

constexpr std::array<std::string_view, static_cast<std::size_t>(Kind::count)> kinds{
    "stream", "disconnect", "drip", "timeout", "bad_json", "bad_http", "bad_sse"};
constexpr std::array<std::string_view, static_cast<std::size_t>(Fault::count)> faults{
    "none", "slot_leak", "page_leak", "fd_leak", "wrong_error", "cross_client"};

// Unsigned operations give the same bit stream on all supported hosts.
struct Random {
    std::uint64_t state;
    std::uint32_t next() noexcept {
        auto z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::uint32_t>((z ^ (z >> 31)) >> 32);
    }

    std::uint32_t below(std::uint32_t limit) noexcept {
        return static_cast<std::uint32_t>((std::uint64_t{next()} * limit) >> 32);
    }

    // Poisson(4) count per tick. Stop when the product of uniforms first
    // reaches exp(-4). The threshold and products use 32 fractional bits.
    std::uint32_t poisson() noexcept {
        constexpr std::uint64_t threshold = 78'665'070;
        std::uint64_t product = next();
        std::uint32_t count = 0;
        while (product > threshold) {
            product = (product * next()) >> 32;
            ++count;
        }
        return count;
    }
};

void check_size(std::size_t count) {
    if (count > max_requests) {
        throw std::length_error("too many requests");
    }
}

} // namespace

std::string_view name(Kind kind) { return kinds.at(static_cast<std::size_t>(kind)); }
std::string_view name(Fault fault) { return faults.at(static_cast<std::size_t>(fault)); }

Fault parse_fault(std::string_view text) {
    for (std::size_t i = 0; i < faults.size(); ++i) {
        if (text == faults[i]) {
            return static_cast<Fault>(i);
        }
    }
    throw std::invalid_argument("unknown fault");
}

void validate(std::span<const Event> events, Injection injection) {
    check_size(events.size());
    if (static_cast<std::size_t>(injection.fault) >= faults.size() ||
        (injection.fault == Fault::none && injection.target != 0)) {
        throw std::invalid_argument("invalid injection");
    }
    Tick last_at = 0;
    std::uint32_t last_id = 0;
    for (const auto& e : events) {
        if (e.id <= last_id || e.at < last_at || e.at > max_arrival ||
            (e.tokens != tiny_tokens && e.tokens != huge_tokens) ||
            static_cast<std::size_t>(e.kind) >= kinds.size() ||
            e.read_every == 0 || e.read_every > max_interval ||
            (e.kind == Kind::drip && e.read_every == 1) ||
            e.trigger == 0 || e.trigger >= stream_tokens || e.mutation > 2) {
            throw std::invalid_argument("invalid event or script order");
        }
        last_at = e.at;
        last_id = e.id;
    }
}

ChaosScenarioGenerator::ChaosScenarioGenerator(std::uint64_t seed, Arrivals arrivals)
    : seed_(seed), arrivals_(arrivals) {
    if (arrivals != Arrivals::mixed && arrivals != Arrivals::poisson &&
        arrivals != Arrivals::simultaneous) {
        throw std::invalid_argument("invalid arrival pattern");
    }
}

void ChaosScenarioGenerator::fill(std::span<Event> events) const {
    check_size(events.size());
    Random clock{seed_};
    Random clients{seed_ ^ 0xd384f2d6b119bea5ULL};
    Tick at = 0;
    std::uint32_t remaining = 0;
    std::uint32_t id = 0;
    for (auto& e : events) {
        if (arrivals_ != Arrivals::simultaneous) {
            while (remaining == 0) {
                remaining = arrivals_ == Arrivals::mixed && clock.below(8) == 0
                    ? 16 + clock.below(48) : clock.poisson();
                if (remaining == 0) {
                    ++at;
                }
            }
            --remaining;
        }
        e.id = ++id;
        e.at = at;
        e.tokens = clients.below(8) == 0 ? huge_tokens : tiny_tokens;
        const auto roll = clients.below(100);
        e.kind = roll < 30 ? Kind::stream : roll < 48 ? Kind::disconnect :
                 roll < 64 ? Kind::drip : roll < 76 ? Kind::timeout :
                 roll < 84 ? Kind::bad_json : roll < 92 ? Kind::bad_http : Kind::bad_sse;
        e.trigger = 1 + clients.below(stream_tokens - 1);
        e.mutation = clients.below(3);
        const auto interval = 3 + clients.below(12);
        const bool slow = e.kind == Kind::drip ||
            ((e.kind == Kind::disconnect || e.kind == Kind::bad_sse) && clients.below(4) == 0);
        e.read_every = e.kind == Kind::timeout ? e.trigger + 1 : slow ? interval : 1;
        if (remaining == 0 && arrivals_ != Arrivals::simultaneous) {
            ++at;
        }
    }
}

Script ChaosScenarioGenerator::generate(std::size_t count, Injection injection) const {
    check_size(count);
    validate({}, injection);
    Script script{seed_, std::vector<Event>(count), injection};
    fill(script.events);
    return script;
}

} // namespace chaos

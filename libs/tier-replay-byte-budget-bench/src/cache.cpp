#include "tier_replay/cache.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tier_replay {
namespace {


constexpr double kEpsilon = 1e-12;

} // namespace

LRU::LRU(std::uint64_t byte_budget) : budget_(byte_budget) { index_.reserve(256); }
const char* LRU::name() const noexcept { return "LRU"; }
std::uint64_t LRU::used_bytes() const noexcept { return used_; }
std::uint64_t LRU::byte_budget() const noexcept { return budget_; }
std::size_t LRU::trim_for(std::uint64_t incoming) {
    std::size_t evicted = 0;
    while (used_ + incoming > budget_ && !lru_.empty()) {
        const auto it = std::prev(lru_.end());
        used_ -= it->bytes;
        index_.erase(it->key);
        lru_.pop_back();
        ++evicted;
    }
    return evicted;
}
AccessResult LRU::access(const Request& request, std::size_t) {
    const auto found = index_.find(request.key);
    if (found != index_.end()) {
        lru_.splice(lru_.begin(), lru_, found->second);
        return {true, 0};
    }
    if (request.bytes > budget_) return {false, 0};
    const auto evicted = trim_for(request.bytes);
    lru_.push_front({request.key, request.bytes});
    index_[request.key] = lru_.begin();
    used_ += request.bytes;
    return {false, evicted};
}

SLRU::SLRU(std::uint64_t byte_budget, std::uint64_t protected_budget)
    : budget_(byte_budget),
      protected_budget_(protected_budget == 0 ? byte_budget / 2 : protected_budget) {
    protected_budget_ = std::min(protected_budget_, budget_);
    index_.reserve(256);
}
const char* SLRU::name() const noexcept { return "SLRU"; }
std::uint64_t SLRU::used_bytes() const noexcept { return used_; }
std::uint64_t SLRU::byte_budget() const noexcept { return budget_; }
void SLRU::rebalance_protected() {
    while (protected_used_ > protected_budget_ && !protected_.empty()) {
        auto it = std::prev(protected_.end());
        const auto key = it->key;
        const auto bytes = it->bytes;
        probationary_.splice(probationary_.begin(), protected_, it);
        protected_used_ -= bytes;
        index_[key] = {Segment::Probationary, probationary_.begin()};
    }
}
std::size_t SLRU::trim_for(std::uint64_t incoming) {
    std::size_t evicted = 0;
    while (used_ + incoming > budget_) {
        if (!probationary_.empty()) {
            const auto it = std::prev(probationary_.end());
            used_ -= it->bytes;
            index_.erase(it->key);
            probationary_.pop_back();
        } else if (!protected_.empty()) {
            const auto it = std::prev(protected_.end());
            used_ -= it->bytes;
            protected_used_ -= it->bytes;
            index_.erase(it->key);
            protected_.pop_back();
        } else {
            break;
        }
        ++evicted;
    }
    return evicted;
}
AccessResult SLRU::access(const Request& request, std::size_t) {
    auto found = index_.find(request.key);
    if (found != index_.end()) {
        if (found->second.segment == Segment::Protected) {
            protected_.splice(protected_.begin(), protected_, found->second.iterator);
        } else {
            const auto it = found->second.iterator;
            protected_.splice(protected_.begin(), probationary_, it);
            found->second.segment = Segment::Protected;
            found->second.iterator = protected_.begin();
            protected_used_ += found->second.iterator->bytes;
            rebalance_protected();
        }
        return {true, 0};
    }
    if (request.bytes > budget_) return {false, 0};
    auto evicted = trim_for(request.bytes);
    probationary_.push_front({request.key, request.bytes});
    index_[request.key] = {Segment::Probationary, probationary_.begin()};
    used_ += request.bytes;
    return {false, evicted};
}

ARC::ARC(std::uint64_t byte_budget) : budget_(byte_budget) { resident_.reserve(256); ghost_b1_.reserve(256); ghost_b2_.reserve(256); }
const char* ARC::name() const noexcept { return "ARC"; }
std::uint64_t ARC::used_bytes() const noexcept { return used_; }
std::uint64_t ARC::byte_budget() const noexcept { return budget_; }
std::uint64_t ARC::target_bytes() const noexcept { return p_; }
void ARC::add_ghost(List& list, std::unordered_map<std::uint32_t, std::uint64_t>& map,
                    std::uint64_t& total, std::uint32_t key, std::uint64_t bytes) {
    auto old = map.find(key);
    if (old != map.end()) {
        total -= old->second;
        map.erase(old);
        for (auto it = list.begin(); it != list.end(); ++it) {
            if (it->key == key) { list.erase(it); break; }
        }
    }
    list.push_front({key, bytes});
    map[key] = bytes;
    total += bytes;
}
void ARC::trim_ghosts() {
    while (ghost_b1_bytes_ > budget_ && !b1_.empty()) {
        auto it = std::prev(b1_.end()); ghost_b1_bytes_ -= it->bytes; ghost_b1_.erase(it->key); b1_.pop_back();
    }
    while (ghost_b2_bytes_ > budget_ && !b2_.empty()) {
        auto it = std::prev(b2_.end()); ghost_b2_bytes_ -= it->bytes; ghost_b2_.erase(it->key); b2_.pop_back();
    }
}
std::size_t ARC::replace_until_fit(std::uint64_t incoming, bool prefer_t1) {
    std::size_t evicted = 0;
    while (used_ + incoming > budget_ && (!t1_.empty() || !t2_.empty())) {
        std::uint64_t t1_bytes = 0;
        for (const auto& entry : t1_) t1_bytes += entry.bytes;
        const bool choose_t1 = !t1_.empty() &&
            (t1_bytes > p_ || (prefer_t1 && t1_bytes == p_) || t2_.empty());
        List& source = choose_t1 ? t1_ : t2_;
        auto it = std::prev(source.end());
        const auto key = it->key;
        const auto bytes = it->bytes;
        resident_.erase(key);
        source.pop_back();
        used_ -= bytes;
        if (choose_t1) add_ghost(b1_, ghost_b1_, ghost_b1_bytes_, key, bytes);
        else add_ghost(b2_, ghost_b2_, ghost_b2_bytes_, key, bytes);
        ++evicted;
    }
    trim_ghosts();
    return evicted;
}
AccessResult ARC::access(const Request& request, std::size_t) {
    auto resident = resident_.find(request.key);
    if (resident != resident_.end()) {
        if (resident->second.segment == Segment::T1) {
            t2_.splice(t2_.begin(), t1_, resident->second.iterator);
            resident->second.segment = Segment::T2;
            resident->second.iterator = t2_.begin();
        } else {
            t2_.splice(t2_.begin(), t2_, resident->second.iterator);
        }
        return {true, 0};
    }
    if (request.bytes > budget_) return {false, 0};
    const auto b1 = ghost_b1_.find(request.key);
    const auto b2 = ghost_b2_.find(request.key);
    bool from_b1 = b1 != ghost_b1_.end();
    bool from_b2 = b2 != ghost_b2_.end();
    const std::uint64_t delta = std::max<std::uint64_t>(1, budget_ / 16);
    auto erase_ghost = [&](List& list, auto& map, std::uint64_t& total) {
        auto hit = map.find(request.key);
        if (hit == map.end()) return;
        total -= hit->second; map.erase(hit);
        for (auto it = list.begin(); it != list.end(); ++it) {
            if (it->key == request.key) { list.erase(it); break; }
        }
    };
    if (from_b1) {
        p_ = std::min(budget_, p_ + std::max(delta, ghost_b2_bytes_ / std::max<std::uint64_t>(1, ghost_b1_bytes_)));
        erase_ghost(b1_, ghost_b1_, ghost_b1_bytes_);
    } else if (from_b2) {
        const auto decrement = std::max(delta, ghost_b1_bytes_ / std::max<std::uint64_t>(1, ghost_b2_bytes_));
        p_ = decrement > p_ ? 0 : p_ - decrement;
        erase_ghost(b2_, ghost_b2_, ghost_b2_bytes_);
    }
    const auto evicted = replace_until_fit(request.bytes, from_b1 || !from_b2);
    if (from_b1 || from_b2) {
        t2_.push_front({request.key, request.bytes});
        resident_[request.key] = {Segment::T2, t2_.begin()};
    } else {
        t1_.push_front({request.key, request.bytes});
        resident_[request.key] = {Segment::T1, t1_.begin()};
    }
    used_ += request.bytes;
    return {false, evicted};
}

WTinyLFU::WTinyLFU(std::uint64_t byte_budget, std::uint64_t window_budget)
    : budget_(byte_budget),
      window_budget_(window_budget == 0 && byte_budget > 0 ? std::max<std::uint64_t>(1, byte_budget / 10) : window_budget) {
    window_budget_ = std::min(window_budget_, budget_);
    index_.reserve(256); frequency_.reserve(512);
}
const char* WTinyLFU::name() const noexcept { return "W-TinyLFU"; }
std::uint64_t WTinyLFU::used_bytes() const noexcept { return used_; }
std::uint64_t WTinyLFU::byte_budget() const noexcept { return budget_; }
std::uint64_t WTinyLFU::frequency(std::uint32_t key) const {
    const auto found = frequency_.find(key);
    return found == frequency_.end() ? 0 : found->second;
}
std::size_t WTinyLFU::trim_main_for(std::uint64_t incoming) {
    std::size_t evicted = 0;
    while (used_ + incoming > budget_ && !main_.empty()) {
        auto it = std::prev(main_.end());
        used_ -= it->bytes;
        index_.erase(it->key);
        main_.pop_back();
        ++evicted;
    }
    return evicted;
}
std::size_t WTinyLFU::trim_window() {
    std::size_t evicted = 0;
    while (window_used_ > window_budget_ && !window_.empty()) {
        auto candidate = std::prev(window_.end());
        const auto key = candidate->key;
        const auto bytes = candidate->bytes;
        const auto candidate_frequency = frequency(key);
        window_.pop_back();
        window_used_ -= bytes;
        index_.erase(key);
        if (main_.empty()) {
            main_.push_front({key, bytes});
            index_[key] = {Segment::Main, main_.begin()};
            ++evicted;
            continue;
        }
        auto victim = std::prev(main_.end());
        if (candidate_frequency < frequency(victim->key)) {
            used_ -= bytes;
            continue;
        }
        const auto needed = used_ > budget_ ? used_ - budget_ : 0;
        std::uint64_t freed = 0;
        while (freed < needed && !main_.empty()) {
            victim = std::prev(main_.end());
            if (candidate_frequency < frequency(victim->key)) break;
            freed += victim->bytes;
            used_ -= victim->bytes;
            index_.erase(victim->key);
            main_.pop_back();
            ++evicted;
        }
        if (freed < needed) {
            used_ -= bytes;
            continue;
        }
        main_.push_front({key, bytes});
        index_[key] = {Segment::Main, main_.begin()};
    }
    return evicted;
}
AccessResult WTinyLFU::access(const Request& request, std::size_t) {
    auto& count = frequency_[request.key];
    if (count != std::numeric_limits<std::uint64_t>::max()) ++count;
    auto found = index_.find(request.key);
    if (found != index_.end()) {
        if (found->second.segment == Segment::Window) window_.splice(window_.begin(), window_, found->second.iterator);
        else main_.splice(main_.begin(), main_, found->second.iterator);
        return {true, 0};
    }
    if (request.bytes > budget_) return {false, 0};
    window_.push_front({request.key, request.bytes});
    index_[request.key] = {Segment::Window, window_.begin()};
    used_ += request.bytes;
    window_used_ += request.bytes;
    const auto evicted = trim_window();
    if (used_ > budget_) {
        const auto extra = trim_main_for(0);
        return {false, evicted + extra};
    }
    return {false, evicted};
}

BeladyMIN::BeladyMIN(std::uint64_t byte_budget, const Trace& trace, BeladyMode mode)
    : budget_(byte_budget), mode_(mode), trace_(&trace) {
    resident_.reserve(256);
    occurrences_.reserve(256);
    for (std::size_t i = 0; i < trace.size(); ++i) occurrences_[trace[i].key].push_back(i);
}
const char* BeladyMIN::name() const noexcept { return mode_ == BeladyMode::FarthestNextUse ? "Belady-MIN" : "Belady-MIN-byte-normalized"; }
std::uint64_t BeladyMIN::used_bytes() const noexcept { return used_; }
std::uint64_t BeladyMIN::byte_budget() const noexcept { return budget_; }
BeladyMode BeladyMIN::mode() const noexcept { return mode_; }
bool BeladyMIN::should_evict(std::uint32_t candidate, std::uint32_t current, std::size_t position) const {
    const auto next_for = [&](std::uint32_t key) {
        const auto found = occurrences_.find(key);
        if (found == occurrences_.end()) return trace_->size();
        const auto it = std::upper_bound(found->second.begin(), found->second.end(), position);
        return it == found->second.end() ? trace_->size() : *it;
    };
    const auto candidate_next = next_for(candidate);
    const auto current_next = next_for(current);
    if (mode_ == BeladyMode::FarthestNextUse) {
        if (candidate_next != current_next) return candidate_next > current_next;
    } else {
        const auto cbytes = resident_.at(candidate).bytes;
        const auto obytes = resident_.at(current).bytes;
        const auto score = [&](std::size_t next_position, std::uint64_t bytes, double weight) {
            if (next_position == trace_->size()) return std::numeric_limits<double>::infinity();
            return static_cast<double>(next_position - position) * weight / static_cast<double>(std::max<std::uint64_t>(1, bytes));
        };
        const auto cs = score(candidate_next, cbytes, resident_.at(candidate).weight);
        const auto os = score(current_next, obytes, resident_.at(current).weight);
        if (std::fabs(cs - os) > kEpsilon) return cs > os;
    }
    return candidate > current;
}
std::size_t BeladyMIN::trim_for(const Request& request, std::size_t position) {
    std::size_t evicted = 0;
    while (used_ + request.bytes > budget_ && !resident_.empty()) {
        auto victim = resident_.begin();
        for (auto it = std::next(resident_.begin()); it != resident_.end(); ++it) {
            if (should_evict(it->first, victim->first, position)) victim = it;
        }
        used_ -= victim->second.bytes;
        resident_.erase(victim);
        ++evicted;
    }
    return evicted;
}
AccessResult BeladyMIN::access(const Request& request, std::size_t position) {
    if (resident_.find(request.key) != resident_.end()) return {true, 0};
    if (request.bytes > budget_) return {false, 0};
    const auto evicted = trim_for(request, position);
    resident_[request.key] = {request.bytes, request.weight};
    used_ += request.bytes;
    return {false, evicted};
}

double ReplayMetrics::hit_rate() const noexcept { return requests == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(requests); }
double ReplayMetrics::byte_hit_rate() const noexcept { return requested_bytes == 0 ? 0.0 : static_cast<double>(byte_hits) / static_cast<double>(requested_bytes); }
double ReplayMetrics::average_latency_seconds() const noexcept { return requests == 0 ? 0.0 : transfer_seconds / static_cast<double>(requests); }

ReplayResult replay(Policy& policy, const Trace& trace, TransferRates rates, bool record_usage) {
    if (rates.fast_gbps <= 0.0 || rates.slow_gbps <= 0.0) throw std::invalid_argument("transfer rates must be positive");
    ReplayResult result;
    if (record_usage) result.used_bytes_after_step.reserve(trace.size());
    for (std::size_t i = 0; i < trace.size(); ++i) {
        const auto& request = trace[i];
        const auto access = policy.access(request, i);
        ++result.metrics.requests;
        result.metrics.requested_bytes += request.bytes;
        if (access.hit) {
            ++result.metrics.hits;
            result.metrics.byte_hits += request.bytes;
            result.metrics.transfer_seconds += static_cast<double>(request.bytes) / (rates.fast_gbps * 1e9);
        } else {
            result.metrics.fetched_bytes += request.bytes;
            result.metrics.evictions += access.evictions;
            result.metrics.transfer_seconds += static_cast<double>(request.bytes) / (rates.slow_gbps * 1e9);
        }
        if (policy.used_bytes() > policy.byte_budget()) throw std::logic_error("policy exceeded byte budget");
        if (record_usage) result.used_bytes_after_step.push_back(policy.used_bytes());
    }
    return result;
}

} // namespace tier_replay

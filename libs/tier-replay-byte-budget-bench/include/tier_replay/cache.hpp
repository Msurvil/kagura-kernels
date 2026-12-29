#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tier_replay {

struct Request {
    std::uint32_t key{};
    std::uint64_t bytes{};
    double weight{1.0};
    friend bool operator==(const Request&, const Request&) = default;
};

using Trace = std::vector<Request>;

enum class BeladyMode { FarthestNextUse, ByteNormalized };

struct AccessResult {
    bool hit{};
    std::size_t evictions{};
};

class Policy {
public:
    virtual ~Policy() = default;
    virtual const char* name() const noexcept = 0;
    virtual AccessResult access(const Request& request, std::size_t position) = 0;
    virtual std::uint64_t used_bytes() const noexcept = 0;
    virtual std::uint64_t byte_budget() const noexcept = 0;
};

class LRU final : public Policy {
public:
    explicit LRU(std::uint64_t byte_budget);
    const char* name() const noexcept override;
    AccessResult access(const Request&, std::size_t position) override;
    std::uint64_t used_bytes() const noexcept override;
    std::uint64_t byte_budget() const noexcept override;

private:
    struct Entry { std::uint32_t key; std::uint64_t bytes; };
    using List = std::list<Entry>;
    std::uint64_t budget_{};
    std::uint64_t used_{};
    List lru_;
    std::unordered_map<std::uint32_t, List::iterator> index_;
    std::size_t trim_for(std::uint64_t incoming);
};

class SLRU final : public Policy {
public:
    explicit SLRU(std::uint64_t byte_budget, std::uint64_t protected_budget = 0);
    const char* name() const noexcept override;
    AccessResult access(const Request&, std::size_t position) override;
    std::uint64_t used_bytes() const noexcept override;
    std::uint64_t byte_budget() const noexcept override;

private:
    struct Entry { std::uint32_t key; std::uint64_t bytes; };
    using List = std::list<Entry>;
    enum class Segment { Probationary, Protected };
    struct Location { Segment segment; List::iterator iterator; };
    std::uint64_t budget_{};
    std::uint64_t protected_budget_{};
    std::uint64_t used_{};
    std::uint64_t protected_used_{};
    List probationary_;
    List protected_;
    std::unordered_map<std::uint32_t, Location> index_;
    void rebalance_protected();
    std::size_t trim_for(std::uint64_t incoming);
};

class ARC final : public Policy {
public:
    explicit ARC(std::uint64_t byte_budget);
    const char* name() const noexcept override;
    AccessResult access(const Request&, std::size_t position) override;
    std::uint64_t used_bytes() const noexcept override;
    std::uint64_t byte_budget() const noexcept override;
    std::uint64_t target_bytes() const noexcept;

private:
    struct Entry { std::uint32_t key; std::uint64_t bytes; };
    using List = std::list<Entry>;
    enum class Segment { T1, T2 };
    struct Location { Segment segment; List::iterator iterator; };
    std::uint64_t budget_{};
    std::uint64_t used_{};
    std::uint64_t p_{};
    List t1_, t2_, b1_, b2_;
    std::unordered_map<std::uint32_t, Location> resident_;
    std::unordered_map<std::uint32_t, std::uint64_t> ghost_b1_, ghost_b2_;
    std::uint64_t ghost_b1_bytes_{};
    std::uint64_t ghost_b2_bytes_{};
    void trim_ghosts();
    void move_to_t2(std::uint32_t key, std::uint64_t bytes, List::iterator from);
    std::size_t replace_until_fit(std::uint64_t incoming, bool prefer_t1);
    void add_ghost(List& list, std::unordered_map<std::uint32_t, std::uint64_t>& map,
                   std::uint64_t& total, std::uint32_t key, std::uint64_t bytes);
};

class WTinyLFU final : public Policy {
public:
    explicit WTinyLFU(std::uint64_t byte_budget, std::uint64_t window_budget = 0);
    const char* name() const noexcept override;
    AccessResult access(const Request&, std::size_t position) override;
    std::uint64_t used_bytes() const noexcept override;
    std::uint64_t byte_budget() const noexcept override;

private:
    struct Entry { std::uint32_t key; std::uint64_t bytes; };
    using List = std::list<Entry>;
    enum class Segment { Window, Main };
    struct Location { Segment segment; List::iterator iterator; };
    std::uint64_t budget_{};
    std::uint64_t window_budget_{};
    std::uint64_t used_{};
    std::uint64_t window_used_{};
    List window_, main_;
    std::unordered_map<std::uint32_t, Location> index_;
    std::unordered_map<std::uint32_t, std::uint64_t> frequency_;
    std::size_t trim_window();
    std::size_t trim_main_for(std::uint64_t incoming);
    std::uint64_t frequency(std::uint32_t key) const;
};

class BeladyMIN final : public Policy {
public:
    BeladyMIN(std::uint64_t byte_budget, const Trace& trace,
              BeladyMode mode = BeladyMode::FarthestNextUse);
    const char* name() const noexcept override;
    AccessResult access(const Request&, std::size_t position) override;
    std::uint64_t used_bytes() const noexcept override;
    std::uint64_t byte_budget() const noexcept override;
    BeladyMode mode() const noexcept;

private:
    struct Resident { std::uint64_t bytes; double weight; };
    std::uint64_t budget_{};
    std::uint64_t used_{};
    BeladyMode mode_{};
    const Trace* trace_{};
    std::unordered_map<std::uint32_t, std::vector<std::size_t>> occurrences_;
    std::unordered_map<std::uint32_t, Resident> resident_;
    bool should_evict(std::uint32_t candidate, std::uint32_t current,
                      std::size_t position) const;
    std::size_t trim_for(const Request&, std::size_t position);
};

struct TransferRates {
    double fast_gbps{20.0};
    double slow_gbps{2.0};
};

struct ReplayMetrics {
    std::uint64_t requests{};
    std::uint64_t hits{};
    std::uint64_t byte_hits{};
    std::uint64_t requested_bytes{};
    std::uint64_t fetched_bytes{};
    std::uint64_t evictions{};
    double transfer_seconds{};
    double hit_rate() const noexcept;
    double byte_hit_rate() const noexcept;
    double average_latency_seconds() const noexcept;
};

struct ReplayResult {
    ReplayMetrics metrics;
    std::vector<std::uint64_t> used_bytes_after_step;
};

ReplayResult replay(Policy& policy, const Trace& trace,
                    TransferRates rates = {}, bool record_usage = false);

} // namespace tier_replay

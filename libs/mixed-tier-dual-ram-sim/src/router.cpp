#include <dualram/router.hpp>
#include "detail.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

namespace dualram {

void Topology::validate() const {
    if (!num_layers || !num_experts || !top_k || top_k > num_experts)
        throw std::invalid_argument("require layers > 0 and 1 <= top_k <= num_experts");
}

std::size_t Topology::requests_per_round() const {
    validate();
    return detail::length(detail::product(num_layers, top_k));
}

std::uint64_t Counters::total() const noexcept {
    return std::accumulate(counts.begin(), counts.end(), std::uint64_t{});
}

namespace {

using Id = std::uint32_t;
constexpr Id none = std::numeric_limits<Id>::max();

enum class Segment : std::uint8_t { Absent, Probation, Protected };

struct Node {
    Id prev = none;
    Id next = none;
    Segment segment = Segment::Absent;
};

struct List {
    Id first = none;
    Id last = none;
    Id size = 0;
};

// Direct indexing removes hashing and bounds each update to a few list edits.
class Cache {
public:
    Cache(Id experts, Id capacity, Policy policy)
        : nodes_(capacity ? experts : 0), capacity_(capacity),
          protected_limit_(policy == Policy::SLRU ? capacity / 2 : 0) {}

    void reset() noexcept {
        probation_ = {};
        protected_ = {};
        std::fill(nodes_.begin(), nodes_.end(), Node{});
    }

    bool contains(Id id) const noexcept {
        return capacity_ && nodes_[id].segment != Segment::Absent;
    }

    bool touch(Id id) noexcept {
        if (!contains(id)) return false;
        if (nodes_[id].segment == Segment::Protected) {
            unlink(protected_, id);
            prepend(protected_, id, Segment::Protected);
        } else if (protected_limit_) {
            unlink(probation_, id);
            if (protected_.size == protected_limit_) {
                const auto demoted = protected_.last;
                unlink(protected_, demoted);
                prepend(probation_, demoted, Segment::Probation);
            }
            prepend(protected_, id, Segment::Protected);
        } else {
            unlink(probation_, id);
            prepend(probation_, id, Segment::Probation);
        }
        return true;
    }

    // Only called for absent IDs. A disabled partition passes the ID through.
    Id admit(Id id) noexcept {
        if (!capacity_) return id;
        Id victim = none;
        if (size() == capacity_) {
            // At least one slot is always available to probation.
            victim = probation_.last;
            unlink(probation_, victim);
        }
        prepend(probation_, id, Segment::Probation);
        return victim;
    }

    Usage usage(std::uint64_t bytes) const noexcept {
        return {size(), capacity_, size() * bytes, capacity_ * bytes};
    }

    bool audit(Id core) const noexcept {
        if (size() > capacity_ || protected_.size > protected_limit_ ||
            !valid_list(probation_, Segment::Probation) ||
            !valid_list(protected_, Segment::Protected)) return false;
        std::size_t live = 0;
        for (std::size_t id = 0; id < nodes_.size(); ++id) {
            if (nodes_[id].segment != Segment::Absent) {
                if (id < core) return false;
                ++live;
            }
        }
        return live == size();
    }

private:
    Id size() const noexcept { return probation_.size + protected_.size; }

    void unlink(List& list, Id id) noexcept {
        auto& node = nodes_[id];
        if (node.prev == none) list.first = node.next;
        else nodes_[node.prev].next = node.next;
        if (node.next == none) list.last = node.prev;
        else nodes_[node.next].prev = node.prev;
        node = {};
        --list.size;
    }

    void prepend(List& list, Id id, Segment segment) noexcept {
        nodes_[id] = {none, list.first, segment};
        if (list.first == none) list.last = id;
        else nodes_[list.first].prev = id;
        list.first = id;
        ++list.size;
    }

    bool valid_list(const List& list, Segment segment) const noexcept {
        Id prev = none;
        Id id = list.first;
        for (Id i = 0; i < list.size; ++i) {
            if (id >= nodes_.size() || nodes_[id].prev != prev ||
                nodes_[id].segment != segment) return false;
            prev = id;
            id = nodes_[id].next;
        }
        return id == none && prev == list.last;
    }

    std::vector<Node> nodes_;
    Id capacity_;
    Id protected_limit_;
    List probation_;
    List protected_;
};

struct Layer {
    Layer(Id experts, const LayerConfig& layout)
        : config(layout), dynamic(experts, layout.dynamic_slots, layout.dynamic_policy),
          mid(experts, layout.host.mid, layout.mid_policy),
          low(experts, layout.host.low, layout.low_policy) {}

    Tier route(Id id) noexcept {
        if (id < config.core_slots) return Tier::FastCoreMid;
        if (dynamic.touch(id)) return Tier::FastDynLow;
        dynamic.admit(id);
        if (mid.touch(id)) return Tier::HostMid;
        if (low.touch(id)) return Tier::HostLow;
        // No up-conversion of compact copies. Only a cold read admits to mid.
        const auto overflow = mid.admit(id);
        if (overflow != none) low.admit(overflow);
        return Tier::ColdMiss;
    }

    LayerConfig config;
    Cache dynamic;
    Cache mid;
    Cache low;
};

} // namespace

struct Router::Impl {
    explicit Impl(Model m) : model(m) { detail::validate_model(model); }

    RouteStatus route(std::span<const Request> requests, Tier* output) noexcept {
        if (requests.empty()) return RouteStatus::Ok;
        if (requests.size() > std::numeric_limits<std::uint64_t>::max() - stats.total())
            return RouteStatus::CounterOverflow;
        for (auto r : requests) {
            if (r.layer >= layers.size() || r.expert_id >= model.topology.num_experts)
                return RouteStatus::InvalidRequest;
        }
        for (auto r : requests) {
            auto& layer = layers[r.layer];
            const Tier tier = layer.route(r.expert_id);
            ++stats.counts[index(tier)];
            if (tier == Tier::ColdMiss && layer.config.host.mid) ++stats.cold_mid_reads;
            if (output) *output++ = tier;
        }
        return RouteStatus::Ok;
    }

    Model model;
    std::vector<Layer> layers;
    Counters stats;
};

Router::Router(Model model, LayerConfig uniform) : impl_(std::make_unique<Impl>(model)) {
    detail::uniform_reservation(model, uniform);
    impl_->layers.reserve(model.topology.num_layers);
    for (Id i = 0; i < model.topology.num_layers; ++i)
        impl_->layers.emplace_back(model.topology.num_experts, uniform);
}

Router::Router(Model model, std::span<const LayerConfig> layers)
    : impl_(std::make_unique<Impl>(model)) {
    if (layers.size() != model.topology.num_layers)
        throw std::invalid_argument("one layout required for each layer");
    detail::Reservation remaining{model.host_budget_bytes, model.vram_budget_bytes};
    for (const auto& config : layers) {
        const auto bytes = detail::reserve(model, config);
        if (bytes.host > remaining.host || bytes.vram > remaining.vram)
            throw std::invalid_argument("total host or VRAM budget exceeded");
        remaining.host -= bytes.host;
        remaining.vram -= bytes.vram;
    }
    impl_->layers.reserve(layers.size());
    for (const auto& config : layers)
        impl_->layers.emplace_back(model.topology.num_experts, config);
}

Router::~Router() = default;

RouteStatus Router::route_batch(std::span<const Request> requests) noexcept {
    return impl_->route(requests, nullptr);
}

RouteStatus Router::route_batch(std::span<const Request> requests, std::span<Tier> output) noexcept {
    if (output.size() != requests.size()) return RouteStatus::OutputSizeMismatch;
    return impl_->route(requests, output.data());
}

void Router::reset() noexcept {
    for (auto& layer : impl_->layers) {
        layer.dynamic.reset();
        layer.mid.reset();
        layer.low.reset();
    }
    clear_counters();
}

void Router::clear_counters() noexcept { impl_->stats = {}; }
const Counters& Router::counters() const noexcept { return impl_->stats; }

std::uint64_t Router::cold_bytes() const {
    const auto& stats = counters();
    return detail::sum(detail::product(stats.cold_mid_reads, impl_->model.mid_bytes),
                       detail::product(stats.misses() - stats.cold_mid_reads, impl_->model.low_bytes));
}

Usage Router::usage(Id layer, Tier tier) const {
    const auto& state = impl_->layers.at(layer);
    const auto& model = impl_->model;
    switch (tier) {
    case Tier::FastCoreMid: {
        const auto slots = state.config.core_slots;
        return {slots, slots, slots * model.mid_bytes, slots * model.mid_bytes};
    }
    case Tier::FastDynLow: return state.dynamic.usage(model.low_bytes);
    case Tier::HostMid: return state.mid.usage(model.mid_bytes);
    case Tier::HostLow: return state.low.usage(model.low_bytes);
    default: throw std::invalid_argument("usage requires a resident tier");
    }
}

bool Router::contains(Request r, Tier tier) const {
    const auto& layer = impl_->layers.at(r.layer);
    if (r.expert_id >= impl_->model.topology.num_experts)
        throw std::out_of_range("expert ID out of range");
    switch (tier) {
    case Tier::FastCoreMid: return r.expert_id < layer.config.core_slots;
    case Tier::FastDynLow: return layer.dynamic.contains(r.expert_id);
    case Tier::HostMid: return layer.mid.contains(r.expert_id);
    case Tier::HostLow: return layer.low.contains(r.expert_id);
    default: throw std::invalid_argument("contains requires a resident tier");
    }
}

bool Router::audit() const noexcept {
    const auto& model = impl_->model;
    auto host = model.host_budget_bytes;
    auto vram = model.vram_budget_bytes;
    for (const auto& layer : impl_->layers) {
        const auto core = layer.config.core_slots;
        if (!layer.dynamic.audit(core) || !layer.mid.audit(core) || !layer.low.audit(core))
            return false;
        if (layer.config.host.mid && layer.config.host.low) {
            for (Id id = core; id < model.topology.num_experts; ++id)
                if (layer.mid.contains(id) && layer.low.contains(id)) return false;
        }
        const auto reserved_host = layer.mid.usage(model.mid_bytes).reserved_bytes
                                 + layer.low.usage(model.low_bytes).reserved_bytes;
        const auto reserved_vram = core * model.mid_bytes
                                 + layer.dynamic.usage(model.low_bytes).reserved_bytes;
        if (reserved_host > host || reserved_vram > vram) return false;
        host -= reserved_host;
        vram -= reserved_vram;
    }
    return counters().cold_mid_reads <= counters().misses();
}

} // namespace dualram

// SPDX-License-Identifier: MIT
#include "weight_shard_planner/planner.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace weight_shard_planner {
namespace {

constexpr Bytes max_bytes = std::numeric_limits<Bytes>::max();

struct Failure {
    Error error;
    std::string_view message;
};

void require(bool condition, Error error, std::string_view message) {
    if (!condition) {
        throw Failure{error, message};
    }
}

template<class T, class F>
Result<T> attempt(F compute) {
    try {
        return {compute()};
    } catch (const Failure& failure) {
        return {{}, failure.error, failure.message};
    }
}

Bytes add(Bytes a, Bytes b) {
    require(b <= max_bytes - a, Error::overflow, "sum exceeds uint64_t");
    return a + b;
}

Bytes mul(Bytes a, Bytes b) {
    require(!b || a <= max_bytes / b, Error::overflow, "product exceeds uint64_t");
    return a * b;
}

// Compute ceil(elements * millibits / 8000) without a wide integer extension.
Bytes packed(Bytes rows, Bytes cols, Bytes millibits) {
    const Bytes elements = mul(rows, cols);
    const Bytes tail = ((elements % 8000) * millibits + 7999) / 8000;
    return add(mul(elements / 8000, millibits), tail);
}

Bytes validate_model(const ModelSpec& m) {
    require(m.num_layers && m.hidden_dim && m.inter_dim && m.n_q_heads && m.n_kv_heads &&
                m.head_dim && m.vocab_size && m.num_experts && m.top_k &&
                m.top_k <= m.num_experts && m.kv_bytes_per_elem && m.max_context && m.block_k,
            Error::invalid_model, "dimensions must be positive and top_k must be in [1, num_experts]");
    require(m.n_q_heads % m.n_kv_heads == 0, Error::divisibility,
            "query heads must form equal groups per KV head");
    require(m.weight_bpw >= 0.001 && m.weight_bpw <= 64, Error::invalid_model,
            "weight_bpw must be between 0.001 and 64");
    const double millibits = std::round(1000 * m.weight_bpw);
    require(std::abs(millibits - 1000 * m.weight_bpw) < 1e-8, Error::invalid_model,
            "weight_bpw supports up to three decimal places");
    return static_cast<Bytes>(millibits);
}

ModelFootprint layout(const ModelSpec& m, std::uint32_t tp) {
    const Bytes rate = validate_model(m);
    require(tp != 0, Error::invalid_options, "tp must be positive");
    require(m.n_q_heads % tp == 0, Error::divisibility, "query heads must divide evenly across tp");
    require(m.n_kv_heads % tp == 0, Error::divisibility, "KV heads must divide evenly across tp");
    require(m.num_experts == 1 || m.num_experts % tp == 0, Error::divisibility,
            "router rows must divide evenly across tp");
    require(m.vocab_size % tp == 0 && m.inter_dim % tp == 0 && m.hidden_dim % tp == 0,
            Error::divisibility, "vocabulary, intermediate and hidden sizes must divide evenly across tp");
    const Bytes h = m.hidden_dim;
    const Bytes q = mul(m.n_q_heads / tp, m.head_dim);
    const Bytes kv = mul(m.n_kv_heads / tp, m.head_dim);
    const Bytes i = m.inter_dim / tp;
    require(h % m.block_k == 0 && q % m.block_k == 0 && i % m.block_k == 0,
            Error::divisibility, "matrix columns on each rank must be multiples of block_k");

    ModelFootprint f;
    f.embedding_bytes = packed(m.vocab_size / tp, h, rate);
    f.embedding_row_bytes = packed(1, h, rate);
    f.output_bytes = add(f.embedding_bytes, mul(2, h));
    const Bytes attention = add(mul(2, packed(q, h, rate)), mul(2, packed(kv, h, rate)));
    const Bytes router = m.num_experts == 1 ? 0 : packed(m.num_experts / tp, h, rate);
    f.shared_bytes_per_layer = add(add(attention, router), mul(4, h));
    f.expert_bytes = mul(3, packed(i, h, rate));
    f.weight_bytes_per_layer = add(f.shared_bytes_per_layer, mul(m.num_experts, f.expert_bytes));
    f.total_model_bytes = add(add(f.embedding_bytes, f.output_bytes),
                              mul(m.num_layers, f.weight_bytes_per_layer));
    f.kv_bytes_per_token_per_layer = mul(mul(2, kv), m.kv_bytes_per_elem);
    return f;
}

struct Request {
    Bytes reserve;
    std::uint64_t context;
};

Request request(const ModelSpec& m, const DevicePool& pool, MemoryBudget budget) {
    require(!pool.devices.empty(), Error::invalid_pool, "device pool is empty");
    for (const auto& d : pool.devices) {
        require(d.vram_bytes && d.bandwidth_gb_s > 0 && std::isfinite(d.bandwidth_gb_s) &&
                    d.interconnect_gb_s > 0 && std::isfinite(d.interconnect_gb_s),
                Error::invalid_pool, "each device requires positive capacity and finite positive bandwidths");
    }
    require(budget.context_tokens <= m.max_context, Error::invalid_options,
            "requested context exceeds model max_context");
    return {add(add(budget.activation_bytes, budget.graph_bytes), budget.scratch_bytes),
            budget.context_tokens ? budget.context_tokens : m.max_context};
}

PipelineShard make_shard(std::uint32_t first, std::uint32_t count, std::uint32_t layers,
                         const ModelFootprint& f, Bytes layer_weights, Bytes layer_kv, Bytes reserve) {
    PipelineShard shard{first, count};
    if (count) {
        const Bytes embedding = first == 0 ? f.embedding_bytes : 0;
        const Bytes output = first + count == layers ? f.output_bytes : 0;
        // Only called for cuts already checked against the stage budget.
        shard.weight_bytes = embedding + count * layer_weights + output;
        shard.kv_bytes = count * layer_kv;
        shard.reserved_bytes = reserve;
    }
    return shard;
}

// Greedily cover the longest possible prefix at a fixed utilization limit.
// A longer prefix cannot hurt the next device. Keep one layer for the output
// head if it does not fit here. Both endpoints follow their owning layer.
PipelinePlan split(const ModelSpec& m, const ModelFootprint& f, const DevicePool& pool,
                   Request req, Bytes layer_weights, Bytes ceiling) {
    const Bytes layer_kv = mul(f.kv_bytes_per_token_per_layer, req.context);
    const Bytes layer_bytes = add(layer_weights, layer_kv);
    constexpr Bytes scale = 1'000'000'000;
    auto fits = [&](Bytes limit, PipelinePlan* plan) {
        std::uint32_t first = 0;
        for (const auto& device : pool.devices) {
            const Bytes cap = std::min(device.vram_bytes, ceiling);
            const Bytes allowed = (cap / scale) * limit + (cap % scale) * limit / scale;
            const Bytes available = allowed - std::min(allowed, req.reserve);
            const Bytes embedding = first == 0 ? f.embedding_bytes : 0;
            const Bytes room = available - std::min(available, embedding);
            const std::uint32_t remaining = m.num_layers - first;
            auto count = static_cast<std::uint32_t>(std::min<Bytes>(remaining, room / layer_bytes));
            if (count && count == remaining && room - count * layer_bytes < f.output_bytes) {
                --count;
            }
            if (plan) {
                plan->shards.push_back(make_shard(first, count, m.num_layers, f,
                                                   layer_weights, layer_kv, req.reserve));
            }
            first += count;
        }
        return first == m.num_layers;
    };

    require(fits(scale, nullptr), Error::out_of_memory,
            "no contiguous pipeline fits weights, KV and reservations in device order");
    Bytes low = 0;
    Bytes high = scale;
    while (high - low > 1) {
        const Bytes mid = low + (high - low) / 2;
        if (fits(mid, nullptr)) {
            high = mid;
        } else {
            low = mid;
        }
    }
    PipelinePlan result;
    result.shards.reserve(pool.devices.size());
    fits(high, &result);
    return result;
}

}  // namespace

Result<ModelFootprint> model_footprint(const ModelSpec& model) {
    return attempt<ModelFootprint>([&] { return layout(model, 1); });
}

Result<PipelinePlan> plan_pipeline_split(const ModelSpec& m, const DevicePool& pool,
                                         MemoryBudget budget) {
    return attempt<PipelinePlan>([&] {
        const auto f = layout(m, 1);
        return split(m, f, pool, request(m, pool, budget), f.weight_bytes_per_layer, max_bytes);
    });
}

Result<TensorPlan> plan_tensor_parallel(const ModelSpec& m, const DevicePool& pool,
                                        std::uint32_t tp, MemoryBudget budget) {
    auto result = attempt<TensorPlan>([&] {
        const auto f = layout(m, tp);
        const auto req = request(m, pool, budget);
        require(tp <= pool.devices.size(), Error::invalid_pool, "tp exceeds the number of devices");
        TensorPlan plan;
        plan.weight_bytes_per_rank = f.total_model_bytes;
        plan.reserved_bytes_per_rank = req.reserve;
        plan.kv_bytes_per_token_per_rank = mul(m.num_layers, f.kv_bytes_per_token_per_layer);
        plan.kv_bytes_per_rank = mul(req.context, plan.kv_bytes_per_token_per_rank);
        // Two ring all-reduces, each with reduce-scatter and all-gather, FP16 activations.
        plan.all_reduce_bytes_per_layer = mul(mul(8, m.hidden_dim / tp), tp - 1);
        const Bytes fixed = add(plan.weight_bytes_per_rank, req.reserve);
        plan.max_supported_context = m.max_context;
        for (std::uint32_t rank = 0; rank < tp; ++rank) {
            const auto cap = pool.devices[rank].vram_bytes;
            const auto tokens = (cap - std::min(cap, fixed)) / plan.kv_bytes_per_token_per_rank;
            plan.max_supported_context = std::min(plan.max_supported_context, tokens);
        }
        return plan;
    });
    const auto requested = budget.context_tokens ? budget.context_tokens : m.max_context;
    if (result.ok() && result.value.max_supported_context < requested) {
        result.error = Error::out_of_memory;
        result.message = "a tensor rank cannot fit the requested context and fixed memory";
    }
    return result;
}

namespace {

std::vector<std::uint32_t> rank_experts(const ModelSpec& m, const MoeOptions& options) {
    const auto& p = options.selection_probabilities;
    if (p.empty()) {
        return {};
    }
    require(p.size() == m.num_experts, Error::invalid_options,
            "expected one selection probability per expert");
    double sum = 0;
    for (double probability : p) {
        require(probability >= 0 && probability <= 1, Error::invalid_options,
                "selection probabilities must be in [0,1]");
        sum += probability;
    }
    require(std::abs(sum - m.top_k) <= 1e-8 * m.top_k, Error::invalid_options,
            "selection probabilities must sum to top_k");
    std::vector<std::uint32_t> order(m.num_experts);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return p[a] == p[b] ? a < b : p[a] > p[b];
    });
    return order;
}

// First satisfy GPUs with little room. Divide the rest evenly, preserving
// deterministic tie breaks. A GPU used only for experts also needs headroom.
std::vector<Bytes> expert_counts(const PipelinePlan& backbone, const DevicePool& pool,
                                  Bytes ceiling, Bytes reserve, Bytes expert_bytes, Bytes total) {
    std::vector<Bytes> counts(pool.devices.size());
    std::vector<std::size_t> order(counts.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (auto i : order) {
        const auto cap = std::min(ceiling, pool.devices[i].vram_bytes);
        const auto& shard = backbone.shards[i];
        const auto used = shard.weight_bytes + shard.kv_bytes;
        if (cap - used >= reserve) {
            counts[i] = (cap - used - reserve) / expert_bytes;
        }
    }
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return counts[a] == counts[b] ? a < b : counts[a] < counts[b];
    });
    Bytes devices_left = counts.size();
    for (auto i : order) {
        const Bytes share = total / devices_left + (total % devices_left != 0 ? 1 : 0);
        counts[i] = std::min(counts[i], share);
        total -= counts[i];
        --devices_left;
    }
    return counts;
}

// A balanced cut can strand fractions of an expert on separate GPUs. Before
// reporting OOM, maximize the whole slots left by any ordered backbone cut.
// dp[p] is the best number of slots after covering the first p layers.
void recover_slots(PipelinePlan& plan, const ModelSpec& m, const ModelFootprint& f,
                   const DevicePool& pool, const MoeOptions& options, Request req,
                   Bytes shortfall, Bytes total) {
    const Bytes x = f.expert_bytes;
    const auto capacity = [&](std::size_t i) {
        const auto cap = std::min(options.vram_ceiling_bytes, pool.devices[i].vram_bytes);
        return cap - std::min(cap, req.reserve);
    };
    // The total free bytes are invariant across cuts. Avoid a search when even
    // combining all unused fragments wouldn't supply enough whole experts.
    Bytes remainder = 0;
    for (std::size_t i = 0; i < plan.shards.size() && shortfall; ++i) {
        const auto& b = plan.shards[i];
        const auto fragment = (capacity(i) - b.weight_bytes - b.kv_bytes) % x;
        if (fragment >= x - remainder) {
            --shortfall;
            remainder = fragment - (x - remainder);
        } else {
            remainder += fragment;
        }
    }
    if (shortfall) {
        return;
    }

    // Bound workspace for adversarial dimensions, independently of VRAM size.
    constexpr std::size_t max_states = 4'000'000;
    require(Bytes{m.num_layers} + 1 <= max_states / plan.shards.size(), Error::search_limit,
            "ambiguous expert fragmentation exceeds the fallback search workspace");
    const auto width = m.num_layers + 1;
    const Bytes kv = mul(f.kv_bytes_per_token_per_layer, req.context);
    const Bytes layer = add(f.shared_bytes_per_layer, kv);
    std::vector<Bytes> dp(width, max_bytes), next(width);
    std::vector<std::uint32_t> cuts(width * plan.shards.size()), queue(width);
    dp[0] = 0;
    for (std::size_t i = 0; i < plan.shards.size(); ++i) {
        const Bytes cap = capacity(i);
        const auto endpoints = [&](std::uint32_t p, std::uint32_t q) -> Bytes {
            if (p == q) return 0;
            return (p == 0 ? f.embedding_bytes : 0) + (q == m.num_layers ? f.output_bytes : 0);
        };
        const auto fits = [&](std::uint32_t p, std::uint32_t q) {
            const Bytes ends = endpoints(p, q);
            return ends <= cap && q - p <= (cap - ends) / layer;
        };
        const auto cost = [&](std::uint32_t p, std::uint32_t q) {
            return endpoints(p, q) + (q - p) * layer;
        };
        // For fixed end q, maximize dp[p] * x + prefix_bytes(p) over
        // feasible starts p. Compare differences to avoid wide products.
        // Both ends of the feasible window advance monotonically.
        std::size_t begin = 0, end = 0;
        for (std::uint32_t q = 0; q < width; ++q) {
            while (begin < end && !fits(queue[begin], q)) ++begin;
            if (dp[q] != max_bytes) {
                while (begin < end) {
                    const auto p = queue[end - 1];
                    if (dp[p] > dp[q] && dp[p] - dp[q] > cost(p, q) / x) break;
                    --end;
                }
                queue[end++] = q;
            }
            next[q] = max_bytes;
            if (begin < end) {
                const auto p = queue[begin];
                cuts[i * width + q] = p;
                next[q] = dp[p] + std::min(total - dp[p], (cap - cost(p, q)) / x);
            }
        }
        dp.swap(next);
    }
    auto q = m.num_layers;
    for (auto i = plan.shards.size(); i > 0;) {
        --i;
        const auto p = cuts[i * width + q];
        plan.shards[i] = make_shard(p, q - p, m.num_layers, f, f.shared_bytes_per_layer, kv, req.reserve);
        q = p;
    }
}

// Expected activated weight bytes per decode step. A range can cut through
// the layers of a single expert. Uniform routing takes constant time.
double expected_bytes(const ModelSpec& m, const MoeOptions& options,
                      const std::vector<std::uint32_t>& order, const ExpertRange& range,
                      Bytes expert_bytes) {
    if (order.empty()) {
        return static_cast<double>(range.weight_bytes) * m.top_k / m.num_experts;
    }
    double expected = 0;
    const auto end = range.first_slot + range.count;
    for (auto slot = range.first_slot; slot < end;) {
        const auto rank = static_cast<std::size_t>(slot / m.num_layers);
        const auto count = std::min(end - slot, m.num_layers - slot % m.num_layers);
        expected += static_cast<double>(count) * options.selection_probabilities[order[rank]];
        slot += count;
    }
    return expected * static_cast<double>(expert_bytes);
}

double roofline(const ModelSpec& m, const DevicePool& pool, const MoeOptions& options,
                const MoeTierPlan& plan, const ModelFootprint& f) {
    const auto traffic = [&](const ExpertRange& range) {
        return expected_bytes(m, options, plan.expert_order, range, f.expert_bytes);
    };
    // Bytes / decimal GB/s gives nanoseconds. Count one input embedding row,
    // one read of resident KV and active weights, with perfect resource overlap.
    double time_ns = 0;
    double links = 0;
    for (std::size_t i = 0; i < plan.gpus.size(); ++i) {
        const auto& gpu = plan.gpus[i];
        const auto& d = pool.devices[i];
        auto shared = gpu.backbone.weight_bytes + gpu.backbone.kv_bytes;
        if (gpu.backbone.first_layer == 0 && gpu.backbone.layer_count) {
            shared = shared - f.embedding_bytes + f.embedding_row_bytes;
        }
        const double reads = static_cast<double>(shared) + traffic(gpu.experts);
        time_ns = std::max(time_ns, reads / d.bandwidth_gb_s);
        if (gpu.backbone.layer_count) {
            links += d.interconnect_gb_s;
        }
    }
    const double host = traffic(plan.host);
    const double nvme = traffic(plan.nvme);
    time_ns = std::max({time_ns, host / options.host_bandwidth_gb_s,
                        nvme / options.nvme_bandwidth_gb_s, (host + nvme) / links});
    const double rate = 1e9 / time_ns;
    require(std::isfinite(rate) && rate > 0, Error::overflow, "roofline outside floating point range");
    return rate;
}

}  // namespace

Result<MoeTierPlan> plan_moe_tier_split(const ModelSpec& m, const DevicePool& pool,
                                         const MoeOptions& options, MemoryBudget budget) {
    return attempt<MoeTierPlan>([&] {
        const auto f = layout(m, 1);
        const auto req = request(m, pool, budget);
        require(m.num_experts > 1, Error::invalid_model, "tier split requires an MoE model");
        require(options.host_bandwidth_gb_s > 0 && std::isfinite(options.host_bandwidth_gb_s) &&
                    options.nvme_bandwidth_gb_s > 0 && std::isfinite(options.nvme_bandwidth_gb_s),
                Error::invalid_options, "tier bandwidths must be finite and positive");
        MoeTierPlan plan;
        plan.expert_order = rank_experts(m, options);
        auto backbone = split(m, f, pool, req, f.shared_bytes_per_layer, options.vram_ceiling_bytes);
        const auto total = mul(m.num_layers, m.num_experts);
        const auto distribute = [&] {
            return expert_counts(backbone, pool, options.vram_ceiling_bytes, req.reserve,
                                 f.expert_bytes, total);
        };
        auto counts = distribute();
        Bytes missing = total - std::accumulate(counts.begin(), counts.end(), Bytes{0});
        missing -= std::min(missing, pool.host_ram_bytes / f.expert_bytes);
        missing -= std::min(missing, options.nvme_bytes / f.expert_bytes);
        if (missing) {
            recover_slots(backbone, m, f, pool, options, req, missing, total);
            counts = distribute();
        }
        Bytes next = 0;
        auto take = [&](Bytes capacity) {
            const auto count = std::min(capacity, total - next);
            ExpertRange range{next, count, mul(count, f.expert_bytes)};
            next += count;
            return range;
        };
        plan.gpus.reserve(pool.devices.size());
        for (std::size_t i = 0; i < counts.size(); ++i) {
            GpuTier gpu{backbone.shards[i], take(counts[i])};
            if (gpu.experts.count) {
                gpu.backbone.reserved_bytes = req.reserve;
            }
            plan.gpus.push_back(gpu);
        }
        plan.host = take(pool.host_ram_bytes / f.expert_bytes);
        plan.nvme = take(options.nvme_bytes / f.expert_bytes);
        require(next == total, Error::out_of_memory,
                "insufficient whole-expert slots after backbone placement across GPU, host and NVMe");
        plan.tokens_per_second = roofline(m, pool, options, plan, f);
        return plan;
    });
}

}  // namespace weight_shard_planner

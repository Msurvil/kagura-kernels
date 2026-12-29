// SPDX-License-Identifier: MIT
#include "weight_shard_planner/planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

namespace {
using namespace weight_shard_planner;
constexpr Bytes GiB = Bytes{1} << 30;
constexpr Bytes largest = std::numeric_limits<Bytes>::max();

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::cerr << "Check failed at line " << line << " (" << expression << ")\n";
        std::exit(1);
    }
}
#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

ModelSpec tiny() {
    return {2, 8, 12, 4, 2, 2, 8, 1, 1, 4, 2, 16, 2};
}

ModelSpec sparse() {
    auto m = tiny();
    m.num_experts = 4;
    m.top_k = 2;
    return m;
}

Device gpu(Bytes bytes) { return {bytes, 1000, 10}; }

constexpr MemoryBudget headroom{10, 20, 30};
Bytes used(const PipelineShard& s) { return s.weight_bytes + s.kv_bytes + s.reserved_bytes; }

void accounting() {
    const auto result = model_footprint(tiny());
    CHECK(result.ok());
    const auto& f = result.value;
    CHECK(f.embedding_bytes == 32 && f.output_bytes == 48);
    CHECK(f.shared_bytes_per_layer == 128);
    CHECK(f.expert_bytes == 144 && f.weight_bytes_per_layer == 272);
    CHECK(f.total_model_bytes == 624);
    CHECK(f.kv_bytes_per_token_per_layer == 16);
    const auto moe = model_footprint(sparse());
    CHECK(moe.ok() && moe.value.total_model_bytes == 1520);
    CHECK(moe.value.shared_bytes_per_layer == 144);
    // Seven 3x3 matrices per layer at 4.5 bits need six bytes each.
    const ModelSpec odd{1, 3, 3, 1, 1, 3, 3, 1, 1, 4.5, 1, 1};
    const auto rounded = model_footprint(odd);
    CHECK(rounded.ok());
    CHECK(rounded.value.total_model_bytes == 9 * 6 + 3 * 6);

    // A large embedding still fits even though (elements * millibits) would overflow.
    const ModelSpec huge{1, 1'000'000'000, 1, 1, 1, 1, 1'000'000'000, 1, 1, 4, 1, 1};
    const auto large = model_footprint(huge);
    CHECK(large.ok() && large.value.embedding_bytes == 500'000'000'000'000'000ULL);
    CHECK(large.value.total_model_bytes == 1'000'000'009'500'000'000ULL);
}

void pipeline() {
    const auto m = tiny();
    DevicePool exact{{gpu(620), gpu(636)}};
    const auto pp = plan_pipeline_split(m, exact, headroom);
    CHECK(pp.ok());
    CHECK(pp.value.shards.size() == 2);
    CHECK(used(pp.value.shards[0]) == 620 && used(pp.value.shards[1]) == 636);
    CHECK(pp.value.shards[0].weight_bytes + pp.value.shards[1].weight_bytes == 624);
    CHECK(pp.value.shards[0].kv_bytes == 256);
    CHECK(pp.value.shards[1].first_layer == 1 && pp.value.shards[1].layer_count == 1);
    --exact.devices.back().vram_bytes;
    CHECK(plan_pipeline_split(m, exact, headroom).error == Error::out_of_memory);
    exact.devices.push_back(gpu(636));
    const auto skipped = plan_pipeline_split(m, exact, headroom);
    CHECK(skipped.ok());
    CHECK(used(skipped.value.shards[1]) == 0);
    CHECK(used(skipped.value.shards[2]) == 636);
    CHECK(plan_pipeline_split(m, {{gpu(100), gpu(1196)}}, headroom).ok());
    CHECK(plan_pipeline_split(m, {{gpu(1195)}}, headroom).error == Error::out_of_memory);
    CHECK(plan_pipeline_split(m, {{gpu(1195)}}, {10, 20, 30, 15}).ok());

    const ModelSpec dense{32, 4096, 11008, 32, 32, 128, 32000, 1, 1, 16, 2, 4096, 128};
    const auto mixed = plan_pipeline_split(dense, {{gpu(24 * GiB), gpu(16 * GiB)}});
    CHECK(mixed.ok());
    const auto& shards = mixed.value.shards;
    CHECK(shards[0].layer_count == 19 && shards[1].layer_count == 13);
    CHECK(shards[0].weight_bytes + shards[1].weight_bytes == model_footprint(dense).value.total_model_bytes);
    const ModelSpec big{80, 8192, 28672, 64, 8, 128, 32000, 1, 1, 8, 2, 65536, 128};
    const MemoryBudget reserve{GiB / 2, GiB / 4, GiB / 4};
    CHECK(plan_pipeline_split(big, {{gpu(80 * GiB)}}, reserve).error == Error::out_of_memory);
    const auto single = plan_pipeline_split(big, {{gpu(96 * GiB)}}, reserve);
    const auto four = plan_pipeline_split(big, {std::vector<Device>(4, gpu(24 * GiB))}, reserve);
    CHECK(single.ok() && four.ok());
    Bytes sum = 0;
    for (const auto& shard : four.value.shards) {
        CHECK(shard.layer_count == 20);
        CHECK(used(shard) <= 24 * GiB);
        sum += shard.weight_bytes;
    }
    CHECK(single.value.shards[0].weight_bytes == sum);
    CHECK(single.value.shards[0].kv_bytes == 20 * GiB);
    CHECK(used(single.value.shards[0]) > 80 * GiB);
}

void tensor() {
    const DevicePool pool{{gpu(800), gpu(668)}};
    auto tp = plan_tensor_parallel(tiny(), pool, 2, headroom);
    CHECK(tp.ok());
    CHECK(tp.value.weight_bytes_per_rank == 352);
    CHECK(tp.value.kv_bytes_per_token_per_rank == 16 && tp.value.kv_bytes_per_rank == 256);
    CHECK(tp.value.reserved_bytes_per_rank == 60);
    CHECK(tp.value.all_reduce_bytes_per_layer == 32);
    CHECK(tp.value.max_supported_context == 16);
    tp = plan_tensor_parallel(tiny(), {{gpu(800), gpu(667)}}, 2, headroom);
    CHECK(tp.error == Error::out_of_memory && tp.value.max_supported_context == 15);
    CHECK(plan_tensor_parallel(tiny(), {{gpu(800), gpu(667)}}, 2, {10, 20, 30, 15}).ok());
    tp = plan_tensor_parallel(tiny(), {{gpu(411), gpu(800)}}, 2, headroom);
    CHECK(tp.error == Error::out_of_memory && tp.value.max_supported_context == 0);
    tp = plan_tensor_parallel(sparse(), {{gpu(2048), gpu(2048)}}, 2);
    CHECK(tp.ok() && tp.value.weight_bytes_per_rank == 800);
    tp = plan_tensor_parallel(tiny(), {{gpu(2048)}}, 1);
    CHECK(tp.ok() && tp.value.all_reduce_bytes_per_layer == 0 && tp.value.weight_bytes_per_rank == 624);

    auto m = tiny();
    m.n_kv_heads = 1;
    CHECK(plan_tensor_parallel(m, pool, 2).error == Error::divisibility);
    m.n_q_heads = 3;
    CHECK(plan_tensor_parallel(m, pool, 2).error == Error::divisibility);
    m = sparse();
    m.num_experts = 3;
    CHECK(plan_tensor_parallel(m, pool, 2).error == Error::divisibility);
    m = tiny();
    m.block_k = 4;  // down projection has 6 columns on each rank
    CHECK(model_footprint(m).ok());
    CHECK(plan_tensor_parallel(m, pool, 2).error == Error::divisibility);
    m.inter_dim = 16;
    m.block_k = 8;  // attention output has 4 columns per rank
    CHECK(plan_tensor_parallel(m, pool, 2).error == Error::divisibility);
    m.hidden_dim = 12;
    CHECK(model_footprint(m).error == Error::divisibility);
    m = tiny();
    m.vocab_size = 9;
    CHECK(plan_tensor_parallel(m, pool, 2).error == Error::divisibility);

    const ModelSpec big{80, 8192, 28672, 64, 8, 128, 32000, 1, 1, 8, 2, 262144, 128};
    std::uint64_t previous = 0;
    for (Bytes size : {72u, 80u, 96u, 128u}) {
        const auto p = plan_tensor_parallel(big, {{gpu(size * GiB)}}, 1, {GiB, 0, 0, 1});
        CHECK(p.ok() && p.value.max_supported_context > previous);
        CHECK(p.value.max_supported_context ==
              (size * GiB - GiB - p.value.weight_bytes_per_rank) / (80 * 4096));
        previous = p.value.max_supported_context;
    }
}

void tiers() {
    const auto m = sparse();
    DevicePool pool{{gpu(2000)}, 3 * 144 - 1};
    MoeOptions options{940 + 3 * 144, 3 * 144, 10, 4, {0.125, 0.75, 0.25, 0.875}};
    const auto ep = plan_moe_tier_split(m, pool, options, headroom);
    CHECK(ep.ok());
    const auto& plan = ep.value;
    CHECK(plan.expert_order == std::vector<std::uint32_t>({3, 1, 2, 0}));
    const auto& g = plan.gpus.at(0);
    CHECK(used(g.backbone) == 940 && g.backbone.weight_bytes == 368);
    CHECK(g.experts.first_slot == 0 && g.experts.count == 3 && g.experts.weight_bytes == 432);
    CHECK(plan.host.first_slot == 3 && plan.host.count == 2 && plan.host.weight_bytes == 288);
    CHECK(plan.nvme.first_slot == 5 && plan.nvme.count == 3 && plan.nvme.weight_bytes == 432);
    CHECK(g.backbone.weight_bytes + g.experts.weight_bytes + plan.host.weight_bytes +
          plan.nvme.weight_bytes == model_footprint(m).value.total_model_bytes);
    // Expected traffic in bytes is 1212 GPU, 144 host, 72 NVMe, 216 interconnect.
    auto close = [](double rate, double ns) { return std::abs(rate * ns / 1e9 - 1) < 1e-12; };
    CHECK(close(plan.tokens_per_second, 21.6));
    options.nvme_bandwidth_gb_s = 1;
    CHECK(close(plan_moe_tier_split(m, pool, options, headroom).value.tokens_per_second, 72));
    options.host_bandwidth_gb_s = 1;
    CHECK(close(plan_moe_tier_split(m, pool, options, headroom).value.tokens_per_second, 144));
    pool.devices[0].bandwidth_gb_s = 1;
    CHECK(close(plan_moe_tier_split(m, pool, options, headroom).value.tokens_per_second, 1212));
    --options.nvme_bytes;
    CHECK(plan_moe_tier_split(m, pool, options, headroom).error == Error::out_of_memory);
    options.vram_ceiling_bytes = 939;
    options.nvme_bytes = largest;
    CHECK(plan_moe_tier_split(m, pool, options, headroom).error == Error::out_of_memory);
    options.vram_ceiling_bytes = 940;
    const auto cold = plan_moe_tier_split(m, pool, options, headroom);
    CHECK(cold.ok() && cold.value.gpus[0].experts.count == 0 && cold.value.nvme.count == 6);
    const auto resident = plan_moe_tier_split(m, {{gpu(96 * GiB)}}, {}, headroom);
    CHECK(resident.ok() && resident.value.gpus[0].experts.count == 8);
    CHECK(resident.value.host.count == 0 && resident.value.nvme.count == 0);
    options = {largest, largest, 20, 7, {0.5, 0.5, 0.5, 0.5}};
    const auto multi = plan_moe_tier_split(m, {{gpu(204), gpu(2000)}}, options, headroom);
    CHECK(multi.ok() && multi.value.expert_order == std::vector<std::uint32_t>({0, 1, 2, 3}));
    CHECK(multi.value.gpus[0].backbone.layer_count == 0);
    CHECK(multi.value.gpus[0].backbone.reserved_bytes == 60);
    CHECK(multi.value.gpus[0].experts.count == 1 && multi.value.gpus[1].experts.count == 7);
    // One layer per GPU leaves only seven slots. Both layers fit on device 0,
    // freeing exactly eight whole slots on device 1.
    const auto tight = plan_moe_tier_split(m, {{gpu(880), gpu(1152)}});
    CHECK(tight.ok() && tight.value.gpus[0].backbone.layer_count == 2);
    CHECK(tight.value.gpus[1].experts.count == 8);
    CHECK(plan_moe_tier_split(m, {{gpu(880), gpu(1151)}}).error == Error::out_of_memory);
}

void validation() {
    const DevicePool pool{{gpu(largest)}};
    const auto empty = model_footprint({});
    CHECK(empty.error == Error::invalid_model && !empty.message.empty());
    CHECK(plan_pipeline_split(tiny(), {}).error == Error::invalid_pool);
    CHECK(plan_tensor_parallel(tiny(), pool, 0).error == Error::invalid_options);
    CHECK(plan_tensor_parallel(tiny(), pool, 2).error == Error::invalid_pool);
    CHECK(plan_tensor_parallel(tiny(), pool, 1, {0, 0, 0, 17}).error == Error::invalid_options);
    CHECK(plan_moe_tier_split(tiny(), pool).error == Error::invalid_model);
    CHECK(plan_pipeline_split(tiny(), {{gpu(0)}}).error == Error::invalid_pool);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(plan_pipeline_split(tiny(), {{{512, nan, 1}}}).error == Error::invalid_pool);
    for (const double rate : {0.0, -1.0, 4.5555, 65.0, nan, std::numeric_limits<double>::infinity()}) {
        auto m = tiny();
        m.weight_bpw = rate;
        CHECK(model_footprint(m).error == Error::invalid_model);
    }
    auto m = tiny();
    m.top_k = 2;
    CHECK(model_footprint(m).error == Error::invalid_model);
    m = tiny();
    m.n_kv_heads = 0;
    CHECK(model_footprint(m).error == Error::invalid_model);
    m = tiny();
    m.block_k = 0;
    CHECK(model_footprint(m).error == Error::invalid_model);
    MoeOptions options;
    for (const auto& p : std::vector<std::vector<double>>{{1, 1}, {1, 1, 0, 1},
                                                         {nan, 1, 1, 0}, {-1, 1, 1, 1}}) {
        options.selection_probabilities = p;
        CHECK(plan_moe_tier_split(sparse(), pool, options).error == Error::invalid_options);
    }
    options = {};
    options.nvme_bandwidth_gb_s = 0;
    CHECK(plan_moe_tier_split(sparse(), pool, options).error == Error::invalid_options);
    CHECK(plan_pipeline_split(tiny(), pool, {largest, 1}).error == Error::overflow);
    CHECK(plan_tensor_parallel(tiny(), pool, 1, {largest}).error == Error::overflow);
    m = sparse();
    m.max_context = largest;
    CHECK(plan_pipeline_split(m, pool).error == Error::overflow);
    CHECK(plan_moe_tier_split(m, pool).error == Error::overflow);
    CHECK(plan_tensor_parallel(m, pool, 1).error == Error::overflow);
    CHECK(plan_tensor_parallel(m, pool, 1, {0, 0, 0, 1}).ok());
    constexpr auto many = std::numeric_limits<std::uint32_t>::max();
    m = {many, many, many, many, many, many, many, many, 1, 64, many, largest};
    CHECK(model_footprint(m).error == Error::overflow);
    CHECK(plan_pipeline_split(m, pool).error == Error::overflow);
    CHECK(plan_moe_tier_split(m, pool).error == Error::overflow);
    m = {many, 1, 1, 1, 1, 1, 1, many, 1, 1, 1, 1};
    CHECK(model_footprint(m).error == Error::overflow);
    // Large feasible dimensions must take space proportional to devices, not layers or slots.
    m.num_experts = 100'000;
    const auto giant = plan_moe_tier_split(m, pool);
    CHECK(giant.ok() && giant.value.gpus[0].experts.count == Bytes{many} * m.num_experts);
    CHECK(giant.value.gpus[0].backbone.layer_count == many);
}

// Independent small-model byte oracle. The generated bounds keep the unscaled
// millibit product below 2^64, so this uses a direct ceiling division.
ModelFootprint reference(const ModelSpec& m, std::uint32_t tp) {
    const auto pack = [&](Bytes elements) {
        return (elements * static_cast<Bytes>(std::round(m.weight_bpw * 1000)) + 7999) / 8000;
    };
    const Bytes h = m.hidden_dim;
    const Bytes d = m.head_dim;
    const Bytes emb = pack(h * m.vocab_size / tp);
    const Bytes attn = 2 * pack(h * m.n_q_heads * d / tp) + 2 * pack(h * m.n_kv_heads * d / tp);
    const Bytes router = m.num_experts > 1 ? pack(h * m.num_experts / tp) : 0;
    const Bytes expert = 3 * pack(h * m.inter_dim / tp);
    const Bytes shared = attn + 4 * h + router;
    const Bytes layer = shared + m.num_experts * expert;
    return {emb, emb + 2 * h, shared, expert, layer, 2 * (emb + h) + m.num_layers * layer,
            2 * m.n_kv_heads * d * m.kv_bytes_per_elem / tp, pack(h)};
}

double utilization(Bytes bytes, Bytes cap) {
    return static_cast<double>(bytes) / static_cast<double>(cap);
}

// Enumerate all contiguous placements including empty stages, for small instances.
double optimum(const ModelSpec& m, const ModelFootprint& f, const DevicePool& pool, Bytes reserve,
               std::size_t device = 0, std::uint32_t first = 0) {
    if (first == m.num_layers) {
        return 0;
    }
    if (device == pool.devices.size()) {
        return 2;
    }
    const Bytes cap = pool.devices[device].vram_bytes;
    double best = optimum(m, f, pool, reserve, device + 1, first);
    for (auto end = first + 1; end <= m.num_layers; ++end) {
        const Bytes bytes = reserve + (first == 0 ? f.embedding_bytes : 0) +
                            (end == m.num_layers ? f.output_bytes : 0) +
                            (end - first) * (f.weight_bytes_per_layer +
                                             m.max_context * f.kv_bytes_per_token_per_layer);
        if (bytes > cap) {
            break;
        }
        best = std::min(best, std::max(utilization(bytes, cap),
                                      optimum(m, f, pool, reserve, device + 1, end)));
    }
    return best;
}

// Maximum free whole-expert slots over all cuts of the small sparse fixture.
// A negative answer means no placement of the shared layers is possible.
int max_slots(const DevicePool& pool, unsigned layers, std::size_t device = 0, unsigned first = 0) {
    if (device == pool.devices.size()) {
        return first == layers ? 0 : -1;
    }
    const auto cap = pool.devices[device].vram_bytes;
    int best = -1;
    for (auto end = first; end <= layers; ++end) {
        const Bytes base = end == first ? 0 : 400 * (end - first) + (first == 0 ? 32u : 0u) +
                                               (end == layers ? 48u : 0u);
        if (base + 60 > cap) break;
        const int rest = max_slots(pool, layers, device + 1, end);
        if (rest >= 0) {
            best = std::max(best, rest + static_cast<int>((cap - base - 60) / 144));
        }
    }
    return best;
}

void randomized() {
    std::mt19937 rng(0x5EEDu);
    const auto draw = [&](std::uint32_t n) { return static_cast<std::uint32_t>(rng() % n); };
    const double rates[] = {2.125, 3, 4.5, 5, 8, 16};
    for (unsigned trial = 0; trial < 5000; ++trial) {
        const auto tp = 1u << draw(3);
        const auto block = 1u << draw(6);
        const auto kv = tp * (1 + draw(4));
        const auto q = kv * (1 + draw(4));
        const auto d = block * (1 + draw(4));
        const auto experts = tp * (2 + draw(12));
        const auto n = tp + draw(4);
        const ModelSpec m{1 + draw(80), q * d, block * tp * (1 + draw(64)), q, kv, d,
                          tp * (1 + draw(32768)), experts, 1 + draw(experts), rates[draw(6)],
                          1 + draw(4), 1 + draw(32768), block};
        const MemoryBudget budget{draw(4096), draw(8192), draw(16384)};
        const Bytes reserve = budget.activation_bytes + budget.graph_bytes + budget.scratch_bytes;
        const auto f = reference(m, 1);
        const auto rank = reference(m, tp);
        const Bytes layer_kv = m.max_context * f.kv_bytes_per_token_per_layer;
        const Bytes full = f.total_model_bytes + layer_kv * m.num_layers;
        CHECK(model_footprint(m).value.total_model_bytes == f.total_model_bytes);
        DevicePool pool;
        // Construct at least one feasible partition with heterogeneous spare capacity.
        std::uint32_t first = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto count = i + 1 == n ? m.num_layers - first : draw(m.num_layers - first + 1);
            const Bytes capacity = reserve + 1 + count * (f.weight_bytes_per_layer + layer_kv) +
                                   (first == 0 ? f.embedding_bytes : 0) +
                                   (first + count == m.num_layers ? f.output_bytes : 0);
            pool.devices.push_back(gpu(capacity + (full / 100) * draw(25)));
            first += count;
        }
        pool.host_ram_bytes = full / 100 * draw(30);
        const auto pp = plan_pipeline_split(m, pool, budget);
        CHECK(pp.ok() && pp.value.shards.size() == n);
        Bytes sum = 0;
        first = 0;
        Bytes min_rank_capacity = largest;
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto& s = pp.value.shards[i];
            CHECK(s.first_layer == first && s.layer_count <= m.num_layers - first);
            CHECK(s.kv_bytes == s.layer_count * layer_kv);
            CHECK(s.reserved_bytes == (s.layer_count ? reserve : 0));
            CHECK(used(s) <= pool.devices[i].vram_bytes);
            if (i < tp) {
                min_rank_capacity = std::min(min_rank_capacity, pool.devices[i].vram_bytes);
            }
            first += s.layer_count;
            CHECK(s.weight_bytes <= f.total_model_bytes - sum);
            sum += s.weight_bytes;
        }
        CHECK(first == m.num_layers && sum == f.total_model_bytes);

        const auto tensor_plan = plan_tensor_parallel(m, pool, tp, budget);
        const Bytes fixed = rank.total_model_bytes + reserve;
        const Bytes per_token = rank.kv_bytes_per_token_per_layer * m.num_layers;
        const auto supported = min_rank_capacity >= fixed ? (min_rank_capacity - fixed) / per_token : 0;
        CHECK(tensor_plan.error == (supported >= m.max_context ? Error::none : Error::out_of_memory));
        CHECK(tensor_plan.value.max_supported_context == std::min(m.max_context, supported));
        CHECK(tensor_plan.value.weight_bytes_per_rank == rank.total_model_bytes);
        CHECK(tensor_plan.value.kv_bytes_per_rank == layer_kv * m.num_layers / tp);

        MoeOptions options;
        options.nvme_bytes = f.total_model_bytes;
        const auto ep = plan_moe_tier_split(m, pool, options, budget);
        CHECK(ep.ok() && ep.value.gpus.size() == n);
        Bytes slot = 0;
        sum = 0;
        first = 0;
        auto verify_range = [&](const ExpertRange& range) {
            CHECK(range.first_slot == slot);
            CHECK(range.weight_bytes == range.count * f.expert_bytes);
            CHECK(range.weight_bytes <= f.total_model_bytes - sum);
            slot += range.count;
            sum += range.weight_bytes;
        };
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto& g = ep.value.gpus[i];
            const auto& b = g.backbone;
            CHECK(b.first_layer == first && b.kv_bytes == b.layer_count * layer_kv);
            CHECK(b.reserved_bytes == (b.layer_count || g.experts.count ? reserve : 0));
            CHECK(used(b) + g.experts.weight_bytes <= pool.devices[i].vram_bytes);
            CHECK(b.weight_bytes <= f.total_model_bytes - sum);
            sum += b.weight_bytes;
            first += b.layer_count;
            verify_range(g.experts);
        }
        verify_range(ep.value.host);
        verify_range(ep.value.nvme);
        CHECK(ep.value.host.weight_bytes <= pool.host_ram_bytes);
        CHECK(ep.value.nvme.weight_bytes <= options.nvme_bytes);
        CHECK(first == m.num_layers && slot == Bytes{m.num_layers} * experts);
        CHECK(sum == f.total_model_bytes);
        CHECK(std::isfinite(ep.value.tokens_per_second) && ep.value.tokens_per_second > 0);

        // Overflow is reported before allocating any placement storage for the bad context.
        auto invalid = m;
        invalid.max_context = largest - draw(1000);
        CHECK(plan_pipeline_split(invalid, pool, budget).error == Error::overflow);

        if (trial < 500) {
            auto tight = sparse();
            tight.num_layers = 1 + draw(8);
            DevicePool limited;
            const auto devices = 2 + draw(4);
            for (unsigned i = 0; i < devices; ++i) {
                limited.devices.push_back(gpu(60 + draw(1800)));
            }
            const int slots = max_slots(limited, tight.num_layers);
            const int needed = static_cast<int>(tight.num_layers * tight.num_experts);
            if (slots >= 0 && slots < needed) {
                limited.host_ram_bytes = static_cast<Bytes>(needed - slots) * 144;
            }
            const auto fit = plan_moe_tier_split(tight, limited, {}, headroom);
            CHECK(fit.ok() == (slots >= 0));
            if (limited.host_ram_bytes) {
                CHECK(fit.value.host.weight_bytes == limited.host_ram_bytes);
                --limited.host_ram_bytes;
                CHECK(plan_moe_tier_split(tight, limited, {}, headroom).error == Error::out_of_memory);
            }
            auto small = m;
            small.num_layers = 1 + draw(8);
            small.num_experts = small.top_k = 1;
            const auto dense = reference(small, 1);
            const auto total = dense.total_model_bytes + small.num_layers * layer_kv;
            DevicePool varied;
            const auto count = 1 + draw(4);
            for (unsigned i = 0; i < count; ++i) {
                varied.devices.push_back(gpu(1 + (total / 100) * draw(110)));
            }
            const auto expected = optimum(small, dense, varied, reserve);
            const auto actual = plan_pipeline_split(small, varied, budget);
            CHECK(actual.ok() == (expected <= 1));
            if (actual.ok()) {
                double peak = 0;
                for (unsigned i = 0; i < count; ++i) {
                    peak = std::max(peak, utilization(used(actual.value.shards[i]),
                                                     varied.devices[i].vram_bytes));
                }
                CHECK(std::abs(peak - expected) <= 1.00001e-9);
            } else {
                CHECK(actual.error == Error::out_of_memory);
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view group = argv[1];
    if (group == "accounting") accounting();
    else if (group == "pipeline") pipeline();
    else if (group == "tensor") tensor();
    else if (group == "tiers") tiers();
    else if (group == "validation") validation();
    else if (group == "randomized") randomized();
    else return 2;
    return 0;
}

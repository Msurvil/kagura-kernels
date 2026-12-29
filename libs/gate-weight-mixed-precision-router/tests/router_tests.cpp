#include "mixed_router/router.hpp"
#include "test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace mixed_router;
using T = TierLocation;
using P = PrecisionKind;
constexpr std::uint64_t full[]{~std::uint64_t{0}};
constexpr Residency all_ram{64, {}, full, full, {}};
constexpr float sensitivity[]{0, 1, 2};

std::vector<Decision> route(LayerView input, Residency maps, Policy policy, std::size_t layer = 0) {
    const auto n = input.expert_ids.size();
    std::vector<Decision> out(n);
    std::vector<std::uint32_t> scratch(n);
    const auto result = route_layer_precision(layer, input, sensitivity, maps, policy, out, scratch);
    CHECK(result.status == RouteStatus::ok);
    CHECK(result.hi_ram_fetches <= policy.max_hi_ram_fetches_per_layer);
    std::size_t fetched = 0;
    for (const auto& d : out) {
        fetched += d.location == T::RAM_HI;
        CHECK(!(d.is_upgraded && d.is_downgraded));
    }
    CHECK(result.hi_ram_fetches == fetched);
    return out;
}

void tier_preference() {
    const std::uint32_t ids[]{63, 64, 65, 129};
    const float weights[]{0.05f, 0.4f, 0.3f, 0.25f};
    const std::uint64_t vram[]{1ULL << 63, 0, 0}, hi[]{full[0], 1, 0};
    const std::uint64_t lo[]{full[0], 3, 0}, disk[]{0, 2, 2};
    const auto routed = route({4, ids, weights}, {130, vram, hi, lo, disk}, {0.2f, 0, 1, 0});
    CHECK(routed[0] == Decision{T::VRAM_HI, P::MXFP4, true, false});
    CHECK(routed[1] == Decision{T::RAM_HI, P::IQ2_XXS, false, false});
    CHECK(routed[2] == Decision{T::RAM_LO, P::IQ1_S, false, true});
    CHECK(routed[3] == Decision{T::NVME_LO, P::IQ1_S, false, true});
    const auto free = route({4, ids, weights}, {130, vram, hi, lo, disk}, {0, 0, 0, 0});
    CHECK(free[0] == Decision{T::VRAM_HI, P::MXFP4, false, false});
    CHECK(free[1].is_downgraded);
}

void test_sensitivity() {
    const std::uint32_t ids[]{2, 1, 0};
    const float weights[]{0.125f, 0.25f, 0.0625f};
    const LayerView input{3, ids, weights};
    const Policy policy{0.25f, 0, 3, 0.5f};
    const auto cold = route(input, all_ram, policy, 0);
    const auto warm = route(input, all_ram, policy, 1);
    const auto hot = route(input, all_ram, policy, 2);
    CHECK(cold[0].location == T::RAM_LO && !cold[0].is_downgraded);
    CHECK(cold[1].location == T::RAM_HI);
    CHECK(warm == cold);
    CHECK(hot[0].location == T::RAM_HI && !hot[0].is_upgraded);
    CHECK(hot[2].location == T::RAM_LO);
    CHECK(route(input, all_ram, {0.25f, 0, 3, 0}, 2) == cold);
}

void top_n() {
    const std::uint32_t ids[]{0, 1, 2, 3, 4, 5, 6, 7};
    const float weights[]{0.1f, 0.4f, 0.2f, 0.3f, 0.2f, 0.2f, 0.1f, 0.5f};
    const LayerView input{4, ids, weights};
    const auto out = route(input, all_ram, {1, 2, 4, 0});
    for (std::size_t i = 0; i < out.size(); ++i) {
        CHECK((out[i].location == T::RAM_HI) == (i == 1 || i == 3 || i == 4 || i == 7));
    }
    for (const auto& d : route(input, all_ram, {1, 99, 8, 0})) {
        CHECK(d.location == T::RAM_HI);
    }
}

void priority() {
    const std::uint32_t ids[]{1, 0, 2, 3, 4, 5};
    const float weights[]{0.1f, 0.05f, 0.09f, 0.3f, 0.45f, 0.25f};
    const auto out = route({3, ids, weights}, all_ram, {0.2f, 1, 2, 0}, 2);
    CHECK(out[0].is_downgraded && !out[1].is_downgraded);
    CHECK(out[3].location == T::RAM_HI && out[4].location == T::RAM_HI);
    CHECK(out[5].is_downgraded);
}

void ties() {
    const std::uint32_t ids[]{5, 4, 3, 2, 1, 0};
    const float weights[]{-0.0f, 0.5f, 0.5f, 0, 0.5f, 0.5f};
    const LayerView input{3, ids, weights};
    for (std::size_t cap = 0; cap <= 6; ++cap) {
        const Policy policy{0, 0, cap, 0};
        const auto a = route(input, all_ram, policy);
        const std::size_t order[]{1, 2, 4, 5, 0, 3};
        for (std::size_t j = 0; j < 6; ++j) {
            CHECK((a[order[j]].location == T::RAM_HI) == (j < cap));
        }
        CHECK(route(input, all_ram, policy, 1) == a);
    }
}

void hard_budget() {
    const std::uint32_t ids[]{3, 4, 3, 4, 3, 4};
    const float weights[]{0.9f, 0.1f, 0.75f, 0.25f, 0.4f, 0.6f};
    const LayerView input{2, ids, weights};
    for (std::size_t cap = 0; cap <= 7; ++cap) {
        const auto out = route(input, all_ram, {0, 2, cap, 0});
        std::size_t granted = 0;
        for (const auto& d : out) {
            granted += d.location == T::RAM_HI;
            CHECK(d.is_downgraded == (d.location == T::RAM_LO));
        }
        CHECK(granted == std::min(cap, out.size()));
    }
}

void mandatory() {
    const std::uint32_t ids[]{0, 1};
    const float weights[]{0.9f, 0.1f};
    const std::uint64_t lo[]{1};
    const Residency maps{2, {}, full, lo, {}};
    const LayerView input{2, ids, weights};
    const auto out = route(input, maps, {0.5f, 0, 1, 0});
    CHECK(out[0].is_downgraded);
    CHECK(out[1] == Decision{T::RAM_HI, P::IQ2_XXS, true, false});
    Decision output[2];
    std::uint32_t scratch[2];
    const auto r = route_layer_precision(0, input, sensitivity, maps, {0, 0, 0, 0}, output, scratch);
    CHECK(r.status == RouteStatus::infeasible_budget && r.hi_ram_fetches == 0);
}

void invalid_inputs() {
    std::uint32_t ids[]{1, 2};
    float weights[]{1, 0};
    LayerView view{2, ids, weights};
    Decision out[2];
    std::uint32_t scratch[2];
    auto status = [&](Residency maps, Policy p = {}) {
        return route_layer_precision(0, view, sensitivity, maps, p, out, scratch).status;
    };
    using S = RouteStatus;
    CHECK(status({64, {}, {}, {}, {}}) == S::missing_expert);
    CHECK(status({65, full, {}, {}, {}}) == S::invalid_input);
    CHECK(status(all_ram, {-1, 1, 1, 1}) == S::invalid_input);
    CHECK(status(all_ram, {0, 1, 1, std::numeric_limits<float>::infinity()}) == S::invalid_input);
    CHECK(route_layer_precision(0, view, sensitivity, all_ram, {}, out, {}).status == S::insufficient_storage);
    CHECK(route_layer_precision(0, view, sensitivity, all_ram, {}, {}, scratch).status == S::insufficient_storage);
    CHECK(route_layer_precision(3, view, sensitivity, all_ram, {}, out, scratch).status == S::invalid_input);
    const float invalid[]{-1};
    CHECK(route_layer_precision(0, view, invalid, all_ram, {}, out, scratch).status == S::invalid_input);
    ids[1] = 64;
    CHECK(status(all_ram) == S::invalid_input);
    ids[1] = 1;
    weights[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(status(all_ram) == S::invalid_input);
    weights[1] = -0.1f;
    CHECK(status(all_ram) == S::invalid_input);
    weights[1] = 0;
    view.top_k = 0;
    CHECK(status(all_ram) == S::invalid_input);
    view.top_k = 3;
    CHECK(status(all_ram) == S::invalid_input);
    view = {1, ids, {}};
    CHECK(status(all_ram) == S::invalid_input);
    view = {1, {}, {}};
    CHECK(status(all_ram) == S::ok);
}

// A deliberately simple reference for layers with a low copy of every expert.
std::vector<Decision> sorted_reference(LayerView view, Residency maps, Policy policy, float s) {
    const auto [k, ids, w] = view;
    std::vector<Decision> out(ids.size());
    std::vector<std::size_t> row(k), requests;
    auto earlier = [w](auto i, auto j) { return w[i] != w[j] ? w[i] > w[j] : i < j; };
    for (std::size_t start = 0; start < ids.size(); start += k) {
        std::iota(row.begin(), row.end(), start);
        std::sort(row.begin(), row.end(), earlier);
        for (std::size_t rank = 0; rank < k; ++rank) {
            const auto i = row[rank];
            const auto has = [id = ids[i]](auto map) {
                return (map[id / 64] >> (id % 64)) & 1;
            };
            const bool want = rank < policy.top_n_force_hi ||
                              w[i] * (1.0 + double(s) * policy.sensitivity_boost) >= policy.tau_gate;
            if (has(maps.vram_hi)) {
                out[i] = {T::VRAM_HI, P::MXFP4, !want, false};
            } else {
                out[i] = {has(maps.ram_lo) ? T::RAM_LO : T::NVME_LO, P::IQ1_S, false, want};
                if (want && has(maps.ram_hi)) {
                    requests.push_back(i);
                }
            }
        }
    }
    std::sort(requests.begin(), requests.end(), earlier);
    for (std::size_t i = 0; i < std::min(requests.size(), policy.max_hi_ram_fetches_per_layer); ++i) {
        out[requests[i]] = {T::RAM_HI, P::IQ2_XXS, false, false};
    }
    return out;
}

void reference() {
    std::mt19937_64 rng(1234);
    for (int trial = 0; trial < 1200; ++trial) {
        const auto k = static_cast<std::size_t>(1 + rng() % 80);
        const auto n = k * static_cast<std::size_t>(1 + rng() % 6);
        std::vector<std::uint32_t> ids(n);
        std::vector<float> w(n);
        for (std::size_t i = 0; i < n; ++i) {
            ids[i] = static_cast<std::uint32_t>(rng() % 130);
            w[i] = trial % 3 == 0 ? std::bit_cast<float>(static_cast<std::uint32_t>(rng() % 0x7f800000U))
                                  : static_cast<float>(rng() % 17) / 16;
        }
        const std::uint64_t vram[]{rng(), rng(), rng()}, hi[]{rng(), rng(), rng()};
        const std::uint64_t lo[]{rng(), rng(), rng()}, disk[]{full[0], full[0], full[0]};
        const Residency maps{130, vram, hi, lo, disk};
        const Policy policy{static_cast<float>(rng() % 12) / 8,
                            static_cast<std::size_t>(rng() % (k + 2)),
                            static_cast<std::size_t>(rng() % (n / 4 + 1)), 0.75f};
        const auto layer = static_cast<std::size_t>(rng() % 3);
        const LayerView view{k, ids, w};
        CHECK(route(view, maps, policy, layer) ==
              sorted_reference(view, maps, policy, sensitivity[layer]));
    }
}

void monotonicity() {
    std::mt19937 rng(77);
    std::array<std::uint32_t, 48> ids{};
    std::array<float, 48> weights{};
    for (int trial = 0; trial < 50; ++trial) {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<std::uint32_t>(rng() % 64);
            weights[i] = static_cast<float>(rng() % 256) / 256;
        }
        std::uint64_t vram[]{0};
        const Residency maps{64, vram, full, full, full};
        const LayerView view{8, ids, weights};
        Policy policy{0, 1, static_cast<std::size_t>(rng() % 20), 0.25f};
        std::array<double, 11> previous{};
        for (unsigned bits = 0; bits <= 64; bits += 4) {
            double last = 0;
            for (std::size_t step = 0; step < previous.size(); ++step) {
                policy.tau_gate = 1.25f - static_cast<float>(step) / 8;
                const auto out = route(view, maps, policy, 1);
                double mass = 0;
                for (std::size_t i = 0; i < out.size(); ++i) {
                    if (out[i].precision != P::IQ1_S) {
                        mass += weights[i];
                    }
                }
                CHECK(mass >= previous[step] && mass >= last);
                previous[step] = last = mass;
            }
            vram[0] = (vram[0] << 4) | 15;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    return run_test(argc, argv, {
        {"tier_preference", tier_preference}, {"sensitivity", test_sensitivity},
        {"top_n", top_n}, {"priority", priority}, {"ties", ties}, {"hard_budget", hard_budget},
        {"mandatory", mandatory}, {"invalid_inputs", invalid_inputs}, {"reference", reference},
        {"monotonicity", monotonicity}
    });
}

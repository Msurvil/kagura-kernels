// SPDX-License-Identifier: MIT
#include "moe_route/route.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace moe_route;
using std::size_t;
using std::uint32_t;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float qnan = std::numeric_limits<float>::quiet_NaN();
constexpr float largest = std::numeric_limits<float>::max();
constexpr Backend backends[] = {Backend::Scalar, Backend::AVX2, Backend::Auto};

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Failure at line %d: %s\n", __LINE__, #expr); \
    std::exit(1); \
} } while (false)

struct Buffers {
    std::array<float, 512> raw{};
    std::array<GroupScore, 256> groups{};
    std::array<Route, 32 * 256> routes{};
    Workspace workspace() { return {raw, groups}; }
};

void check_exact(std::span<const Route> a, std::span<const Route> b) {
    CHECK(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].expert_id == b[i].expert_id);
        CHECK(std::isfinite(a[i].weight) && a[i].weight >= 0);
        CHECK(std::bit_cast<uint32_t>(a[i].weight) == std::bit_cast<uint32_t>(b[i].weight));
    }
}

void check_ids(std::span<const Route> actual, std::initializer_list<uint32_t> expected) {
    CHECK(actual.size() >= expected.size());
    size_t i = 0;
    for (uint32_t id : expected) CHECK(actual[i++].expert_id == id);
}

std::vector<float> random_values(size_t n, std::mt19937& random, float magnitude) {
    std::vector<float> result(n);
    for (float& x : result) {
        x = (static_cast<float>(random() >> 8) / 8388608.0f - 1.0f) * magnitude;
    }
    return result;
}

void parity_case(std::span<const float> x, size_t tokens, TopK opt, Grouping cfg,
                 std::span<const float> bias) {
    Buffers a, b;
    const size_t n = tokens * opt.k;
    const auto run = [&](Backend backend, Buffers& buf) {
        if (cfg.n_group) {
            return route_sigmoid_grouped_topk_batch(x, tokens, opt, cfg, bias, buf.routes,
                                                    buf.workspace(), backend);
        }
        return route_softmax_topk_batch(x, tokens, opt, buf.routes, buf.workspace(), backend);
    };
    CHECK(run(Backend::Scalar, a) == Status::Ok);
    CHECK(run(Backend::AVX2, b) == Status::Ok);
    check_exact({a.routes.data(), n}, {b.routes.data(), n});
    // Check every score of the last row, including unselected experts.
    for (size_t i = 0; i < x.size() / tokens; ++i) {
        CHECK(std::bit_cast<uint32_t>(a.raw[i]) == std::bit_cast<uint32_t>(b.raw[i]));
    }
    CHECK(run(Backend::Auto, a) == Status::Ok);
    check_exact({a.routes.data(), n}, {b.routes.data(), n});
}

void parity() {
    CHECK(best_backend() == Backend::AVX2);
    std::mt19937 random(503);
    for (size_t e : {8u, 16u, 64u, 128u, 256u}) {
        const auto bias = random_values(e, random, 0.14f);
        const size_t groups = std::min<size_t>(8, e / 4);
        for (size_t tokens : {1u, 4u, 8u, 32u}) {
            auto x = random_values(tokens * e, random, 9.0f);
            for (size_t k : {1u, 2u, 4u, 6u, 8u}) {
                for (bool renorm : {false, true}) {
                    TopK opt{k, renorm, 1.73f};
                    parity_case(x, tokens, opt, {}, {});
                    const Grouping cfg{groups, std::max(groups / 2, (k + 3) / 4)};
                    parity_case(x, tokens, opt, cfg, bias);
                    parity_case(x, tokens, opt, cfg, {});
                }
            }
        }
    }
    // Stress tied cutoffs, sparse NaNs, saturating sigmoid and the transition
    // to subnormal exp results on both sides of SIMD block boundaries.
    constexpr float values[]{-inf, qnan, -largest, -104, -103.9f, -98, -87, -16, -0.0f,
                             0, 0.001f, 0.2f, 1, 1, 1, 8, 17, 90, largest, inf};
    for (size_t e : {1u, 7u, 31u, 65u, 127u, 256u}) {
        auto x = random_values(e * 32, random, 1.0f);
        for (float& v : x) v = values[random() % std::size(values)];
        for (size_t k = 1; k <= std::min<size_t>(10, e); ++k) {
            parity_case(x, 32, {k, false}, {}, {});
            parity_case(x, 32, {k}, {1, 1, 1}, {});
        }
        if (e == 256) {
            parity_case(x, 32, {8}, {8, 4}, {});
            parity_case(x, 32, {6, false}, {8, 4}, random_values(e, random, 0.2f));
        }
    }

    for (size_t width : {1u, 3u, 7u, 9u, 15u, 17u, 23u, 32u}) {
        const size_t e = 5 * width;
        const auto bias = random_values(e, random, 1.0f);
        auto x = random_values(e * 17 + 1, random, 115.0f);
        for (size_t i = 1; i < x.size(); i += 29) x[i] = qnan;
        auto input = std::span(x).subspan(1);
        parity_case(input, 17, {e, false}, {}, {});
        for (size_t m = 1; m <= std::min<size_t>(5, width); ++m) {
            parity_case(input, 17, {3 * width}, {5, 3, m}, bias);
            parity_case(input, 17, {std::min<size_t>(8, 3 * width)}, {5, 3, m}, {});
        }
    }
}

// Independent oracle for ordinary finite logits. Full sorting and double
// libm arithmetic make this insensitive to the kernels' selection strategy.
std::vector<Route> oracle(std::span<const float> x, TopK opt, Grouping cfg,
                          std::span<const float> bias) {
    const size_t e = x.size();
    const double peak = *std::max_element(x.begin(), x.end());
    std::vector<double> mass(e), score(e);
    for (size_t i = 0; i < e; ++i) {
        mass[i] = cfg.n_group ? 1.0 / (1.0 + std::exp(-static_cast<double>(x[i])))
                              : std::exp(x[i] - peak);
        score[i] = mass[i] + (bias.empty() ? 0 : bias[i]);
    }
    std::vector<size_t> ids(e);
    std::iota(ids.begin(), ids.end(), 0);
    if (cfg.n_group) {
        const size_t width = e / cfg.n_group;
        std::vector<double> sum(cfg.n_group);
        std::vector<size_t> order(cfg.n_group);
        std::iota(order.begin(), order.end(), 0);
        for (size_t g = 0; g < cfg.n_group; ++g) {
            std::vector<double> values(width);
            std::copy_n(score.data() + g * width, width, values.begin());
            std::sort(values.begin(), values.end(), std::greater<>{});
            sum[g] = std::accumulate(values.data(), values.data() + cfg.group_score_top_m, 0.0);
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return sum[a] > sum[b];
        });
        std::erase_if(ids, [&](size_t id) {
            return static_cast<size_t>(std::find(order.begin(), order.end(), id / width) -
                                       order.begin()) >= cfg.topk_group;
        });
    }
    std::stable_sort(ids.begin(), ids.end(), [&](size_t a, size_t b) {
        return score[a] > score[b];
    });
    ids.resize(opt.k);
    double denominator = cfg.n_group ? 1.0 : std::accumulate(mass.begin(), mass.end(), 0.0);
    if (opt.renormalize) {
        denominator = 0;
        for (size_t id : ids) denominator += mass[id];
    }
    std::vector<Route> expected;
    for (size_t id : ids) {
        expected.push_back({static_cast<uint32_t>(id),
                            static_cast<float>(opt.routed_scaling_factor * mass[id] / denominator)});
    }
    return expected;
}

void reference() {
    std::mt19937 random(193);
    Buffers buf;
    for (size_t e : {8u, 16u, 40u, 64u, 128u, 256u}) {
        const auto x = random_values(5 * e, random, 4.5f);
        const auto bias = random_values(e, random, 0.35f);
        for (Grouping cfg : {Grouping{}, Grouping{2, 1, 1}, Grouping{2, 1, 3},
                             Grouping{8, 4, 2}, Grouping{4, 3, 2}, Grouping{2, 2, 1}}) {
            if (cfg.n_group && cfg.group_score_top_m > e / cfg.n_group) continue;
            const size_t eligible = cfg.n_group ? cfg.topk_group * (e / cfg.n_group) : e;
            for (size_t k : {1u, 4u, 8u, 13u}) {
                if (k > eligible) continue;
                for (bool renorm : {false, true}) {
                    const TopK opt{k, renorm, 2.25f};
                    const auto correction = cfg.n_group && k != 4 ? std::span(bias) :
                                                                  std::span<const float>{};
                    for (Backend backend : backends) {
                        if (!backend_available(backend)) continue;
                        const Status status = cfg.n_group
                            ? route_sigmoid_grouped_topk_batch(x, 5, opt, cfg, correction,
                                                              buf.routes, buf.workspace(), backend)
                            : route_softmax_topk_batch(x, 5, opt, buf.routes, buf.workspace(), backend);
                        CHECK(status == Status::Ok);
                        for (size_t t = 0; t < 5; ++t) {
                            const auto expected = oracle(std::span(x).subspan(t * e, e),
                                                         opt, cfg, correction);
                            for (size_t j = 0; j < k; ++j) {
                                const Route got = buf.routes[t * k + j];
                                CHECK(got.expert_id == expected[j].expert_id);
                                CHECK(std::abs(got.weight - expected[j].weight) <=
                                      4e-7f * expected[j].weight);
                            }
                        }
                    }
                }
            }
        }
    }
}

void ties() {
    Buffers buf;
    std::array<float, 256> x{}, bias{};
    for (Backend backend : backends) {
        if (!backend_available(backend)) continue;
        x.fill(0);
        bias.fill(0);
        for (size_t k : {1u, 2u, 4u, 6u, 8u, 9u, 128u}) {
            CHECK(route_softmax_topk(x, {k}, buf.routes, buf.workspace(), backend) == Status::Ok);
            for (size_t j = 0; j < k; ++j) CHECK(buf.routes[j].expert_id == j);
            for (size_t m : {1u, 2u, 3u, 32u}) {
                CHECK(route_sigmoid_grouped_topk(x, {k}, {8, 4, m}, bias, buf.routes,
                                                 buf.workspace(), backend) == Status::Ok);
                for (size_t j = 0; j < k; ++j) {
                    CHECK(buf.routes[j].expert_id == j);
                    CHECK(buf.routes[j].weight == 1.0f / static_cast<float>(k));
                }
            }
        }
        // Repeated maxima span SIMD lanes and group boundaries.
        for (size_t i = 0; i < x.size(); ++i) x[i] = i % 7 == 1 ? 2.0f : -1.0f;
        CHECK(route_softmax_topk(x, {8}, buf.routes, buf.workspace(), backend) == Status::Ok);
        check_ids(buf.routes, {1, 8, 15, 22, 29, 36, 43, 50});
        CHECK(route_sigmoid_grouped_topk(x, {8}, {8, 4}, {}, buf.routes, buf.workspace(),
                                         backend) == Status::Ok);
        check_ids(buf.routes, {1, 8, 15, 22, 29, 36, 43, 50});

        // Group 6 beats group 2 but their best experts tie. A third group
        // ties group 2 at the cutoff. Bias must never enter the output.
        x.fill(0);
        bias[192] = bias[64] = bias[224] = 1;
        bias[193] = 0.5f;
        CHECK(route_sigmoid_grouped_topk(x, {4, false, 3}, {8, 2}, bias,
                                         buf.routes, buf.workspace(), backend) == Status::Ok);
        check_ids(buf.routes, {64, 192, 193, 65});
        for (size_t i = 0; i < 4; ++i) CHECK(buf.routes[i].weight == 1.5f);
    }
}

void extremes() {
    Buffers b;
    auto& out = b.routes;
    for (Backend backend : backends) {
        if (!backend_available(backend)) continue;
        std::array<float, 9> x{qnan, inf, -inf, 1, inf, -largest, 0, qnan, inf};
        CHECK(route_softmax_topk(x, {9, false, 3}, out, b.workspace(), backend) == Status::Ok);
        check_ids(out, {1, 4, 8, 2, 3, 5, 6, 0, 7});
        for (size_t i = 0; i < 9; ++i) CHECK(out[i].weight == (i < 3 ? 1.0f : 0.0f));
        CHECK(route_softmax_topk(x, {2}, out, b.workspace(), backend) == Status::Ok);
        CHECK(out[0].weight == 0.5f && out[1].weight == 0.5f);

        x = {qnan, -inf, -largest, largest, 5000, -5000, inf, -0.0f, 0};
        std::array<float, 9> bias{largest};
        CHECK(route_sigmoid_grouped_topk(x, {9, false}, {3, 3}, bias, out,
                                         b.workspace(), backend) == Status::Ok);
        check_ids(out, {3, 4, 6, 7, 8, 1, 2, 5, 0});
        CHECK(out[0].weight == 1 && out[3].weight == 0.5f && out[8].weight == 0);
        x[6] = largest;
        CHECK(route_softmax_topk(x, {2, false}, out, b.workspace(), backend) == Status::Ok);
        check_ids(out, {3, 6});
        CHECK(out[0].weight == 0.5f && out[1].weight == 0.5f);

        x.fill(-inf);
        x[0] = qnan;
        CHECK(route_softmax_topk(x, {3, false}, out, b.workspace(), backend) == Status::Ok);
        check_ids(out, {1, 2, 3});
        CHECK(out[0].weight == 0.125f);
        CHECK(route_sigmoid_grouped_topk(x, {3}, {3, 1}, bias, out,
                                         b.workspace(), backend) == Status::Ok);
        check_ids(out, {1, 2, 0});
        for (size_t i = 0; i < 3; ++i) CHECK(out[i].weight == 0);
        x.fill(qnan);
        CHECK(route_softmax_topk(x, {8}, out, b.workspace(), backend) == Status::Ok);
        check_ids(out, {0, 1, 2, 3, 4, 5, 6, 7});
        CHECK(out[0].weight == 0);
        CHECK(route_sigmoid_grouped_topk(x, {4}, {3, 2}, {}, out,
                                         b.workspace(), backend) == Status::Ok);
        check_ids(out, {0, 1, 2, 3});
        CHECK(out[0].weight == 0);

        // The exponential split retains subnormals, including the last
        // representable nonzero value. A tiny denominator must not overflow.
        x = {-104, -103.9f, -101, -100, -99, -93, -89, -88, -87};
        CHECK(route_sigmoid_grouped_topk(x, {9, false}, {1, 1}, {}, out,
                                         b.workspace(), backend) == Status::Ok);
        CHECK(out[8].weight == 0 && out[7].weight == std::numeric_limits<float>::denorm_min());
        for (size_t i = 0; i < x.size(); ++i) {
            const float expected = static_cast<float>(std::exp(static_cast<double>(x[8 - i])));
            CHECK(std::abs(out[i].weight - expected) <= 2 * std::numeric_limits<float>::denorm_min());
        }
        CHECK(route_sigmoid_grouped_topk(x, {1}, {1, 1}, {}, out, b.workspace(), backend)
              == Status::Ok);
        CHECK(out[0].weight == 1);

        // Top-2 group sum would overflow in float and falsely tie group 0.
        std::array<float, 16> zeros{}, huge{};
        huge[0] = huge[1] = largest * 0.75f;
        huge[10] = huge[11] = largest;
        CHECK(route_sigmoid_grouped_topk(zeros, {2}, {2, 1}, huge, out,
                                         b.workspace(), backend) == Status::Ok);
        check_ids(out, {10, 11});
    }
}

void validation() {
    Buffers b;
    std::array<float, 16> x{}, bias{};
    auto& out = b.routes;
    out[0] = {999, 42};
    const auto w = b.workspace();
    for (TopK invalid : {TopK{0}, TopK{17}, TopK{2, false, qnan}, TopK{2, true, inf},
                         TopK{2, false, -1}}) {
        CHECK(route_softmax_topk(x, invalid, out, w) == Status::InvalidArgument);
    }
    for (size_t t : {0u, 3u, 33u}) {
        CHECK(route_softmax_topk_batch(x, t, {1}, out, w) == Status::InvalidArgument);
    }
    CHECK(route_softmax_topk({}, {1}, out, w) == Status::InvalidArgument);
    CHECK(route_softmax_topk(x, {2}, {}, w) == Status::InsufficientBuffer);
    CHECK(route_softmax_topk(x, {2}, out, {}) == Status::InsufficientBuffer);
    CHECK(route_softmax_topk_batch(x, 4, {3}, std::span(out).first(11), w)
          == Status::InsufficientBuffer);
    CHECK(route_softmax_topk(x, {1}, out, w, static_cast<Backend>(99)) == Status::UnsupportedBackend);
    CHECK(backend_available(Backend::Auto) && backend_available(Backend::Scalar));
    if (!backend_available(Backend::AVX2)) {
        CHECK(best_backend() == Backend::Scalar);
        CHECK(route_softmax_topk(x, {1}, out, w, Backend::AVX2) == Status::UnsupportedBackend);
    }
    for (Grouping bad : {Grouping{0, 1}, Grouping{3, 2}, Grouping{2, 3}, Grouping{4, 0},
                         Grouping{4, 1, 0}, Grouping{4, 1, 5}, Grouping{8, 1, 2}}) {
        CHECK(route_sigmoid_grouped_topk(x, {3}, bad, {}, out, w) == Status::InvalidArgument);
    }
    CHECK(route_sigmoid_grouped_topk(x, {1}, {4, 2}, std::span(bias).first(2), out, w)
          == Status::InvalidArgument);
    CHECK(route_sigmoid_grouped_topk(x, {1}, {4, 2}, {}, out, {w.scores, w.groups.first(3)})
          == Status::InsufficientBuffer);
    CHECK(route_sigmoid_grouped_topk(x, {1}, {4, 2, 3}, {}, out, {w.scores.first(18), w.groups})
          == Status::InsufficientBuffer);
    for (Backend backend : backends) {
        if (!backend_available(backend)) continue;
        for (float invalid : {qnan, inf, -inf}) {
            bias[15] = invalid;
            CHECK(route_sigmoid_grouped_topk(x, {3}, {4, 1}, bias, out, w, backend)
                  == Status::InvalidArgument);
        }
    }
    CHECK(out[0].expert_id == 999 && out[0].weight == 42);
}

void csr() {
    std::mt19937 random(97);
    Buffers b;
    const size_t e = 128, k = 8;
    std::array<size_t, e + 1> offsets{};
    std::array<uint32_t, 32 * k> indices{};
    for (size_t t = 1; t <= 32; ++t) {
        auto x = random_values(e * t, random, 5);
        const auto routes = std::span(b.routes).first(t * k);
        CHECK(route_sigmoid_grouped_topk_batch(x, t, {k}, {8, 4}, {}, routes, b.workspace())
              == Status::Ok);
        CHECK(build_expert_csr(routes, t, k, e, offsets, indices) == Status::Ok);
        CHECK(offsets[0] == 0 && offsets[e] == t * k);
        std::vector<std::vector<uint32_t>> recovered(t);
        for (size_t id = 0; id < e; ++id) {
            CHECK(offsets[id] <= offsets[id + 1]);
            for (size_t j = offsets[id]; j < offsets[id + 1]; ++j) {
                CHECK(indices[j] < t);
                if (j > offsets[id]) CHECK(indices[j - 1] < indices[j]);
                recovered[indices[j]].push_back(static_cast<uint32_t>(id));
            }
        }
        for (size_t row = 0; row < t; ++row) {
            CHECK(recovered[row].size() == k);
            for (size_t j = 0; j < k; ++j) {
                const uint32_t id = routes[row * k + j].expert_id;
                CHECK(std::binary_search(recovered[row].begin(), recovered[row].end(), id));
            }
        }
    }
    const auto one = std::span(b.routes).first(1);
    CHECK(build_expert_csr(one, 1, 1, e, {}, indices) == Status::InsufficientBuffer);
    CHECK(build_expert_csr(one, 1, 1, e, offsets, {}) == Status::InsufficientBuffer);
    CHECK(build_expert_csr(one, 2, 1, e, offsets, indices) == Status::InvalidArgument);
    one[0].expert_id = e;
    CHECK(build_expert_csr(one, 1, 1, e, offsets, indices) == Status::InvalidArgument);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view test{argv[1]};
    if (test == "parity") {
        if (!moe_route::backend_available(moe_route::Backend::AVX2)) return 77;
        parity();
    } else if (test == "reference") reference();
    else if (test == "ties") ties();
    else if (test == "extremes") extremes();
    else if (test == "validation") validation();
    else if (test == "csr") csr();
    else return 1;
}

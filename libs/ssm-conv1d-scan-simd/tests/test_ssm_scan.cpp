// SPDX-License-Identifier: MIT
#include "ssm_scan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

std::size_t allocation_count() noexcept;

namespace {
using namespace ssm_scan;
using Vec = std::vector<float>;
using View = std::span<const float>;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); \
    std::exit(EXIT_FAILURE); } } while (false)

Vec data(std::size_t size, float scale = 1.f, float offset = 0.f) {
    static std::uint32_t seed = 314159265u;
    Vec result(size);
    for (auto& value : result) {
        seed = seed * 1664525u + 1013904223u;
        value = offset + scale * (static_cast<float>(seed >> 8) / 8388608.f - 1.f);
    }
    return result;
}

double max_error = 0;
void close(View actual, View expected) {
    CHECK(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        if (!(error < 1e-5)) {
            std::fprintf(stderr, "index %zu: %.9g vs %.9g, error %.9g\n",
                         i, actual[i], expected[i], error);
            std::exit(EXIT_FAILURE);
        }
        max_error = std::max(max_error, error);
    }
}

void exact(View actual, View expected) {
    CHECK(actual.size() == expected.size());
    CHECK(actual.empty() || std::memcmp(actual.data(), expected.data(), actual.size_bytes()) == 0);
}

constexpr Backend backends[] = {Backend::Scalar, Backend::Auto, Backend::AVX2};

void dispatch() {
    CHECK(backend_available(Backend::Auto));
    CHECK(backend_available(Backend::Scalar));
    CHECK(default_backend() == (backend_available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    const auto invalid = static_cast<Backend>(77);
    CHECK(!backend_available(invalid));
    const Vec w = data(6), x = data(2);
    const Conv1d p{2, 3, w};
    Vec state = data(4), y = data(2);
    const Vec saved = state, out = y;
    CHECK(!conv1d_decode_step(p, state, x, y, invalid));
    if (!backend_available(Backend::AVX2)) CHECK(!conv1d_decode_step(p, state, x, y, Backend::AVX2));
    CHECK(!conv1d_decode_step({2, 5, w}, state, x, y));
    CHECK(!conv1d_decode_step({2, 3, View(w).first(5)}, state, x, y));
    CHECK(!conv1d_decode_step({2, 3, w, View(x).first(1)}, state, x, y));
    CHECK(!conv1d_decode_step(p, std::span(state).first(3), x, y));
    CHECK(!conv1d_decode_step(p, state, w, y));
    CHECK(!conv1d_prefill_chunk({0, 3, {}}, state, x, y));
    CHECK(!conv1d_prefill_chunk(p, state, {}, {}));
    CHECK(!conv1d_prefill_chunk(p, state, View(w).first(3), y));
    Vec many(514);
    CHECK(!conv1d_prefill_chunk(p, state, many, many));
    CHECK(!ssm_recurrence_step({w, x, x, x}, state, x, y));
    CHECK(!gated_delta_step({2, 1, 1, x, x, x, x, x}, state, y));
    const auto big = std::numeric_limits<std::size_t>::max() / 2 + 2;
    CHECK(!gated_delta_step({2, big, 1, x, x, x, x, x}, state, y));
    CHECK(!copy_state(x, state));
    exact(state, saved);
    exact(y, out);

    Vec h = data(32), decay = data(32), b = data(16);
    const Vec h0 = h;
    CHECK(!ssm_recurrence_step({decay, b, x, x}, h, x, y));
    CHECK(!ssm_recurrence_step({decay, b, b, x}, h, x, std::span(y).first(1)));
    CHECK(!ssm_recurrence_step({decay, b, b, x}, h, x, y, invalid));
    exact(h, h0);
    CHECK(!gated_delta_step({2, 2, 1, saved, saved, x, x, {}}, state, y));
    CHECK(!gated_delta_step({2, 2, 1, saved, saved, x, x, x}, state, y, invalid));
    exact(state, saved);
    exact(y, out);
}

void conv_case(std::size_t d, std::size_t k, std::size_t t, bool silu, bool bias) {
    const auto weights = data(k * d), biases = data(bias ? d : 0);
    const Conv1d p{d, k, weights, biases, silu};
    const auto initial = data((k - 1) * d);
    const auto x = data(t * d);
    Vec sequence = initial;
    sequence.insert(sequence.end(), x.begin(), x.end());
    Vec reference(t * d);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        double sum = bias ? biases[i % d] : 0;
        for (std::size_t j = 0; j < k; ++j)
            sum += static_cast<double>(sequence[i + j * d]) * weights[j * d + i % d];
        reference[i] = static_cast<float>(silu ? sum / (1 + std::exp(-sum)) : sum);
    }
    Vec scalar(t * d);
    for (Backend mode : {Backend::Scalar, Backend::AVX2}) {
        if (!backend_available(mode)) continue;
        auto h = initial;
        Vec y(t * d);
        CHECK(conv1d_prefill_chunk(p, h, x, y, mode));
        exact(h, View(sequence).last(initial.size()));
        close(y, reference);
        if (mode == Backend::Scalar) scalar = y;
        else close(y, scalar);

        auto single = initial;
        Vec steps(t * d);
        for (std::size_t i = 0; i < t; ++i) {
            CHECK(conv1d_decode_step(p, single, View(x).subspan(i * d, d),
                                     std::span(steps).subspan(i * d, d), mode));
        }
        exact(steps, y);
        exact(single, h);

        auto inplace = x;
        auto split = initial;
        for (std::size_t start = 0; start < t; start += 7) {
            auto chunk = std::span(inplace).subspan(start * d, std::min(t - start, std::size_t{7}) * d);
            CHECK(conv1d_prefill_chunk(p, split, chunk, chunk, mode));
        }
        exact(inplace, y);
        exact(split, h);
    }
}

void conv() {
    for (std::size_t k : {3u, 4u, 8u}) {
        for (std::size_t t = 1; t <= 256; ++t) conv_case(11, k, t, t % 2 == 0, t % 3 != 0);
        for (std::size_t d : {1u, 7u, 8u, 16u, 33u, 64u, 129u}) {
            conv_case(d, k, 1, true, false);
            conv_case(d, k, 256, false, true);
            conv_case(d, k, 19, true, true);
        }
    }
    // Sweep the vector exponential's reduction intervals and fallback.
    const std::size_t d = 4096;
    Vec w(3 * d), state(2 * d), x(d), expected(d), y(d);
    for (std::size_t i = 0; i < d; ++i) {
        w[2 * d + i] = 1;
        x[i] = static_cast<float>(i) / 16 - 128;
        expected[i] = static_cast<float>(x[i] / (1 + std::exp(-static_cast<double>(x[i]))));
    }
    CHECK(conv1d_decode_step({d, 3, w, {}, true}, state, x, y));
    close(y, expected);
}

void recurrence() {
    for (std::size_t d : {1u, 7u, 16u, 37u, 128u}) {
        for (std::size_t s : {16u, 64u, 128u}) {
            auto decay = data(d * s, .5f, .5f);
            decay[0] = 0;
            decay.back() = 1;
            const auto b = data(s), c = data(s), skip = data(d);
            const Recurrence p{decay, b, c, skip};
            auto h = data(d * s), simd = h, expected_h = h;
            Vec y(d), simd_y(d), expected_y(d);
            for (int step = 0; step < 24; ++step) {
                const auto x = data(d);
                for (std::size_t i = 0; i < d; ++i) {
                    double sum = static_cast<double>(skip[i]) * x[i];
                    for (std::size_t j = 0; j < s; ++j) {
                        const auto idx = i * s + j;
                        const double old = expected_h[idx];
                        expected_h[idx] = static_cast<float>(decay[idx] * old +
                                                            static_cast<double>(b[j]) * x[i]);
                        sum += static_cast<double>(c[j]) * expected_h[idx];
                    }
                    expected_y[i] = static_cast<float>(sum);
                }
                CHECK(ssm_recurrence_step(p, h, x, y, Backend::Scalar));
                CHECK(ssm_recurrence_step(p, simd, x, simd_y, default_backend()));
                close(simd, h);
                close(simd_y, y);
                close(simd, expected_h);
                close(simd_y, expected_y);
                close(h, expected_h);
                close(y, expected_y);
            }
        }
    }

    // Unforced state must stay bounded, including both endpoints of decay.
    const Vec rates{0.f, .125f, .5f, .999f, 1.f};
    const Vec zero(16), ones(16, 1.f), x(rates.size(), 1.f), skip(rates.size());
    Vec decay(16 * rates.size());
    for (std::size_t i = 0; i < rates.size(); ++i) std::fill_n(decay.data() + 16 * i, 16, rates[i]);
    const auto initial = data(decay.size());
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        auto h = initial;
        Vec y(x.size());
        for (int step = 0; step < 200; ++step) {
            const Vec prev = h;
            CHECK(ssm_recurrence_step({decay, zero, ones, skip}, h, x, y, backend));
            for (std::size_t i = 0; i < h.size(); ++i) {
                CHECK(std::abs(h[i]) <= std::abs(prev[i]));
                CHECK(h[i] == prev[i] * decay[i]);
            }
        }
        exact(View(h).last(16), View(initial).last(16));
    }
}

// Form the whole decayed matrix, prediction, outer-product correction and
// readout as separate operations in FP64. Round once at the API boundary.
void delta_oracle(const GatedDelta& p, Vec& state, Vec& output) {
    using Doubles = std::vector<double>;
    Doubles matrix(state.begin(), state.end()), q(p.q.begin(), p.q.end()), k(p.k.begin(), p.k.end());
    for (std::size_t a = 0; a < p.heads; ++a) {
        const auto first = a * p.dk;
        if (p.normalize_qk) {
            for (Doubles* vec : {&q, &k}) {
                double sum = 0;
                for (auto i = first; i < first + p.dk; ++i) sum += (*vec)[i] * (*vec)[i];
                if (sum != 0) {
                    const double scale = 1 / std::sqrt(sum);
                    for (auto i = first; i < first + p.dk; ++i) (*vec)[i] *= scale;
                }
            }
        }
        for (auto i = first * p.dv; i < (first + p.dk) * p.dv; ++i) matrix[i] *= p.alpha[a];
        const auto project = [&](const Doubles& vector) {
            Doubles result(p.dv);
            for (auto i = first; i < first + p.dk; ++i)
                for (std::size_t j = 0; j < p.dv; ++j)
                    result[j] = std::fma(matrix[i * p.dv + j], vector[i], result[j]);
            return result;
        };
        auto error = project(k);
        for (std::size_t j = 0; j < p.dv; ++j)
            error[j] = (p.v[a * p.dv + j] - error[j]) * p.beta[a];
        for (auto i = first; i < first + p.dk; ++i) {
            for (std::size_t j = 0; j < p.dv; ++j) {
                auto& cell = matrix[i * p.dv + j];
                cell = std::fma(error[j], k[i], cell);
            }
        }
        const auto result = project(q);
        for (std::size_t j = 0; j < p.dv; ++j) output[a * p.dv + j] = static_cast<float>(result[j]);
    }
    std::transform(matrix.begin(), matrix.end(), state.begin(), [](double x) { return static_cast<float>(x); });
}

void delta_case(std::size_t heads, std::size_t dk, std::size_t dv, bool normalized) {
    auto k = data(heads * dk, .125f), q = data(heads * dk);
    auto v = data(heads * dv), alpha = data(heads, .5f, .5f), beta = data(heads, .5f, .5f);
    if (heads > 1) {
        alpha[0] = 0;
        alpha[1] = 1;
    }
    if (heads > 2 && normalized) {
        std::fill_n(k.data(), dk, 0.f);
        std::fill_n(q.data() + dk, dk, 0.f);
        std::fill_n(k.data() + 2 * dk, dk, 1e-30f);
        std::fill_n(q.data() + 2 * dk, dk, 1e30f);
    }
    const GatedDelta p{heads, dk, dv, q, k, v, alpha, beta, normalized};
    auto reference = data(heads * dk * dv);
    Vec expected(heads * dv);
    for (int step = 0; step < 5; ++step) {
        const Vec before = reference;
        delta_oracle(p, reference, expected);
        for (auto backend : backends) {
            if (!backend_available(backend)) continue;
            Vec state = before, out(heads * dv);
            CHECK(gated_delta_step(p, state, out, backend));
            exact(state, reference);
            exact(out, expected);
        }
        std::rotate(v.begin(), v.begin() + 1, v.end());
    }
}

void delta() {
    for (bool normalize : {false, true}) {
        delta_case(1, 1, 1, normalize);
        delta_case(2, 7, 3, normalize);
        delta_case(3, 9, 13, normalize);
        delta_case(5, 17, 23, normalize);
        delta_case(3, 64, 64, normalize);
        delta_case(2, 128, 128, normalize);
    }
    const Vec q{1, 2}, k{1, 0}, v{2, 3}, half{.5f};
    Vec state{1, 2, 3, 4}, o(2);
    CHECK(gated_delta_step({1, 2, 2, q, k, v, half, half}, state, o));
    exact(state, Vec{1.25f, 2, 1.5f, 2});
    exact(o, Vec{4.25f, 6});

    // With beta=0 every cell contracts independently for 0 <= alpha <= 1.
    const Vec rates{0, .125f, .5f, .875f, .999f, 1}, zero(rates.size());
    const auto x = data(rates.size() * 7), values = data(rates.size() * 19);
    const auto initial = data(rates.size() * 7 * 19);
    const GatedDelta p{rates.size(), 7, 19, x, x, values, rates, zero, true};
    for (auto mode : backends) {
        if (!backend_available(mode)) continue;
        auto h = initial;
        Vec out(values.size());
        for (int i = 0; i < 200; ++i) {
            const auto prev = h;
            CHECK(gated_delta_step(p, h, out, mode));
            for (std::size_t j = 0; j < h.size(); ++j) {
                CHECK(std::abs(h[j]) <= std::abs(prev[j]));
                CHECK(h[j] == prev[j] * rates[j / (7 * 19)]);
            }
        }
        exact(View(h).last(7 * 19), View(initial).last(7 * 19));
    }
}

void rollback() {
    Vec overlap{1, 2, 3, 4};
    CHECK(copy_state(View(overlap).first(3), std::span(overlap).last(3)));
    exact(overlap, Vec{1, 1, 2, 3});
    CHECK(copy_state({}, {}));
    constexpr std::size_t d = 17, c = 3 * d, r = 16 * d, g = d * d;
    auto state = data(c + r + g), initial = state;
    Vec snapshot(state.size());
    const auto w = data(4 * d), decay = data(r), b = data(16), skip = data(d);
    const Vec alpha{.875f}, beta{.25f};
    const auto run = [&](View x) {
        std::span buffers{state};
        Vec conv_y(d), ssm_y(d), out(d);
        CHECK(conv1d_decode_step({d, 4, w, {}, true}, buffers.first(c), x, conv_y));
        CHECK(ssm_recurrence_step({decay, b, b, skip}, buffers.subspan(c, r), conv_y, ssm_y));
        CHECK(gated_delta_step({1, d, d, conv_y, x, ssm_y, alpha, beta, true}, buffers.last(g), out));
        return out;
    };
    CHECK(snapshot_state(state, snapshot));
    const auto accepted = data(d);
    const auto first = run(accepted), committed = state;
    CHECK(committed != initial);
    run(data(d));
    run(data(d));
    CHECK(restore_state(state, snapshot));
    exact(state, initial);
    exact(run(accepted), first);
    exact(state, committed);
}

void allocation() {
    constexpr std::size_t d = 35;
    const auto w = data(4 * d), bias = data(d), x = data(256 * d), decay = data(64 * d);
    const auto b = data(64), q = data(3 * 9), v = data(3 * d), rates = data(3, .5f, .5f);
    Vec buf(3 * d), backup(buf.size()), h(64 * d), state(3 * 9 * d), y(d), all(x.size()), out(v.size());
    const auto before = allocation_count();
    for (auto mode : backends) {
        if (!backend_available(mode)) continue;
        for (bool flag : {false, true}) {
            const Conv1d p{d, 4, w, bias, flag};
            CHECK(snapshot_state(buf, backup));
            CHECK(conv1d_decode_step(p, buf, View(x).first(d), y, mode));
            CHECK(conv1d_prefill_chunk(p, buf, x, all, mode));
            CHECK(ssm_recurrence_step({decay, b, b, bias}, h, View(x).first(d), y, mode));
            CHECK(gated_delta_step({3, 9, d, q, q, v, rates, rates, flag}, state, out, mode));
            CHECK(restore_state(buf, backup));
        }
    }
    CHECK(allocation_count() == before);
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view group = argv[1];
    if (group == "dispatch") dispatch();
    else if (group == "conv") conv();
    else if (group == "recurrence") recurrence();
    else if (group == "delta") delta();
    else if (group == "rollback") rollback();
    else if (group == "allocation") allocation();
    else return EXIT_FAILURE;
    std::printf("%s passed (%s), max abs error %.9g\n", argv[1],
                default_backend() == ssm_scan::Backend::AVX2 ? "AVX2+FMA" : "Scalar", max_error);
}

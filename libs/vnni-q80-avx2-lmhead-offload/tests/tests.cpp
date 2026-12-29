// SPDX-License-Identifier: MIT
#include "reference.hpp"
#include "../bench/data.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

bool allocation_audit();

namespace {
using namespace lmhead;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

void formats() {
    static_assert(sizeof(Q8_0) == 34 && blocks_per_row == 160);
    static_assert(decode_scale(0x3c00) == 1 && BF16{0xc000}.value() == -2);
    for (unsigned i = 0; i < 65536; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const float d = decode_scale(bits);
        if ((i & 0x7c00u) == 0x7c00u) {
            CHECK((i & 1023u) ? std::isnan(d) : std::isinf(d));
        } else {
            CHECK(d == reference::half(bits));
        }
        CHECK(std::signbit(d) == (i >= 32768));
        CHECK(std::bit_cast<unsigned>(BF16{bits}.value()) == (i << 16));
    }
}

void dispatch() {
    const auto best = available(Backend::avx_vnni) ? Backend::avx_vnni :
                      available(Backend::avx2) ? Backend::avx2 : Backend::scalar;
    CHECK(Projector().backend() == best);
    std::cout << "auto backend " << static_cast<int>(best) << " (1 scalar, 2 AVX2, 3 AVX-VNNI)\n";
    for (auto b : {Backend::scalar, Backend::avx2, Backend::avx_vnni, static_cast<Backend>(99)}) {
        try {
            Projector p(2, b);
            CHECK(available(b) && p.backend() == b && p.threads() == 2);
        } catch (const std::invalid_argument&) {
            CHECK(!available(b));
        }
    }
    for (auto n : {0, 257}) {
        bool threw = false;
        try { Projector p(n); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
}

void shapes() {
    Projector p(2);
    std::vector<Q8_0> w(top_k * blocks_per_row + 1);
    std::vector<float> x(hidden_size * 9);
    std::array<Result, 9> out{};
    const auto weights = std::span(w).first(top_k * blocks_per_row);
    const auto states = std::span(x).first(hidden_size);
    auto row = std::span(out).first(1);
    row[0].logsumexp = -17;
    CHECK(p.project(w, states, row) == Status::invalid_shape);
    CHECK(p.project(weights.first((top_k - 1) * blocks_per_row), states, row) == Status::invalid_shape);
    CHECK(p.project(weights, states.subspan(1), row) == Status::invalid_shape);
    CHECK(p.project(weights, weights.first(blocks_per_row - 1), row) == Status::invalid_shape);
    CHECK(p.project(weights, x, out) == Status::invalid_shape);
    CHECK(p.project(weights, std::span<const float>{}, {}) == Status::invalid_shape);
    CHECK(row[0].logsumexp == -17);
    CHECK(p.project(weights, states, row) == Status::ok);
    CHECK(row[0].top.back().id == top_k - 1);
}

void compare(const Result& actual, const reference::Dense& expected) {
    for (std::size_t i = 0; i < top_k; ++i) {
        CHECK(actual.top[i].id == expected.logits[i].id);
        CHECK(std::bit_cast<unsigned>(actual.top[i].logit) ==
              std::bit_cast<unsigned>(expected.logits[i].logit));
        if (!expected.sequential.empty() && actual.top[i].id != expected.sequential[i].id) {
            std::cerr << "rank " << i << " got " << actual.top[i].id
                      << ", sequential FP32 " << expected.sequential[i].id << '\n';
            throw std::runtime_error("sequential ranking mismatch");
        }
    }
    CHECK(std::abs(actual.logsumexp - expected.normalizer) < 2e-11);
}

template<class W, class X>
void parity(bool large = false) {
    constexpr auto stride = std::is_same_v<X, float> ? hidden_size : blocks_per_row;
    Data data;
    const std::size_t vocab = large ? 32771 : 139;
    const auto batch = large ? std::size_t{1} : max_batch;
    auto w = data.rows<W>(vocab);
    auto x = data.rows<X>(batch);
    if constexpr (std::is_same_v<X, Q8_0>) {
        if (!large) {
            // Force both signed extremes, negative scales and FP16 subnormals.
            for (std::size_t i = 0; i < block_size; ++i) {
                w.front().codes[i] = -128;
                x.front().codes[i] = -128;
                w[blocks_per_row].codes[i] = 127;
            }
            w.front().scale = x.front().scale = 0x3c00;
            w[blocks_per_row].scale = 0xbc00;
            x[blocks_per_row].scale = 1;
        }
    }
    std::vector<reference::Dense> expected;
    for (std::size_t m = 0; m < batch; ++m)
        expected.push_back(reference::project<W, X>(w, std::span(x).subspan(m * stride, stride), large));
    const auto best = Projector().backend();
    for (auto backend : {Backend::scalar, Backend::avx2, Backend::avx_vnni}) {
        if (!available(backend) || (large && backend != best)) continue;
        Projector p(large ? 4 : 3, backend);
        std::array<Result, max_batch> y{};
        for (std::size_t m = 1; m <= batch; ++m) {
            CHECK(p.project(w, std::span(x).first(m * stride), std::span(y).first(m)) == Status::ok);
            for (std::size_t i = 0; i < m; ++i) compare(y[i], expected[i]);
        }
    }
}

void ties() {
    Projector p(5);
    std::vector<BF16> w(321 * hidden_size);
    std::vector<float> x(hidden_size, 1);
    Result r{};
    CHECK(p.project(w, x, {&r, 1}) == Status::ok);
    for (std::size_t i = 0; i < top_k; ++i) CHECK(r.top[i].id == i && r.top[i].logit == 0);
    CHECK(std::abs(r.logsumexp - std::log(321.0)) < 1e-13);
    // 63 equal leaders, then a margin below a typical quantization step.
    for (std::size_t i = 258; i < 321; ++i) w[hidden_size * i].bits = 0x3f80;
    w[257 * hidden_size + 1].bits = 0x3f80;
    w[256 * hidden_size + 1].bits = 0x3f80;
    w[257 * hidden_size + 2].bits = 0x3f80;
    x[1] = 0.5f;
    x[2] = 0x1p-24f;
    CHECK(p.project(w, x, {&r, 1}) == Status::ok);
    for (std::size_t i = 0; i < 63; ++i) CHECK(r.top[i].id == 258 + i);
    CHECK(r.top.back().id == 257 && r.top.back().logit == 0.5f + x[2]);
}

void normalization() {
    std::vector<BF16> w(509 * hidden_size);
    std::vector<float> x(hidden_size * 2);
    x[0] = 10000;
    x[hidden_size] = -10000;
    x[1] = x[hidden_size + 1] = 1;
    for (std::size_t i = 0; i < 509; ++i) {
        w[hidden_size * i].bits = 0x3f80;
        if (i >= 500) w[hidden_size * i + 1].bits = 0x4000;
    }
    for (auto threads : {1, 2, 7}) {
        Projector p(threads);
        Result y[2]{};
        CHECK(p.project(w, x, y) == Status::ok);
        const auto expected = std::log(500.0 + 9 * std::exp(2.0));
        CHECK(std::abs(y[0].logsumexp - (10000 + expected)) < 3e-12);
        CHECK(std::abs(y[1].logsumexp - (-10000 + expected)) < 3e-12);
    }
}

void non_finite() {
    Projector p(3);
    std::vector<Q8_0> w(97 * blocks_per_row);
    std::vector<float> x(2 * hidden_size, 1);
    std::vector<BF16> bf(97 * hidden_size);
    Result y[2]{};
    y[0].top[0].id = 1000;
    y[1].logsumexp = -9;
    w.back().scale = 0x7e00;
    CHECK(p.project(w, x, y) == Status::non_finite);
    bf.back().bits = 0x7f80;
    CHECK(p.project(bf, x, y) == Status::non_finite);
    w.back().scale = 0;
    x.back() = std::numeric_limits<float>::infinity();
    CHECK(p.project(w, x, y) == Status::non_finite);
    std::vector<Q8_0> packed(2 * blocks_per_row);
    packed.back().scale = 0xfc00;
    CHECK(p.project(w, packed, y) == Status::non_finite);
    CHECK(y[0].top[0].id == 1000 && y[1].logsumexp == -9);
    x.back() = 1;
    CHECK(p.project(w, x, y) == Status::ok);
}

void threading() {
    Data data;
    auto w = data.rows<Q8_0>(1031);
    auto x = data.rows<float>(2);
    Projector shared(4);
    Result expected[2]{};
    CHECK(Projector().project(w, x, expected) == Status::ok);
    bool ok[2]{true, true};
    auto run = [&](std::size_t i) {
        Result actual{};
        for (int rep = 0; rep < 10; ++rep) {
            if (shared.project(w, std::span(x).subspan(i * hidden_size, hidden_size),
                               {&actual, 1}) != Status::ok) ok[i] = false;
            if (std::abs(actual.logsumexp - expected[i].logsumexp) > 1e-11) ok[i] = false;
            for (std::size_t k = 0; k < top_k; ++k)
                if (actual.top[k].id != expected[i].top[k].id ||
                    actual.top[k].logit != expected[i].top[k].logit) ok[i] = false;
        }
    };
    std::thread other(run, 1);
    run(0);
    other.join();
    CHECK(ok[0] && ok[1]);
}

void max_shape() {
    // Distinct winners in all eight rows, including the very last vocabulary ID.
    std::vector<Q8_0> w((max_vocab + 1) * blocks_per_row);
    std::vector<Q8_0> x(max_batch * blocks_per_row);
    std::array<Result, max_batch> y{};
    Projector p(4);
    CHECK(p.project(w, x, y) == Status::invalid_shape);
    w.resize(max_vocab * blocks_per_row);
    for (std::size_t i = 0; i < max_batch; ++i) {
        auto& a = x[(i + 1) * blocks_per_row - 1];
        auto& b = w[(max_vocab - i) * blocks_per_row - 1];
        a.scale = b.scale = 0x3c00;
        a.codes[31 - i] = b.codes[31 - i] = 3;
    }
    CHECK(p.project(w, x, y) == Status::ok);
    for (std::size_t i = 0; i < max_batch; ++i) {
        CHECK(y[i].top[0].id == max_vocab - i - 1 && y[i].top[0].logit == 9);
        CHECK(y[i].top.back().id == 62);
        CHECK(std::abs(y[i].logsumexp - std::log(max_vocab - 1 + std::exp(9.0))) < 1e-11);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "formats") formats();
    else if (name == "dispatch") dispatch();
    else if (name == "shapes") shapes();
    else if (name == "q8_float") parity<lmhead::Q8_0, float>();
    else if (name == "bf16_float") parity<lmhead::BF16, float>();
    else if (name == "q8_pair") parity<lmhead::Q8_0, lmhead::Q8_0>();
    else if (name == "ties") ties();
    else if (name == "normalization") normalization();
    else if (name == "non_finite") non_finite();
    else if (name == "threading") threading();
    else if (name == "allocations") CHECK(allocation_audit());
    else if (name == "full_vocab") {
        parity<lmhead::Q8_0, float>(true);
        parity<lmhead::BF16, float>(true);
        parity<lmhead::Q8_0, lmhead::Q8_0>(true);
    }
    else if (name == "max_shape") max_shape();
    else return 2;
    return 0;
} catch (const std::exception& e) {
    std::cerr << argv[1] << " failed: " << e.what() << '\n';
    return 1;
}

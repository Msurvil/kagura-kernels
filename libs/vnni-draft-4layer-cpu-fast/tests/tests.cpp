#include "reference.hpp"
#include "../bench/fixture.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace vnni_draft;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " #expr); } while (false)

template<class Error = std::invalid_argument, class F>
void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("expected exception");
}

void close(float a, float b, float tolerance) {
    if (!(std::abs(a - b) <= tolerance))
        throw std::runtime_error(std::to_string(a) + " differs from " + std::to_string(b));
}

constexpr auto inf = std::numeric_limits<float>::infinity();
constexpr auto nan_value = std::numeric_limits<float>::quiet_NaN();
constexpr Shape small{129, 173, 3, 14, 89, 12};

void format() {
    static_assert(scale_for(126) == .5f && scale_for(127) == 1.0f);
    static_assert(blocks_for(0) == 0 && blocks_for(31) == 1 && blocks_for(33) == 2);
    CHECK(scale_for(0) == std::ldexp(1.0f, -127));
    CHECK(scale_for(254) == std::ldexp(1.0f, 127));
    CHECK(std::isnan(scale_for(255)));
    std::array<float, 16> values{0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    std::array<Mxfp4, 1> block;
    pack(values, block);
    CHECK(block[0].exponent == 127);
    for (std::size_t i = 0; i < 16; ++i)
        CHECK(block[0].packed[i] == (i < 8 ? (2 * i) + ((2 * i + 1) << 4) : 0));
    std::array<float, 16> decoded{};
    unpack(block, decoded);
    CHECK(decoded == values);
    const std::array<float, 9> ties{.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5, 6.9f, -5};
    const std::array<float, 9> expected{0, 1, 1, 2, 2, 4, 4, 6, -4};
    pack(ties, block);
    std::array<float, 9> rounded{};
    unpack(block, rounded);
    CHECK(rounded == expected);
    std::array<float, 33> tail{};
    tail.back() = -48;
    Matrix m(2, 33);
    pack(tail, m.row(1));
    CHECK(m.row(1)[1].exponent == 130);
    CHECK(m.row(1)[1].packed[0] == 15);
    CHECK(m.row(0)[1].packed[0] == 0);
    rejects([&] { pack(tail, block); });
    rejects([&] { unpack(block, tail); });
    tail[2] = inf;
    rejects([&] { pack(tail, m.row(1)); });
    rejects<std::out_of_range>([&] { m.row(2); });
    pack({}, {});
    unpack({}, {});
}

void q8() {
    std::array<float, 65> x{};
    x[1] = 127; x[2] = -127; x[5] = .5f; x[6] = -.5f;
    x[64] = -2.5f;
    std::array<Q8, 3> q{};
    q[2].values.fill(100);
    quantize(x, q);
    CHECK(q[0].values[1] == 127 && q[0].values[2] == -127);
    close(q[0].scale, (2.f * 127 * 127 + 1) / (2.f * 127 * 127 + 2), 0);
    CHECK(q[0].values[5] == 1 && q[0].values[6] == -1);
    CHECK(q[1].scale == 0 && q[2].values[0] == -127);
    close(q[2].scale * q[2].values[0], x.back(), 1e-6f);
    for (std::size_t i = 1; i < block_size; ++i) CHECK(q[2].values[i] == 0);
    x[64] = std::numeric_limits<float>::denorm_min();
    quantize(x, q);
    CHECK(q[2].scale == x[64] && q[2].values[0] == 1);
    x[0] = nan_value;
    rejects([&] { quantize(x, q); });
    rejects([&] { quantize({}, q); });
    quantize({}, {});
}

void kernels() {
    CHECK(dot({}, {}) == 0);
    for (std::size_t length : {1, 2, 31, 32, 33, 2048, 4097, 5120}) {
        std::vector<Mxfp4> weights(blocks_for(length));
        std::vector<Q8> x(weights.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            weights[i].exponent = static_cast<std::uint8_t>(121 + i % 7);
            x[i].scale = 0.0035f * static_cast<float>(1 + i % 13);
            for (std::size_t j = 0; j < 16; ++j)
                weights[i].packed[j] = static_cast<std::uint8_t>(i * 43 + j * 37 + 15);
            for (std::size_t j = 0; j < 32 && i * 32 + j < length; ++j)
                x[i].values[j] = static_cast<std::int8_t>(static_cast<int>((j * 23 + i * 57) % 256) - 128);
        }
        std::vector<float> dense(length);
        unpack(weights, dense);
        double expected = 0;
        for (std::size_t i = 0; i < length; ++i)
            expected += double(dense[i]) * x[i / 32].scale * x[i / 32].values[i % 32];
        const float scalar = dot(weights, x, Backend::scalar);
        close(scalar, static_cast<float>(expected), 0.0005f);
        for (auto backend : {Backend::automatic, Backend::avx2, Backend::avx_vnni})
            if (available(backend)) CHECK(dot(weights, x, backend) == scalar);
    }
    std::array<Mxfp4, 1> weights;
    std::array<Q8, 1> x;
    weights[0].packed.fill(255);
    x[0].values.fill(-128);
    x[0].scale = 1;
    CHECK(dot(weights, x) == 32 * 128 * 6);
    weights[0].exponent = 0;
    CHECK(dot(weights, x) == std::ldexp(32.f * 128 * 6, -127));
    weights[0].exponent = 254;
    x[0].scale = std::ldexp(1.0f, -127);
    CHECK(dot(weights, x) == 32 * 128 * 6);
    weights[0].exponent = 255;
    CHECK(std::isnan(dot(weights, x)));
    rejects([&] { dot(weights, {}); });
}

void dispatch() {
    const auto best = best_backend();
    CHECK(best != Backend::automatic && available(best));
    CHECK(available(Backend::scalar) && available(Backend::automatic));
    CHECK((best == Backend::avx_vnni) == available(Backend::avx_vnni));
    if (best != Backend::scalar) CHECK(available(Backend::avx2));
    Model model(small);
    CHECK(Session(model).backend() == best);
    for (auto b : {Backend::scalar, Backend::avx2, Backend::avx_vnni, static_cast<Backend>(44)}) {
        if (available(b)) CHECK(Session(model, {1, 32, b}).backend() == b);
        else rejects([&] { dot({}, {}, b); });
    }
    std::cout << "backend " << (best == Backend::avx_vnni ? "AVX-VNNI" :
                               best == Backend::avx2 ? "AVX2" : "scalar") << '\n';
}

void validation() {
    rejects([] { Matrix matrix(0, 32); });
    rejects([] { Matrix matrix(std::numeric_limits<std::size_t>::max(), 32); });
    for (auto bad : {Shape{0, 1, 1, 2, 1, 1}, Shape{5121, 1, 1, 2, 1, 1},
                     Shape{1, 0, 1, 2, 1, 1}, Shape{1, 1, 1, 3, 1, 1},
                     Shape{1, 1, 0, 2, 1, 1}, Shape{1, 1, 1, 0, 1, 1},
                     Shape{1, 1, 1, 2, 0, 1}, Shape{1, 1, 1, 2, 1, 0}})
        rejects([&] { Model model(bad); });

    Model m(small);
    for (auto cfg : {Config{0}, Config{257}, Config{1, 0}, Config{2, 33}})
        rejects([&] { Session session(m, cfg); });
    m.head.row(7)[1].exponent = 255;
    rejects([&] { Session session(m); });
    m.head.row(7)[1].exponent = 127;
    m.final_norm.pop_back();
    rejects([&] { Session session(m); });
    m.final_norm.push_back(1);
    m.layers[2].gate = Matrix(1, 1);
    rejects([&] { Session session(m); });
    m.layers[2].gate = Matrix(small.intermediate, small.hidden);
    Session session(m);
    for (auto k : {0, 1, 7}) rejects([&] { session.draft(0, k); });
    for (auto threshold : {-1.f, 1.1f, nan_value, inf})
        rejects([&] { session.draft(0, 4, threshold); });
    rejects<std::out_of_range>([&] { session.step(89); });
    rejects<std::out_of_range>([&] { session.rewind(1); });
    for (auto k : {0u, 65u, 90u}) rejects([&] { session.step(0, {k}); });
    const std::uint32_t duplicates[]{2, 2}, unsorted[]{3, 1}, bad[]{0, 89}, one[]{1};
    rejects([&] { session.step(0, {1, duplicates}); });
    rejects([&] { session.step(0, {1, unsorted}); });
    rejects([&] { session.step(0, {1, bad}); });
    rejects([&] { session.step(0, {2, one}); });
    rejects<std::out_of_range>([&] { session.prefill(bad); });
    CHECK(session.position() == 0);
    session.draft(1, 6);
    session.draft(1, 5);
    rejects<std::length_error>([&] { session.draft(1, 2, 1); });
    rejects<std::length_error>([&] { session.prefill(duplicates); });
    CHECK(session.position() == 11);
    session.step(0);
    rejects<std::length_error>([&] { session.step(0); });
}

void same(const Prediction& a, const Prediction& b) {
    CHECK(a.count == b.count);
    close(a.confidence, b.confidence, 1e-7f);
    for (std::size_t i = 0; i < a.count; ++i) {
        CHECK(a.best[i].token == b.best[i].token);
        CHECK(a.best[i].logit == b.best[i].logit);
    }
}

void top_k() {
    Model model({65, 33, 2, 10, 257, 6});
    {
        Session tied(model, {4, 32});
        const auto p = tied.step(0, {64});
        CHECK(p.count == 64);
        for (std::size_t i = 0; i < p.count; ++i) CHECK(p.best[i].token == i);
        close(p.confidence, 1.0f / 257, 0);
    }
    fixture::fill(model);
    Session session(model, {4, 32});
    std::vector<Candidate> scores;
    std::vector<std::uint32_t> ids;
    // Score each eligible row in isolation, then fully sort to check pruning.
    for (std::uint32_t i = 1; i < model.shape.vocabulary; i += 2) {
        session.rewind();
        const auto p = session.step(7, {1, {&i, 1}});
        CHECK(p.confidence == 1 && p.best[0].token == i);
        scores.push_back(p.best[0]);
        ids.push_back(i);
    }
    std::sort(scores.begin(), scores.end(), [](Candidate a, Candidate b) {
        if (a.logit == b.logit) return a.token < b.token;
        return a.logit > b.logit;
    });
    double sum = 0;
    for (auto c : scores) sum += std::exp(double(c.logit) - scores[0].logit);
    for (std::size_t k : {1, 8, 64}) {
        session.rewind();
        const auto p = session.step(7, {k, ids});
        CHECK(p.count == k);
        for (std::size_t i = 0; i < k; ++i) {
            CHECK(p.best[i].token == scores[i].token);
            CHECK(p.best[i].logit == scores[i].logit);
        }
        close(p.confidence, static_cast<float>(1 / sum), 1e-7f);
    }
}

void confidence() {
    Model flat({32, 32, 1, 2, 4, 6});
    Session session(flat);
    const auto low = session.draft(0, 6, .251f);
    CHECK(low.stopped && low.count == 1 && session.position() == 1);
    const auto equal = session.draft(0, 5, .25f);
    CHECK(!equal.stopped && equal.count == 5);
    Model model(small);
    fixture::fill(model);
    Session varied(model);
    bool tested = false;
    for (std::uint32_t token = 0; token < 16 && !tested; ++token) {
        varied.rewind();
        const auto all = varied.draft(token, 6);
        float previous_min = all.steps[0].confidence;
        for (std::size_t i = 1; i < 6; ++i) {
            const float now = all.steps[i].confidence;
            if (now + .001f >= previous_min) {
                previous_min = std::min(previous_min, now);
                continue;
            }
            varied.rewind();
            const auto some = varied.draft(token, 6, (previous_min + now) / 2);
            CHECK(some.stopped && some.count == i + 1 && varied.position() == i + 1);
            same(some.steps[i], all.steps[i]);
            tested = true;
            break;
        }
    }
    CHECK(tested);
}

void extreme_logits() {
    Model singleton({1, 1, 1, 2, 1, 6});
    Session one(singleton, {2});
    const auto draft = one.draft(0, 6, 1);
    CHECK(!draft.stopped && draft.count == 6 && draft.steps[5].confidence == 1);

    Model model({33, 1, 1, 2, 97, 2});
    for (auto& b : model.embedding.row(0)) b.packed.fill(0x22);
    // Positive and negative logits well beyond the range of a direct exp().
    for (std::size_t r = 0; r < model.head.rows(); ++r) {
        for (auto& b : model.head.row(r)) {
            b.exponent = 137;
            b.packed.fill(r == 75 || r == 6 ? 0x22 : 0xaa);
        }
    }
    Session large(model, {4, 32});
    auto pred = large.step(0, {3});
    CHECK(pred.best[0].token == 6 && pred.best[1].token == 75);
    CHECK(pred.best[0].logit > 30000 && pred.best[2].logit < -30000);
    CHECK(pred.confidence == .5f);
    const std::uint32_t keep[]{7, 10, 75};
    pred = large.step(0, {1, keep});
    CHECK(pred.best[0].token == 75 && pred.confidence == 1);
}

void autoregression() {
    Model model(small);
    fixture::fill(model);
    const std::uint32_t prefix[]{4, 17, 48};
    Session a(model), b(model);
    a.prefill(prefix);
    for (auto id : prefix) b.step(id);
    for (std::size_t k = 2; k <= max_steps; ++k) {
        a.rewind(3);
        b.rewind(3);
        const auto draft = a.draft(5, k, 0, {7});
        CHECK(!draft.stopped && draft.count == k && a.position() == 3 + k);
        std::uint32_t input = 5;
        for (std::size_t i = 0; i < k; ++i) {
            const auto manual = b.step(input, {7});
            same(draft.steps[i], manual);
            input = manual.best[0].token;
        }
    }
    a.rewind(4);
    const auto revised = a.step(11);
    b.rewind();
    b.prefill(prefix);
    b.step(5);
    same(revised, b.step(11));
    a.rewind();
    CHECK(a.step(11).best[0].logit != revised.best[0].logit);
}

void threading() {
    Model model({257, 601, 4, 34, 701, 10});
    fixture::fill(model);
    Session serial(model, {1, 32, Backend::scalar});
    const auto expected = serial.draft(7, 6, 0, {32});
    for (Config cfg : {Config{2, 64}, Config{3, 32}, Config{20, 32}, Config{8, 1024}}) {
        Session parallel(model, cfg);
        for (int trial = 0; trial < 3; ++trial) {
            parallel.rewind();
            const auto got = parallel.draft(7, 6, 0, {32});
            for (std::size_t i = 0; i < got.count; ++i) same(got.steps[i], expected.steps[i]);
        }
    }
}

void parity(Shape shape, std::size_t steps, std::uint32_t seed = 13) {
    Model model(shape);
    fixture::fill(model);
    Session session(model, {4, 32});
    const auto draft = session.draft(seed, steps, 0, {8});
    Session baseline(model, {1, 32, Backend::scalar});
    const auto scalar = baseline.draft(seed, steps, 0, {8});
    std::vector<std::uint32_t> inputs{seed};
    for (std::size_t i = 1; i < steps; ++i)
        inputs.push_back(draft.steps[i - 1].best[0].token);
    const auto fp32 = reference(model, inputs, false);
    const auto rounded = reference(model, inputs, true);
    for (std::size_t i = 0; i < steps; ++i) {
        const auto& actual = draft.steps[i];
        same(actual, scalar.steps[i]);
        auto winner = [](const auto& v) {
            return static_cast<std::size_t>(std::max_element(v.begin(), v.end()) - v.begin());
        };
        std::cout << "H=" << shape.hidden << " step=" << i + 1 << " fp32=" << winner(fp32[i])
                  << " q8_ref=" << winner(rounded[i]) << " got=" << actual.best[0].token << '\n';
        CHECK(actual.best[0].token == winner(fp32[i]));
        CHECK(actual.best[0].token == winner(rounded[i]));
        // Sequential FP32 summation can cross a Q8 rounding midpoint at
        // large widths. Check exact SIMD vs scalar above and bound the
        // independent dense reference's accumulated error separately.
        const float tolerance = shape.hidden < 2048 ? 0.0001f : 0.05f;
        for (std::size_t j = 0; j < actual.count; ++j)
            close(actual.best[j].logit, rounded[i][actual.best[j].token], tolerance);
        const auto peak = rounded[i][winner(rounded[i])];
        double mass = 0;
        for (float x : rounded[i]) mass += std::exp(double(x) - peak);
        close(actual.confidence, static_cast<float>(1 / mass), .005f);
    }
}

void fp32_parity() { parity(small, 6); }
void benchmark_parity() { parity({2048, 1024, 4, 64, 8192, 64}, 4, 17); }
void widths() {
    for (std::size_t h : {2048, 3073, 4096, 5120}) parity({h, 129, 2, 32, 97, 2}, 2);
}

} // namespace

int main(int argc, char** argv) {
    struct Case { std::string_view name; void (*run)(); };
    const Case tests[]{
        {"format", format}, {"q8", q8}, {"kernels", kernels}, {"dispatch", dispatch},
        {"validation", validation}, {"top_k", top_k}, {"confidence", confidence},
        {"extreme_logits", extreme_logits}, {"autoregression", autoregression}, {"threading", threading},
        {"fp32_parity", fp32_parity}, {"widths", widths}, {"benchmark_parity", benchmark_parity},
        {"zero_alloc", audit_allocations}
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            try {
                test.run();
                return 0;
            } catch (const std::exception& error) {
                std::cerr << test.name << " failed: " << error.what() << '\n';
                return 1;
            }
        }
    }
    std::cerr << "expected a named test case\n";
    return 2;
}

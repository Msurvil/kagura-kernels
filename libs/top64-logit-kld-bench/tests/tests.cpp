// SPDX-License-Identifier: MIT
#include "top64/top64.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace top64;
using Row = std::vector<float>;
using Bytes = std::vector<std::byte>;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(\
    "line " + std::to_string(__LINE__) + " failed: " #condition); } while (false)

void near(double x, double y, double tol = 2e-13) {
    if (!(std::abs(x - y) <= tol * (1 + std::abs(y))))
        std::cerr << "actual " << x << ", expected " << y << ", difference " << x - y << "\n";
    CHECK(std::abs(x - y) <= tol * (1 + std::abs(y)));
}

template<class F>
void rejects(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

Row make_row(std::size_t n, unsigned seed = 123) {
    std::mt19937 rng(seed);
    Row data(n);
    for (auto& x : data) x = static_cast<float>(rng() >> 8) * 0x1p-20f - 8.0f;
    return data;
}

void check_record(const TopKRecord& a, const TopKRecord& b) {
    CHECK(a.target_token_id == b.target_token_id);
    CHECK(a.target_logit == b.target_logit);
    CHECK(a.log_sum_exp == b.log_sum_exp);
    CHECK(a.tail_prob == b.tail_prob);
    CHECK(a.ids == b.ids);
    CHECK(a.logits == b.logits);
}

void check_comparison(const Comparison& a, const Comparison& b) {
    CHECK(a.kl_shared == b.kl_shared && a.js_shared == b.js_shared);
    CHECK(a.kl == b.kl && a.kl_lower == b.kl_lower && a.kl_upper == b.kl_upper);
    CHECK(a.js == b.js && a.js_lower == b.js_lower && a.js_upper == b.js_upper);
    CHECK(a.top1_match == b.top1_match && a.top5_overlap == b.top5_overlap);
    CHECK(a.top1_prob_delta == b.top1_prob_delta && a.target_nll_delta == b.target_nll_delta);
    CHECK(a.reference_nll == b.reference_nll && a.candidate_nll == b.candidate_nll);
    CHECK(a.cosine_similarity == b.cosine_similarity);
}

// Bit-at-a-time implementation independent of the library's lookup table.
void repair_crc(Bytes& data) {
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (i >= 28 && i < 32) continue;
        crc ^= std::to_integer<unsigned>(data[i]);
        for (int j = 0; j < 8; ++j) crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    for (unsigned i = 0; i < 4; ++i) data[28 + i] = std::byte((~crc >> (8*i)) & 255u);
}

void archive() {
    TopKLogitArchive src{32768, 0xfedcba9876543210ull, {}};
    const auto empty = src.serialize();
    CHECK(empty.size() == 32 && TopKLogitArchive::deserialize(empty).records.empty());
    src.records.push_back(extract_topk_record(make_row(32768), 247));
    src.records.push_back(extract_topk_record(Row(32768, -1.25f), 0));
    const auto bytes = src.serialize();
    CHECK(bytes.size() == 32 + 2 * 536);
    constexpr unsigned char prefix[] = {
        'T','6','4','L', 1,0,64,0, 0,128,0,0, 2,0,0,0,0,0,0,0,
        0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe
    };
    for (std::size_t i = 0; i < sizeof(prefix); ++i) CHECK(bytes[i] == std::byte(prefix[i]));
    CHECK(bytes[32] == std::byte{247});
    CHECK(bytes[32 + 536 + 6] == std::byte{0xa0} && bytes[32 + 536 + 7] == std::byte{0xbf});
    auto checked = bytes;
    repair_crc(checked);
    CHECK(checked == bytes);
    const auto dst = TopKLogitArchive::deserialize(bytes);
    CHECK(dst.vocab_size == src.vocab_size && dst.model_tag_hash == src.model_tag_hash);
    CHECK(dst.records.size() == 2);
    for (std::size_t i = 0; i < 2; ++i) check_record(src.records[i], dst.records[i]);
    CHECK(dst.serialize() == bytes);
}

void corruption() {
    TopKLogitArchive src{256, 42, {extract_topk_record(Row(256, 2), 255)}};
    const auto bytes = src.serialize();
    const auto invalid = [](const Bytes& blob) {
        rejects([&] { (void)TopKLogitArchive::deserialize(blob); });
    };
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        auto bad = bytes;
        bad[i] ^= std::byte{1};
        invalid(bad);
        bad.resize(i);
        invalid(bad);
    }
    auto longer = bytes;
    longer.push_back(std::byte{0});
    invalid(longer);

    // Even a producer with a valid CRC must meet the wire invariants.
    const auto replace = [&](std::size_t offset, std::uint64_t bits, std::size_t length) {
        auto bad = bytes;
        for (std::size_t j = 0; j < length; ++j) bad[offset+j] = std::byte((bits >> (8*j)) & 255u);
        repair_crc(bad);
        invalid(bad);
    };
    replace(0, 0, 4);
    replace(4, 2, 2);
    replace(6, 63, 2);
    replace(8, 63, 4);
    replace(12, ~std::uint64_t{0}, 8);
    replace(32, 256, 4);
    replace(36, 0x7f800000, 4);
    replace(36, std::bit_cast<std::uint32_t>(3.0f), 4);
    replace(40, 0x7ff8000000000000ull, 8);
    replace(40, std::bit_cast<std::uint64_t>(8.0), 8);
    replace(48, std::bit_cast<std::uint64_t>(1.0), 8);
    replace(48, std::bit_cast<std::uint64_t>(0.25), 8);
    replace(56, 256, 4);
    replace(56, 1, 4);
    replace(56, 120, 4);
    replace(312, 0xff800000, 4);
    replace(316, std::bit_cast<std::uint32_t>(3.0f), 4);

    src.records[0] = extract_topk_record(make_row(256), 1);
    src.records[0].ids[63] = src.records[0].ids[0];
    rejects([&] { (void)src.serialize(); });
}

void check_selection(const Row& row) {
    std::vector<std::size_t> order(row.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return row[a] > row[b]; });
    const auto r = extract_topk_record(row, 0);
    for (std::size_t i = 0; i < k; ++i) {
        CHECK(r.ids[i] == order[i]);
        CHECK(r.logits[i] == row[order[i]]);
    }
    CHECK(r.target_logit == row[0]);
    const TopKLogitArchive src{static_cast<std::uint32_t>(row.size()), 0, {r}};
    check_record(TopKLogitArchive::deserialize(src.serialize()).records[0], r);
}

void ordering() {
    check_selection(Row(1025, 0));
    check_selection(Row(65, std::numeric_limits<float>::max()));
    Row row(4099);
    std::iota(row.begin(), row.end(), 1.0f);
    check_selection(row);
    std::reverse(row.begin(), row.end());
    check_selection(row);
    for (std::size_t i = 0; i < row.size(); ++i) row[i] = static_cast<float>((i * 17) % 63);
    check_selection(row);
    check_selection(make_row(131072));
}

void input_errors() {
    Row data(79, 0);
    rejects([&] { (void)extract_topk_record(Row(63), 0); });
    rejects([&] { (void)extract_topk_record(data, 79); });
    const auto good = extract_topk_record(data, 0);
    const auto other = extract_topk_record(data, 1);
    rejects([&] { (void)compare_sparse_records(good, other, 79); });
    rejects([&] { (void)compare_sparse_records(good, good, 63); });
    rejects([&] { (void)compare_sparse_records(good, good, 79, 1); });
    rejects([&] { (void)compare_sparse_records(good, good, 79, std::nanf("")); });
    for (auto backend : {Backend::Scalar, Backend::Auto}) {
        for (auto index : {0u, 64u, 78u}) {
            for (float value : {std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(), std::nanf("")}) {
                data[index] = value;
                rejects([&] { (void)extract_topk_record(data, 0, backend); });
                data[index] = 0;
            }
        }
    }
}

// Independent full softmax in FP64. No use of archive statistics or sparse IDs.
struct Sum {
    double value = 0, correction = 0;
    void add(double x) {
        const double a = x - correction;
        const double b = value + a;
        correction = (b - value) - a;
        value = b;
    }
};

struct Dense {
    double maximum, log_z;
    std::vector<double> prob, logp;
    explicit Dense(const Row& row) : maximum(*std::max_element(row.begin(), row.end())),
                                     prob(row.size()), logp(row.size()) {
        Sum total;
        for (float x : row) total.add(std::exp(x - maximum));
        log_z = std::log(total.value);
        for (std::size_t i = 0; i < row.size(); ++i) {
            logp[i] = (row[i] - maximum) - log_z;
            prob[i] = std::exp(logp[i]);
        }
    }
};

void verify_bounds(const Row& x, const Row& y) {
    const Dense p(x), q(y);
    Sum kl, js, conditional_entropy;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double a = p.prob[i], b = q.prob[i], sum = a + b;
        kl.add(a * (p.logp[i] - q.logp[i]));
        if (a > 0) js.add(0.5 * a * std::log(2 * a / sum));
        if (b > 0) js.add(0.5 * b * std::log(2 * b / sum));
        if (a > 0 && b > 0) {
            const auto small = std::min(a, b), large = std::max(a, b);
            conditional_entropy.add(0.5 * (large * std::log1p(small / large)
                                          + small * (std::log(sum) - std::log(small))));
        }
    }
    // Near disjointness evaluate JS = log(2) - H(model | token).
    // This avoids summing rounded multiples of log(2) at the upper endpoint.
    const double true_js = js.value > 0.5 ? std::numbers::ln2 - conditional_entropy.value : js.value;
    const auto v = static_cast<std::uint32_t>(x.size());
    const auto r = extract_topk_record(x, v - 1), s = extract_topk_record(y, v - 1);
    near(r.log_sum_exp, p.maximum + p.log_z);
    near(s.log_sum_exp, q.maximum + q.log_z);
    const auto c = compare_sparse_records(r, s, v, *std::min_element(y.begin(), y.end()));
    Sum kl_shared, js_shared;
    for (auto id : r.ids) {
        if (std::find(s.ids.begin(), s.ids.end(), id) == s.ids.end()) continue;
        const double a = p.prob[id], b = q.prob[id], sum = a + b;
        kl_shared.add(a * (p.logp[id] - q.logp[id]));
        if (a > 0) js_shared.add(0.5 * a * std::log(2 * a / sum));
        if (b > 0) js_shared.add(0.5 * b * std::log(2 * b / sum));
    }
    near(c.kl_shared, kl_shared.value);
    near(c.js_shared, js_shared.value);
    // No tolerance is added to the bracket comparisons.
    CHECK(c.kl_lower <= kl.value && kl.value <= c.kl_upper);
    CHECK(c.js_lower <= true_js && true_js <= c.js_upper);
    CHECK(std::isfinite(c.kl_upper));
    CHECK(0 <= c.kl_lower && c.kl_lower <= c.kl && c.kl <= c.kl_upper);
    CHECK(0 <= c.js_lower && c.js_lower <= c.js && c.js <= c.js_upper);
    CHECK(c.js_upper <= std::numbers::ln2);
    near(c.target_nll_delta, p.logp.back() - q.logp.back());
    const auto no_floor = compare_sparse_records(r, s, v);
    CHECK(no_floor.kl_lower == c.kl_lower && no_floor.js_lower == c.js_lower);
    if (v == k) {
        near(c.kl, kl.value);
        near(c.js, true_js);
        near(no_floor.kl_upper, kl.value, 5e-13);
    } else {
        CHECK(std::isinf(no_floor.kl_upper));
    }
}

void bounds() {
    constexpr std::size_t v = 32768;
    Row x(v, 0), y(v, 0);
    verify_bounds(x, y);
    y[1700] = 0.1f;
    verify_bounds(x, y);
    x[100] = 40;
    y[100] = 24;
    verify_bounds(x, y);
    y[100] = 0;
    y[200] = 40;
    verify_bounds(x, y);
    x[100] = 1000;
    y[200] = 1000;
    verify_bounds(x, y);
    for (std::size_t i = 0; i < v; ++i) {
        x[i] = -0.02f * static_cast<float>(i);
        y[i] = -0.02f * static_cast<float>((i + 29) % v);
    }
    verify_bounds(x, y);
    std::reverse(y.begin(), y.end());
    verify_bounds(x, y);
    for (unsigned seed = 0; seed < 8; ++seed) {
        x = make_row(v, seed);
        y = make_row(v, seed + 10);
        for (std::size_t i = 0; i < v; ++i) {
            x[i] *= static_cast<float>(seed + 1);
            y[i] += 0.85f * x[i];
        }
        verify_bounds(x, y);
    }
    for (const auto n : {64u, 65u, 66u, 87u, 127u, 129u, 2048u})
        verify_bounds(make_row(n, n), make_row(n, n + 1));
}

void extreme_rows() {
    // Include subnormal probabilities and near-disjoint rows where JS
    // reaches the representable endpoint log(2).
    for (unsigned trial = 0; trial < 96; ++trial) {
        const unsigned seed = trial == 0 ? 199 : trial == 1 ? 2183 : 23 * trial;
        const unsigned n = 64 + (seed * 197) % 2000;
        Row x = make_row(n, seed), y = make_row(n, seed + 200);
        for (auto& a : x) a *= static_cast<float>(seed % 201) / 4;
        for (auto& b : y) b *= static_cast<float>((seed * 19) % 211) / 4;
        if (seed % 3 == 0) for (auto& a : x) a = std::round(a);
        if (seed % 5 == 0) for (auto& b : y) b = std::round(b);
        if (seed % 11 == 0) std::fill_n(x.begin(), n / 2, 0);
        if (seed % 17 == 0) std::fill_n(y.begin(), n / 2, 0);
        verify_bounds(x, y);
        TopKLogitArchive src{n, 0, {extract_topk_record(x, seed % n), extract_topk_record(y, seed % n)}};
        const auto decoded = TopKLogitArchive::deserialize(src.serialize());
        check_record(src.records[0], decoded.records[0]);
        check_record(src.records[1], decoded.records[1]);
    }
}

void metrics() {
    Row x(128, -4);
    x[1] = 4;
    x[3] = 2;
    Row y = x;
    y[99] = 5;
    const auto a = extract_topk_record(x, 112);
    const auto b = extract_topk_record(y, 112);
    const auto result = compare_sparse_records(a, b, 128, -4);
    CHECK(!result.top1_match && result.top5_overlap == 0.8);
    const Dense p(x), q(y);
    near(result.top1_prob_delta, q.prob[99] - p.prob[1]);
    near(result.target_nll_delta, p.logp[112] - q.logp[112]);
    // 61 negative logits and two positive logits are shared.
    near(result.cosine_similarity, (61 * 16 + 20) / std::sqrt((62 * 16.0 + 20) * (61 * 16 + 45)));
    const auto same = compare_sparse_records(a, a, 128);
    CHECK(same.top1_match && same.top5_overlap == 1 && same.kl == 0 && same.js == 0);
    CHECK(same.target_nll_delta == 0 && same.top1_prob_delta == 0 && same.cosine_similarity == 1);
    const auto zero = extract_topk_record(Row(128), 112);
    CHECK(compare_sparse_records(zero, a, 128).cosine_similarity == 0);
    CHECK(compare_sparse_records(zero, zero, 128).cosine_similarity == 1);
    const auto offset = extract_topk_record(Row(128, 1e30f), 112);
    const auto shifted = compare_sparse_records(zero, offset, 128, 1e30f);
    near(shifted.candidate_nll, std::log(128.0));
    near(shifted.kl, 0);
    near(shifted.js, 0);

    Row sharp(513, -100);
    sharp[1] = 0;
    const auto tail = extract_topk_record(sharp, 500);
    CHECK(tail.tail_prob > 0);
    near(tail.tail_prob / std::exp(-100.0), 449);
    near(tail.log_sum_exp / std::exp(-100.0), 512);
    Row subnormal(32768, -746);
    subnormal[0] = 0;
    const auto tiny = extract_topk_record(subnormal, 1);
    CHECK(tiny.tail_prob > 0);
    CHECK(tiny.tail_prob == std::exp(std::log(32768.0 - 64) - 746));
    check_record(tiny, extract_topk_record(subnormal, 1, Backend::Scalar));
    // For disjoint supports with uniform tails the point estimate is exact.
    Row first(128, -10), second(128, -10);
    std::fill_n(first.begin(), 64, 0);
    std::fill_n(second.begin() + 64, 64, 0);
    const auto disjoint = compare_sparse_records(extract_topk_record(first, 0),
                                                 extract_topk_record(second, 0), 128, -10);
    near(disjoint.kl, 10 * std::tanh(5.0));
    near(disjoint.kl_lower, disjoint.kl, 4e-13);
    const double tail_mass = 1 / (1 + std::exp(10.0));
    near(disjoint.kl_upper, (1 - tail_mass) * 10 + tail_mass * std::log(64.0), 4e-13);
    near(disjoint.js_lower, disjoint.js, 4e-13);
    CHECK(disjoint.top5_overlap == 0 && disjoint.cosine_similarity == 1);
}

void parity() {
    const bool available = avx2_available();
    if (!available) {
        bool threw = false;
        try { (void)extract_topk_record(Row(64), 0, Backend::AVX2); }
        catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
    const auto backend = available ? Backend::AVX2 : Backend::Auto;
    for (const auto n : {64u, 65u, 71u, 127u, 512u, 513u, 3073u, 32768u, 131072u}) {
        for (const float multiplier : {0.0f, 1.0f, 35.0f, 124.0f}) {
            auto p = make_row(n, n), q = make_row(n, n + 7);
            for (auto& x : p) x *= multiplier;
            const auto a = extract_topk_record(p, n - 1, Backend::Scalar);
            const auto b = extract_topk_record(q, n - 1, Backend::Scalar);
            check_record(a, extract_topk_record(p, n - 1, backend));
            check_record(b, extract_topk_record(q, n - 1));
            check_comparison(compare_sparse_records(a, b, n, -8, Backend::Scalar),
                             compare_sparse_records(a, b, n, -8, backend));
        }
    }
    std::cout << (available ? "AVX2 + FMA" : "automatic scalar fallback") << " parity verified\n";
}

void suite() {
    SuiteAggregator agg;
    CHECK(!agg.summary().passed);
    rejects([&] { (void)agg.summary({0, 1.5}); });
    const auto a = extract_topk_record(Row(128, 0), 0);
    Row row(128, 0);
    row[100] = 3;
    const auto b = extract_topk_record(row, 0);
    const auto different = compare_sparse_records(a, b, 128);
    agg.add(compare_sparse_records(a, a, 128));
    agg.add(different);
    const auto summary = agg.summary({different.kl / 2, 0.5});
    CHECK(summary.passed && summary.tokens == 2);
    CHECK(!agg.summary({0, 1}).passed);
    CHECK(!agg.summary({1, 0.49}).passed);
    near(summary.top1_disagreement, 0.5);
    near(summary.mean_kld, different.kl / 2);
    near(summary.reference_ppl, 128);
    near(summary.candidate_ppl, std::sqrt(128 * (127 + std::exp(3.0))));
    near(summary.delta_ppl, summary.candidate_ppl - summary.reference_ppl);
    const auto json = summary.json();
    CHECK(json.find("\"decision\":\"PASS\"") != std::string::npos);
    CHECK(json.find("\"mean_kl_upper\":null") != std::string::npos);
    CHECK(agg.summary({0, 0}).markdown().find("**FAIL**") != std::string::npos);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    try {
        if (name == "archive") archive();
        else if (name == "corruption") corruption();
        else if (name == "ordering") ordering();
        else if (name == "input_errors") input_errors();
        else if (name == "bounds") bounds();
        else if (name == "extreme_rows") extreme_rows();
        else if (name == "metrics") metrics();
        else if (name == "parity") parity();
        else if (name == "suite") suite();
        else if (name == "require_avx2") CHECK(top64::avx2_available());
        else return 2;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << name << " failed: " << e.what() << '\n';
        return 1;
    }
}

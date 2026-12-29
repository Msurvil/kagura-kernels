// SPDX-License-Identifier: MIT
#include "flash_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace fdc;
using std::size_t;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Check failed on line " << __LINE__ << "  " #condition "\n"; \
    std::exit(1); \
} } while (false)

struct Random {
    std::uint32_t state = 24681357;
    std::uint32_t next() {
        state = state * 1664525U + 1013904223U;
        return state;
    }
    float fp32() {
        return static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
    }
    std::uint16_t packed(KVType type) {
        const auto r = next();
        const unsigned bias = type == KVType::FP16 ? 15U : 127U;
        const unsigned width = type == KVType::FP16 ? 10U : 7U;
        const unsigned exponent = bias - (r >> 16) % 6;
        return static_cast<std::uint16_t>((r & 0x8000U) | (exponent << width) |
                                          (r & ((1U << width) - 1U)));
    }
};

// Independent arithmetic decoding of finite binary16 and bfloat16 values.
double read(const void* data, size_t index, KVType type) {
    if (type == KVType::FP32) return static_cast<const float*>(data)[index];
    const auto bits = static_cast<const std::uint16_t*>(data)[index];
    const int width = type == KVType::FP16 ? 10 : 7;
    const int bias = type == KVType::FP16 ? 15 : 127;
    const int exponent = (bits & 0x7fff) >> width;
    const int fraction = bits & ((1 << width) - 1);
    const double mantissa = (exponent ? 1.0 : 0.0) + std::ldexp(fraction, -width);
    return std::ldexp(bits >> 15 ? -mantissa : mantissa, std::max(1, exponent) - bias);
}

struct Reference {
    std::vector<double> output, maximum, sum;
};

// Dense, two-pass FP64 oracle. Materialize all logits before normalizing.
Reference reference(const Params& p) {
    CHECK(p.block_table.empty());
    const size_t d = p.head_dim;
    const size_t first = p.window_size && p.window_size < p.seq_len ? p.seq_len - p.window_size : 0;
    const size_t entries = p.seq_len * p.n_kv_heads * d;
    std::vector<double> keys(entries), values(entries), logits(p.seq_len);
    for (size_t i = 0; i < entries; ++i) {
        keys[i] = read(p.key, i, p.kv_type);
        values[i] = read(p.value, i, p.kv_type);
    }
    Reference ref;
    ref.output.resize(d * p.n_q_heads);
    ref.maximum.resize(p.n_q_heads);
    ref.sum.resize(p.n_q_heads);
    for (size_t h = 0; h < p.n_q_heads; ++h) {
        const size_t kv = h * p.n_kv_heads / p.n_q_heads;
        for (size_t t = first; t < p.seq_len; ++t) {
            const auto offset = (t * p.n_kv_heads + kv) * d;
            double dot = 0.0;
            for (size_t i = 0; i < d; ++i)
                dot += p.query[h * d + i] * keys[offset + i];
            double x = dot / std::sqrt(static_cast<double>(d));
            if (p.softcap > 0.0f) x = p.softcap * std::tanh(x / p.softcap);
            logits[t] = x;
        }
        const auto start = logits.begin() + static_cast<std::ptrdiff_t>(first);
        ref.maximum[h] = *std::max_element(start, logits.end());
        for (size_t t = first; t < p.seq_len; ++t) {
            logits[t] = std::exp(logits[t] - ref.maximum[h]);
            ref.sum[h] += logits[t];
        }
        for (size_t t = first; t < p.seq_len; ++t) {
            const auto offset = (t * p.n_kv_heads + kv) * d;
            const auto weight = logits[t] / ref.sum[h];
            for (size_t i = 0; i < d; ++i) ref.output[h * d + i] += weight * values[offset + i];
        }
    }
    return ref;
}

std::array<double, 3> worst{};
size_t cases = 0;

template<class T>
void compare(const Params& p, const std::vector<float>& got, const std::vector<T>& expected) {
    CHECK(got.size() == expected.size());
    const double tolerance = p.kv_type == KVType::FP32 ? 1e-5 : 1e-3;
    auto& peak = worst[static_cast<size_t>(p.kv_type)];
    for (size_t i = 0; i < got.size(); ++i) {
        const auto err = std::abs(static_cast<double>(got[i]) - expected[i]);
        if (!(err < tolerance)) {
            std::cerr << "Mismatch at " << i << " length " << p.seq_len << " D " << p.head_dim
                      << " type " << static_cast<int>(p.kv_type) << " paged " << !p.block_table.empty()
                      << " got " << got[i] << " expected " << expected[i] << '\n';
            std::exit(1);
        }
        peak = std::max(peak, err);
    }
}

std::vector<float> split_result(const Params& p, size_t count, const Reference& ref) {
    const size_t heads = p.n_q_heads;
    const auto elements = heads * p.head_dim;
    std::vector<float> partial(count * elements, std::numeric_limits<float>::quiet_NaN());
    std::vector<double> maxima(count * heads), sums(count * heads);
    std::vector<Split> splits(count);
    const auto visible = p.window_size ? std::min(p.seq_len, p.window_size) : p.seq_len;
    for (size_t j = count; j-- > 0;) {
        Split& s = splits[j];
        s = {std::span(partial).subspan(j * elements, elements),
             std::span(maxima).subspan(j * heads, heads),
             std::span(sums).subspan(j * heads, heads)};
        CHECK(flash_decode_split_kv(p, j, count, s) == Status::Ok);
        if (j >= visible) {
            CHECK(std::all_of(s.partial_out.begin(), s.partial_out.end(), [](float x) { return x == 0; }));
            for (size_t h = 0; h < heads; ++h) {
                CHECK(s.max_logit[h] == -std::numeric_limits<double>::infinity());
                CHECK(s.sum_exp[h] == 0);
            }
        } else if (count == 1) {
            for (size_t h = 0; h < heads; ++h) {
                CHECK(std::abs(maxima[h] - ref.maximum[h]) <= 1e-11 * (1 + std::abs(ref.maximum[h])));
                CHECK(std::abs(sums[h] - ref.sum[h]) <= 1e-11 * ref.sum[h]);
            }
        }
    }
    std::vector<float> out(elements);
    CHECK(flash_decode_reduce_splits(heads, p.head_dim, splits, out) == Status::Ok);
    compare(p, out, ref.output);
    return out;
}

std::vector<float> verify(const Params& p, const Reference& ref) {
    std::vector<float> out(p.n_q_heads * p.head_dim, std::numeric_limits<float>::quiet_NaN());
    CHECK(flash_decode(p, out) == Status::Ok);
    compare(p, out, ref.output);
    const auto single = split_result(p, 1, ref);
    const auto eight = split_result(p, 8, ref);
    compare(p, single, out);
    compare(p, eight, single);
    ++cases;
    return out;
}

template<class T>
void run_case(Params p, size_t block_size) {
    Random rng;
    const auto stride = p.n_kv_heads * p.head_dim;
    std::vector<float> q(p.n_q_heads * p.head_dim);
    for (float& x : q) x = rng.fp32() * 2;
    std::vector<T> keys(p.seq_len * stride), values(keys.size());
    for (auto* data : {&keys, &values}) {
        for (auto& x : *data) {
            if constexpr (std::is_same_v<T, float>) x = rng.fp32();
            else x = rng.packed(p.kv_type);
        }
    }
    p.query = q;
    p.key = keys.data();
    p.value = values.data();
    const auto ref = reference(p);
    const auto dense = verify(p, ref);

    // Reverse the pages, leave gaps, and poison all unused slots and page tails.
    const auto logical = (p.seq_len + block_size - 1) / block_size;
    std::vector<std::uint32_t> table(logical);
    p.num_blocks = logical * 2 + 1;
    p.block_size = block_size;
    p.block_table = table;
    const auto poison = [] {
        if constexpr (std::is_same_v<T, float>) return std::numeric_limits<float>::quiet_NaN();
        else return std::uint16_t{0xffff};
    }();
    std::vector<T> pk(p.num_blocks * block_size * stride, poison), pv(pk);
    for (size_t b = 0; b < logical; ++b) {
        table[b] = static_cast<std::uint32_t>((logical - b) * 2 - 1);
        const size_t from = b * block_size * stride;
        const auto to = table[b] * block_size * stride;
        const auto n = std::min(block_size * stride, keys.size() - from);
        std::copy_n(keys.data() + from, n, pk.data() + to);
        std::copy_n(values.data() + from, n, pv.data() + to);
    }
    p.key = pk.data();
    p.value = pv.data();
    compare(p, verify(p, ref), dense);
}

void matrix(Backend backend) {
    for (auto type : {KVType::FP32, KVType::FP16, KVType::BF16}) {
        const auto run = [=](size_t length, size_t heads, size_t kv, size_t dim, size_t page,
                             size_t window = 0, float cap = 0.0f) {
            Params p{.seq_len = length, .n_q_heads = heads, .n_kv_heads = kv, .head_dim = dim,
                     .kv_type = type, .window_size = window, .softcap = cap, .backend = backend};
            if (type == KVType::FP32) run_case<float>(p, page);
            else run_case<std::uint16_t>(p, page);
        };
        for (auto length : {1U, 15U, 64U, 513U, 4096U}) {
            run(length, 6, 2, 64, 13);
            run(length, 8, 2, 128, 32);
            run(length, 4, 2, 192, 37);
            run(length, 2, 2, 256, 64);
        }
        run(65, 32, 8, 128, 16);
        run(33, 64, 8, 128, 7, 17, 0.5f);
        run(513, 15, 3, 64, 17, 155);
        run(64, 7, 1, 256, 1, 0, 0.25f);
        run(15, 12, 2, 192, 4, 1);
        run(64, 5, 1, 128, 9, 1000, 2.0f);
    }
}

void extremes(Backend backend) {
    constexpr size_t d = 64;
    constexpr size_t length = 129;
    std::array<float, 3 * d> q{};
    std::vector<float> keys(length * d), values(length * d);
    q[0] = 8;
    q[d] = -8;
    for (size_t t = 0; t < length; ++t) {
        keys[t * d] = 10000.0f + static_cast<float>(t) * 0.5f;
        for (size_t i = 0; i < d; ++i)
            values[t * d + i] = static_cast<float>((i + t) % 7) - 3;
    }
    Params p{.seq_len = length, .n_q_heads = 3, .n_kv_heads = 1, .head_dim = d,
             .query = q, .key = keys.data(), .value = values.data(), .backend = backend};
    verify(p, reference(p));  // large positive, large negative, and exactly equal logits
    const auto huge = std::numeric_limits<float>::max();
    q[0] = huge;
    q[d] = -huge;
    for (size_t t = 0; t < length; ++t) keys[t * d] = (t % 3) ? huge : -huge;
    verify(p, reference(p));  // even the unscaled dot cannot fit in FP32
    p.softcap = 3.0f;
    verify(p, reference(p));

    // Directly check widening including signs, subnormals and the largest finite numbers.
    for (auto type : {KVType::FP16, KVType::BF16}) {
        std::array<std::uint16_t, d> bits{};
        const std::array<std::uint16_t, 8> samples{0, 1, 0x8001, 0x03ff, 0x0400, 0x807f, 0x3c00,
            static_cast<std::uint16_t>(type == KVType::FP16 ? 0x7bff : 0x7f7f)};
        for (size_t i = 0; i < d; ++i) bits[i] = samples[i % samples.size()];
        p = {.seq_len = 1, .n_q_heads = 1, .n_kv_heads = 1, .head_dim = d, .kv_type = type,
             .query = q, .key = bits.data(), .value = bits.data(), .backend = backend};
        std::array<float, d> out{};
        CHECK(flash_decode(p, out) == Status::Ok);
        for (size_t i = 0; i < d; ++i) CHECK(out[i] == read(bits.data(), i, type));
    }
}

void boundaries() {
    constexpr size_t d = 64;
    std::array<float, d> q{}, k{}, v{}, out{};
    std::array<double, 1> m{}, l{};
    Split split{out, m, l};
    Params p{.seq_len = 0, .n_q_heads = 1, .n_kv_heads = 1, .head_dim = d, .query = q};
    out.fill(42);
    CHECK(flash_decode(p, out) == Status::Ok);
    CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 0; }));
    CHECK(flash_decode_split_kv(p, 0, 1, split) == Status::Ok);
    CHECK(m[0] == -std::numeric_limits<double>::infinity() && l[0] == 0);
    std::array<float, d> reduced{};
    reduced.fill(42);
    CHECK(flash_decode_reduce_splits(1, d, {&split, 1}, reduced) == Status::Ok);
    CHECK(out == reduced);

    p.seq_len = 1;
    const auto bad = Status::InvalidArgument;
    CHECK(flash_decode(p, out) == bad);
    p.key = k.data();
    p.value = v.data();
    CHECK(flash_decode(p, {}) == bad);
    CHECK(flash_decode_split_kv(p, 0, 0, split) == bad);
    CHECK(flash_decode_split_kv(p, 1, 1, split) == bad);
    CHECK(flash_decode_split_kv(p, 0, 1, {out, m, {}}) == bad);
    CHECK(flash_decode_reduce_splits(1, d, {}, out) == bad);
    CHECK(flash_decode_reduce_splits(1, d, {&split, 1}, {}) == bad);
    CHECK(flash_decode_reduce_splits(2, d, {&split, 1}, q) == bad);
    auto invalid = [&](auto modify) {
        auto copy = p;
        modify(copy);
        CHECK(flash_decode(copy, out) == bad);
    };
    invalid([](Params& a) { a.n_q_heads = 0; });
    invalid([](Params& a) { a.n_kv_heads = 0; });
    invalid([](Params& a) { a.n_kv_heads = 2; });
    invalid([](Params& a) { a.head_dim = 32; });
    invalid([](Params& a) { a.query = {}; });
    invalid([](Params& a) { a.kv_type = static_cast<KVType>(99); });
    invalid([](Params& a) { a.backend = static_cast<Backend>(99); });
    invalid([](Params& a) { a.softcap = -1; });
    invalid([](Params& a) { a.softcap = std::numeric_limits<float>::quiet_NaN(); });
    invalid([](Params& a) { a.softcap = std::numeric_limits<float>::infinity(); });
    invalid([](Params& a) { a.seq_len = std::numeric_limits<size_t>::max(); });
    invalid([](Params& a) { a.n_q_heads = std::numeric_limits<size_t>::max(); });

    std::array<std::uint32_t, 1> table{1};
    p.block_table = table;
    p.block_size = 1;
    p.num_blocks = 1;
    CHECK(flash_decode(p, out) == bad);
    table[0] = 0;
    CHECK(flash_decode(p, out) == Status::Ok);
    invalid([](Params& a) { a.block_size = 0; });
    invalid([](Params& a) { a.num_blocks = 0; });
    invalid([](Params& a) { a.seq_len = 2; });
    invalid([](Params& a) { a.num_blocks = std::numeric_limits<size_t>::max(); });
    if (best_backend() == Backend::Scalar) {
        p.backend = Backend::AVX2;
        CHECK(flash_decode(p, out) == Status::UnsupportedBackend);
    }
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite = argv[1];
    if (suite == "edge") {
        boundaries();
        extremes(Backend::Scalar);
        extremes(Backend::Auto);
    } else {
        Backend backend = Backend::Auto;
        if (suite == "scalar") backend = Backend::Scalar;
        else if (suite == "avx2") {
            if (best_backend() != Backend::AVX2) return 77;
            backend = Backend::AVX2;
        } else CHECK(suite == "auto");
        matrix(backend);
    }
    std::cout << cases << " cases, peak absolute errors (FP32 FP16 BF16) "
              << worst[0] << " " << worst[1] << " " << worst[2] << '\n';
}

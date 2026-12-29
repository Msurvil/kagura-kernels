// SPDX-License-Identifier: MIT
#pragma once

#include "mla_fp8/mla.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace fixture {
using namespace mla_fp8;

inline void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

inline float max_error(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "mismatched tensor sizes");
    float error = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output");
        error = std::max(error, std::abs(a[i] - b[i]));
    }
    return error;
}

inline float compare(const char* label, const std::vector<float>& a,
                     const std::vector<float>& b, float tolerance) {
    const float error = max_error(a, b);
    std::printf("%s max_abs_err=%.9g\n", label, error);
    check(error < tolerance, "error threshold exceeded");
    return error;
}

// Reproducible inputs in [-1,1) across standard library implementations.
struct Generator {
    std::uint32_t state = 0x93cb712du;
    void fill(std::vector<float>& v, float scale = 1) {
        for (float& x : v) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            x = (static_cast<float>(state >> 8) * 0x1p-23f - 1.0f) * scale;
        }
    }
};

struct Sample {
    Plan p;
    Metadata m;
    int queries;
    std::vector<float> q, rope, c, pe;
    std::vector<std::uint8_t> packed_c, packed_pe;
    std::vector<float> cs, ps;
    std::vector<std::int32_t> indices;
    std::vector<float> scratch, out;

    Sample(Plan plan, Metadata meta)
        : p(plan), m(meta), queries(p.rows * p.heads),
          q(queries * d_c), rope(queries * d_rope), c(m.seq_len * d_c), pe(m.seq_len * d_rope),
          packed_c(c.size()), packed_pe(pe.size()), cs(c.size() / p.block_size),
          ps(pe.size() / std::min(p.block_size, d_rope)), indices(p.rows * m.top_k),
          scratch(workspace_floats(p)), out(q.size()) {
        Generator rng;
        rng.fill(q);
        rng.fill(rope);
        rng.fill(c);
        rng.fill(pe);
        for (int row = 0; row < p.rows; ++row)
            for (int j = 0; j < m.top_k; ++j)
                indices[row * m.top_k + j] =
                    j < m.seq_len ? (j * 2039 + row * 31 + 7) % m.seq_len : -1;
        repack();
    }

    Query query() const { return {q.data(), rope.data()}; }
    Fp32KV kv() const { return {c.data(), pe.data()}; }
    PackedStorage storage() { return {packed_c.data(), packed_pe.data(), cs.data(), ps.data()}; }
    PackedKV packed() { return storage().view(); }
    void repack() { pack_kv(m.seq_len, p.block_size, kv(), storage()); }
    Partials work() { return partition(p, scratch.data()); }
    const std::int32_t* mask() const { return m.top_k ? indices.data() : nullptr; }

    void run() { split_fp8(p, m, query(), packed(), mask(), work(), out.data()); }
    std::vector<float> oracle(bool quantized = false) {
        std::vector<float> reference(out.size());
        if (quantized) {
            std::vector<float> cc(c.size()), pp(pe.size());
            unpack_kv(m.seq_len, p.block_size, packed(), cc.data(), pp.data());
            absorbed_fp32(p, m, query(), {cc.data(), pp.data()}, mask(), reference.data());
        } else {
            absorbed_fp32(p, m, query(), kv(), mask(), reference.data());
        }
        return reference;
    }
};

inline constexpr float attention_scale = 0.07216878365f; // 1/sqrt(128+64)
inline constexpr int lengths[] = {4096, 16384, 65536};
inline constexpr Plan bench_plan{1, 16, 128, 128, attention_scale};

inline std::size_t cache_bytes(const Sample& a) {
    return a.packed_c.size() + a.packed_pe.size() + (a.cs.size() + a.ps.size()) * sizeof(float);
}

} // namespace fixture

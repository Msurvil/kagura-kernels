// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <cmath>
#include <limits>

namespace mla_fp8 {
using detail::require;

bool valid(Plan p) noexcept {
    return p.rows >= 1 && p.rows <= 8 && p.heads >= 1 && p.heads <= 128 &&
           p.splits >= 1 && p.splits <= max_splits && detail::valid_block(p.block_size) &&
           p.softmax_scale > 0 && std::isfinite(p.softmax_scale);
}

bool valid(Metadata m) noexcept {
    return m.seq_len >= 1 && m.seq_len <= max_seq_len && m.top_k >= 0 && m.top_k <= max_top_k;
}

std::size_t workspace_floats(Plan p) {
    require(valid(p));
    return static_cast<std::size_t>(p.rows * p.heads * p.splits) * (d_c + 2);
}

Partials partition(Plan p, float* workspace) {
    require(valid(p) && workspace);
    const int count = p.rows * p.heads * p.splits;
    float* maxima = workspace + count * d_c;
    return {workspace, maxima, maxima + count};
}

namespace {
constexpr float empty_max = -std::numeric_limits<float>::infinity();

void check(Plan p, Metadata m, Query q, const std::int32_t* indices, float* out) {
    require(valid(p) && valid(m) && q.absorbed && q.rope && out && (!m.top_k || indices));
}

void check(Partials work) {
    require(work.out_partial && work.max_l && work.sum_exp);
}

float dot(const float* a, const float* b, int width) {
    float sum = 0;
    for (int i = 0; i < width; ++i) sum += a[i] * b[i];
    return sum;
}

void add_weighted(float* out, float weight, const float* x) {
    for (int i = 0; i < d_c; ++i) out[i] += weight * x[i];
}

void normalize(float* out, int width, float sum) {
    if (sum > 0) {
        const float inverse = 1.0f / sum;
        for (int i = 0; i < width; ++i) out[i] *= inverse;
    }
}

struct Selection {
    Metadata meta;
    const std::int32_t* indices;
    int row;

    int count() const { return meta.top_k ? meta.top_k : meta.seq_len; }

    template<class F>
    void visit(int begin, int end, F fn) const {
        for (int i = begin; i < end; ++i) {
            const int t = meta.top_k ? indices[row * meta.top_k + i] : i;
            if (t >= 0 && t < meta.seq_len) fn(t);
        }
    }
};

// Independent two-pass oracle. No online state or split reduction is used.
template<class Score, class AddValue>
void softmax(Selection keys, Score score, AddValue add, float* out, int width) {
    std::fill_n(out, width, 0.0f);
    float maximum = empty_max;
    keys.visit(0, keys.count(), [&](int t) { maximum = std::max(maximum, score(t)); });
    float sum = 0;
    keys.visit(0, keys.count(), [&](int t) {
        const float weight = std::exp(score(t) - maximum);
        sum += weight;
        add(t, weight);
    });
    normalize(out, width, sum);
}

float score(Plan p, Query q, int h, const float* c, const float* pe) {
    return p.softmax_scale * (dot(q.absorbed + h * d_c, c, d_c) +
                              dot(q.rope + h * d_rope, pe, d_rope));
}

struct FloatRows {
    Fp32KV kv;
    Fp32KV load(int token) const {
        return {kv.c_kv + token * d_c, kv.k_pe + token * d_rope};
    }
};

struct PackedRows {
    PackedKV kv;
    int block;
    alignas(64) float c[d_c];
    alignas(64) float pe[d_rope];

    Fp32KV load(int token) {
        detail::unpack_row(kv.c_kv, kv.c_scales, d_c, block, token, c);
        detail::unpack_row(kv.k_pe, kv.k_scales, d_rope, block, token, pe);
        return {c, pe};
    }
};

template<class Rows>
void online(Plan p, Metadata m, Query q, Rows& cache, const std::int32_t* indices,
            Partials work, float* latent) {
    check(p, m, q, indices, latent);
    check(work);
    for (int h = 0; h < p.rows * p.heads; ++h) {
        Selection keys{m, indices, h / p.heads};
        for (int s = 0; s < p.splits; ++s) {
            const int part = h * p.splits + s;
            float* out = work.out_partial + part * d_c;
            std::fill_n(out, d_c, 0.0f);
            float maximum = empty_max;
            float sum = 0;
            keys.visit(keys.count() * s / p.splits, keys.count() * (s + 1) / p.splits,
                       [&](int t) {
                const auto row = cache.load(t);
                const float logit = score(p, q, h, row.c_kv, row.k_pe);
                if (logit > maximum) {
                    const float factor = std::exp(maximum - logit);
                    sum = sum * factor + 1;
                    for (int i = 0; i < d_c; ++i) out[i] = out[i] * factor + row.c_kv[i];
                    maximum = logit;
                } else {
                    const float weight = std::exp(logit - maximum);
                    sum += weight;
                    add_weighted(out, weight, row.c_kv);
                }
            });
            work.max_l[part] = maximum;
            work.sum_exp[part] = sum;
        }
    }
    reduce_splits(p, work, latent);
}
} // namespace

void absorb_queries(Plan p, Projections w, const float* q_nope, float* absorbed) {
    require(valid(p) && q_nope && absorbed && w.key_dim > 0 && w.w_key);
    for (int h = 0; h < p.rows * p.heads; ++h) {
        float* dst = absorbed + h * d_c;
        std::fill_n(dst, d_c, 0.0f);
        const float* q = q_nope + static_cast<std::size_t>(h) * w.key_dim;
        const float* matrix = w.w_key + static_cast<std::size_t>(h % p.heads) * w.key_dim * d_c;
        for (int j = 0; j < w.key_dim; ++j)
            add_weighted(dst, q[j], matrix + static_cast<std::size_t>(j) * d_c);
    }
}

void project_values(Plan p, Projections w, const float* latent, float* values) {
    require(valid(p) && latent && values && w.value_dim > 0 && w.w_value);
    for (int h = 0; h < p.rows * p.heads; ++h) {
        float* dst = values + static_cast<std::size_t>(h) * w.value_dim;
        const float* matrix = w.w_value + static_cast<std::size_t>(h % p.heads) * w.value_dim * d_c;
        for (int j = 0; j < w.value_dim; ++j)
            dst[j] = dot(matrix + static_cast<std::size_t>(j) * d_c, latent + h * d_c, d_c);
    }
}

void explicit_fp32(Plan p, Metadata m, Projections w, const float* q_nope,
                   const float* q_rope, Fp32KV kv, const std::int32_t* indices, float* values) {
    check(p, m, {q_nope, q_rope}, indices, values);
    require(kv.c_kv && kv.k_pe && w.key_dim > 0 && w.value_dim > 0 && w.w_key && w.w_value);
    for (int h = 0; h < p.rows * p.heads; ++h) {
        const auto head = static_cast<std::size_t>(h % p.heads);
        const auto qh = static_cast<std::size_t>(h);
        const float* key = w.w_key + head * w.key_dim * d_c;
        const float* value = w.w_value + head * w.value_dim * d_c;
        float* dst = values + qh * w.value_dim;
        softmax({m, indices, h / p.heads}, [&](int t) {
            float logit = 0;
            for (int j = 0; j < w.key_dim; ++j) {
                const float k = dot(key + static_cast<std::size_t>(j) * d_c, kv.c_kv + t * d_c, d_c);
                logit += q_nope[qh * w.key_dim + j] * k;
            }
            const float rope = dot(q_rope + h * d_rope, kv.k_pe + t * d_rope, d_rope);
            return (logit + rope) * p.softmax_scale;
        }, [&](int t, float weight) {
            for (int j = 0; j < w.value_dim; ++j)
                dst[j] += weight * dot(value + static_cast<std::size_t>(j) * d_c,
                                       kv.c_kv + t * d_c, d_c);
        }, dst, w.value_dim);
    }
}

void absorbed_fp32(Plan p, Metadata m, Query q, Fp32KV kv,
                   const std::int32_t* indices, float* latent) {
    check(p, m, q, indices, latent);
    require(kv.c_kv && kv.k_pe);
    for (int h = 0; h < p.rows * p.heads; ++h) {
        float* out = latent + h * d_c;
        softmax({m, indices, h / p.heads}, [&](int t) {
            return score(p, q, h, kv.c_kv + t * d_c, kv.k_pe + t * d_rope);
        }, [&](int t, float weight) {
            add_weighted(out, weight, kv.c_kv + t * d_c);
        }, out, d_c);
    }
}

void split_fp32(Plan p, Metadata m, Query q, Fp32KV kv,
                const std::int32_t* indices, Partials scratch, float* latent) {
    require(kv.c_kv && kv.k_pe);
    FloatRows cache{kv};
    online(p, m, q, cache, indices, scratch, latent);
}

void split_fp8(Plan p, Metadata m, Query q, PackedKV kv,
               const std::int32_t* indices, Partials scratch, float* latent) {
    require(kv.c_kv && kv.k_pe && kv.c_scales && kv.k_scales);
    PackedRows cache{kv, p.block_size, {}, {}};
    online(p, m, q, cache, indices, scratch, latent);
}

void reduce_splits(Plan p, Partials work, float* latent) {
    require(valid(p) && latent);
    check(work);
    for (int h = 0; h < p.rows * p.heads; ++h) {
        float* out = latent + h * d_c;
        std::fill_n(out, d_c, 0.0f);
        const int base = h * p.splits;
        float maximum = empty_max;
        for (int i = base; i < base + p.splits; ++i)
            if (work.sum_exp[i] > 0) maximum = std::max(maximum, work.max_l[i]);
        float sum = 0;
        for (int i = base; i < base + p.splits; ++i) {
            if (work.sum_exp[i] == 0) continue; // avoid exp(-inf - -inf)
            const float factor = std::exp(work.max_l[i] - maximum);
            sum += factor * work.sum_exp[i];
            add_weighted(out, factor, work.out_partial + i * d_c);
        }
        normalize(out, d_c, sum);
    }
}
} // namespace mla_fp8

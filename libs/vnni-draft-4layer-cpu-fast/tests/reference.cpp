#include "reference.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
using namespace vnni_draft;
using Vec = std::vector<float>;

Vec row(const Matrix& m, std::size_t index) {
    constexpr float magnitudes[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
    Vec result;
    result.reserve(m.columns());
    for (const auto& b : m.row(index)) {
        const float scale = std::ldexp(1.0f, static_cast<int>(b.exponent) - 127);
        for (auto pair : b.packed) {
            for (int code : {pair & 15, pair >> 4}) {
                if (result.size() == m.columns()) return result;
                const float w = magnitudes[code & 7] * scale;
                result.push_back((code & 8) ? -w : w);
            }
        }
    }
    return result;
}

Vec linear(const Matrix& m, Vec x, bool q8) {
    if (q8) {
        for (std::size_t start = 0; start < x.size(); start += 32) {
            const auto end = std::min(x.size(), start + 32);
            float amax = 0;
            for (auto i = start; i < end; ++i) amax = std::max(amax, std::abs(x[i]));
            if (!amax) continue;
            const float step = amax / 127;
            Vec codes;
            for (auto i = start; i < end; ++i)
                codes.push_back(std::round(x[i] * (1 / step)));
            double numer = 0, denom = 0;
            for (auto i = start; i < end; ++i) {
                const double q = codes[i - start];
                numer += x[i] * q;
                denom += q * q;
            }
            const auto fitted = static_cast<float>(numer / denom);
            for (auto i = start; i < end; ++i)
                x[i] = codes[i - start] * fitted;
        }
    }
    Vec result(m.rows());
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const Vec w = row(m, r);
        result[r] = std::inner_product(w.begin(), w.end(), x.begin(), 0.0f);
    }
    return result;
}

Vec rms(Vec x, const Vec& gain) {
    const float squares = std::inner_product(x.begin(), x.end(), x.begin(), 0.0f);
    const float scale = 1 / std::sqrt(squares / static_cast<float>(x.size()) + 1e-5f);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = x[i] * scale * gain[i];
    return x;
}

Vec rope(Vec x, std::size_t pos) {
    for (std::size_t i = 0; i < x.size(); i += 2) {
        const double theta = static_cast<double>(pos) /
                             std::pow(10000.0, static_cast<double>(i) / x.size());
        const auto c = static_cast<float>(std::cos(theta));
        const auto s = static_cast<float>(std::sin(theta));
        const float a = x[i], b = x[i + 1];
        x[i] = c * a - s * b;
        x[i + 1] = s * a + c * b;
    }
    return x;
}

struct History {
    std::vector<Vec> keys, values;
};

Vec mix(const Vec& qkv, Shape s, History& history) {
    const auto pos = history.keys.size();
    const auto d = s.head_dim;
    const auto kv = qkv.begin() + s.heads * d;
    history.keys.push_back(rope(Vec(kv, kv + d), pos));
    history.values.emplace_back(kv + d, qkv.end());
    Vec result(s.heads * d);
    for (std::size_t h = 0; h < s.heads; ++h) {
        const auto start = qkv.begin() + h * d;
        const auto query = rope(Vec(start, start + d), pos);
        Vec logits;
        for (const auto& key : history.keys)
            logits.push_back(std::inner_product(key.begin(), key.end(), query.begin(), 0.0f)
                             / std::sqrt(static_cast<float>(d)));
        const auto peak = *std::max_element(logits.begin(), logits.end());
        for (auto& w : logits) w = std::exp(w - peak);
        const float sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t t = 0; t <= pos; ++t)
                result[h * d + i] += (logits[t] / sum) * history.values[t][i];
    }
    return result;
}
} // namespace

std::vector<Vec> reference(const Model& model, std::span<const std::uint32_t> tokens, bool q8) {
    std::array<History, 4> histories;
    std::vector<Vec> logits;
    for (auto token : tokens) {
        auto x = row(model.embedding, token);
        for (std::size_t i = 0; i < histories.size(); ++i) {
            const auto& layer = model.layers[i];
            const auto qkv = linear(layer.qkv, rms(x, layer.attention_norm), q8);
            const auto a = linear(layer.output, mix(qkv, model.shape, histories[i]), q8);
            for (std::size_t j = 0; j < x.size(); ++j) x[j] += a[j];
            const auto norm = rms(x, layer.ffn_norm);
            auto g = linear(layer.gate, norm, q8);
            const auto u = linear(layer.up, norm, q8);
            for (std::size_t j = 0; j < g.size(); ++j)
                g[j] = (g[j] / (1.0f + std::exp(-g[j]))) * u[j];
            const auto y = linear(layer.down, g, q8);
            for (std::size_t j = 0; j < x.size(); ++j) x[j] += y[j];
        }
        logits.push_back(linear(model.head, rms(x, model.final_norm), q8));
    }
    return logits;
}

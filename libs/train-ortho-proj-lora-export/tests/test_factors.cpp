#include "support.hpp"

#include <array>

using namespace ortho_lora;

namespace {
void verify(Shape s, float scale) {
    std::uint32_t state = 19;
    auto sample = [&] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * 0x1p-24f - 0.5f;
    };
    std::vector<float> w(s.out * s.in), u(s.in * s.rank), x(s.in);
    for (auto& v : w) v = sample();
    for (auto& v : x) v = sample();
    // Columns of a normalized sign matrix give an exact FP32 basis here.
    const float normalization = 1.0f / std::sqrt(static_cast<float>(s.in));
    for (std::size_t j = 0; j < s.in; ++j)
        for (std::size_t r = 0; r < s.rank; ++r)
            u[j * s.rank + r] = (std::popcount(j & r) & 1) ? -normalization : normalization;

    auto layer = factorize("blk.0.attn_v.weight", s, w, u, scale);
    std::vector<float> a(u.size()), b(s.out * s.rank);
    factorize_into(s, w, u, scale, a, b);
    CHECK(test::identical(layer.a, a));
    CHECK(test::identical(layer.b, b));
    for (std::size_t r = 0; r < s.rank; ++r) {
        for (std::size_t j = 0; j < s.in; ++j)
            CHECK(a[r * s.in + j] == u[j * s.rank + r]);
        for (std::size_t i = 0; i < s.out; ++i) {
            double expected = 0;
            for (std::size_t j = 0; j < s.in; ++j)
                expected += static_cast<double>(w[i * s.in + j]) * u[j * s.rank + r];
            CHECK(b[i * s.rank + r] == static_cast<float>(-scale * expected));
        }
    }

    const float alpha = static_cast<float>(s.rank);
    const auto bytes = encode_gguf({"llama", alpha, {layer}}).bytes;
    const auto imported = decode_gguf(bytes);
    std::vector<double> scratch(s.rank);
    std::vector<float> y(s.out), edited = w, backup(w.size());
    matvec(imported.layers.front(), imported.alpha, w, x, y, scratch);
    WeightEdit edit(imported.layers.front(), edited, backup);
    edit.apply(alpha);

    // Independent reference applies the projection to x before multiplying by W.
    std::vector<double> projected(x.begin(), x.end());
    for (std::size_t r = 0; r < s.rank; ++r) {
        double dot = 0;
        for (std::size_t j = 0; j < s.in; ++j)
            dot += static_cast<double>(u[j * s.rank + r]) * x[j];
        for (std::size_t j = 0; j < s.in; ++j)
            projected[j] -= scale * dot * u[j * s.rank + r];
    }
    double error = 0, materialized_error = 0;
    for (std::size_t i = 0; i < s.out; ++i) {
        double reference = 0, actual = 0;
        for (std::size_t j = 0; j < s.in; ++j) {
            reference += w[i * s.in + j] * projected[j];
            actual += static_cast<double>(edited[i * s.in + j]) * x[j];
        }
        error += (reference - y[i]) * (reference - y[i]);
        materialized_error += (reference - actual) * (reference - actual);
    }
    CHECK(std::sqrt(error) <= 1e-5);
    CHECK(std::sqrt(materialized_error) <= 1e-5);
    edit.apply(-alpha);
    CHECK(test::identical(edited, w));
}
} // namespace

int main() {
    for (auto rank : std::array<std::size_t, 7>{1, 2, 7, 8, 9, 17, 64})
        for (float scale : {0.f, -0.45f, 1.f, 0.683f})
            verify({64, 19, rank}, scale);
    verify({1, 1, 1}, 1.f);
    verify({4, 11, 3}, 0.25f);
}

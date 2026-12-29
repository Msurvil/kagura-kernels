#include "support.hpp"

#include <algorithm>

using namespace ortho_lora;

namespace {
double element(const Adapter& adapter, const std::string& name, std::size_t i, std::size_t j) {
    for (const auto& l : adapter.layers) {
        if (name != l.name) continue;
        const auto s = l.shape;
        double dot = 0;
        for (std::size_t r = 0; r < s.rank; ++r)
            dot += static_cast<double>(l.b[i * s.rank + r]) * l.a[r * s.in + j];
        return adapter.alpha * dot / static_cast<double>(s.rank);
    }
    return 0;
}

void verify(const Adapter& result, const Adapter& left, const Adapter& right, double sign) {
    const auto roundtrip = decode_gguf(encode_gguf(result).bytes);
    CHECK(roundtrip.layers.size() == 3 && roundtrip.alpha == 4);
    CHECK(roundtrip.layers[0].name == "a" && roundtrip.layers[0].shape.rank == 1);
    CHECK(roundtrip.layers[1].name == "b" && roundtrip.layers[1].shape.rank == 4);
    CHECK(roundtrip.layers[2].name == "c" && roundtrip.layers[2].shape.rank == 2);
    for (const auto& layer : roundtrip.layers) {
        for (std::size_t i = 0; i < layer.shape.out; ++i)
            for (std::size_t j = 0; j < layer.shape.in; ++j) {
                const double ref = element(left, layer.name, i, j) + sign * element(right, layer.name, i, j);
                CHECK(std::abs(element(roundtrip, layer.name, i, j) - ref) < 1e-6);
            }
    }
}
} // namespace

int main() {
    Adapter left{"llama", 0.75f, {{"b", {3, 2, 1}, {1, 2, 3}, {-0.5f, 0.1f}},
                                  {"a", {2, 1, 1}, {-1, 2}, {3}}}};
    Adapter right{"llama", -1.25f, {{"c", {2, 1, 2}, {1, 0, 0, 1}, {1.5f, 1}},
                                     {"b", {3, 2, 3}, {1, 2, 3, 0, -1, -2, 0, 1, 0}, {1, 2, 3, 4, 5, 6}}}};
    verify(merge(left, right), left, right, 1);
    verify(diff(left, right), left, right, -1);
    verify(diff(right, left), right, left, -1);
    const auto zero = diff(right, right);
    CHECK(element(zero, "b", 1, 2) == 0);
    left.alpha = 0.f;
    verify(merge(left, right), left, right, 1);
    auto bad = right;
    bad.architecture = "other";
    REJECT(merge(left, bad));
    bad = right;
    bad.layers[1].shape.out = 1;
    bad.layers[1].b.resize(3);
    REJECT(diff(left, bad));
    bad = right;
    bad.layers[0].name = "b";
    REJECT(merge(left, bad));
}

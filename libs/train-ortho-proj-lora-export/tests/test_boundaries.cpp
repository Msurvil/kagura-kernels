#include "support.hpp"

#include <array>
#include <limits>

using namespace ortho_lora;

int main() {
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<float>::infinity();
    const auto high = std::numeric_limits<float>::max();
    constexpr Shape s{2, 2, 1};
    std::array<float, 4> w{1, 2, 3, 4};
    std::array<float, 2> u{1, 0}, a{}, b{}, x{1, -1}, y{};
    std::array<double, 1> work{};

    for (Shape bad : {Shape{0, 1, 1}, Shape{1, 0, 1}, Shape{1, 1, 0}, Shape{2, 2, 3},
                      Shape{std::numeric_limits<std::size_t>::max(), 2, 1}})
        REJECT(factorize("w", bad, w, u, 1.f));
    REJECT(factorize("w", s, u, u, 0.f));
    REJECT(factorize("w", s, w, w, 0.f));
    REJECT(factorize("w", s, w, u, nan));
    REJECT(factorize("w", s, w, u, high));
    REJECT(factorize_into(s, w, u, 1, a, w));
    REJECT(factorize_into(s, w, u, 1, a, a));
    REJECT(factorize_into(s, w, u, 1, std::span(w).subspan(1, 2), b));
    REJECT(factorize_into(s, w, u, 1, a, u));
    w[3] = inf;
    REJECT(factorize_into(s, w, u, 0, a, b));
    w[3] = 4;
    u[1] = nan;
    REJECT(factorize_into(s, w, u, 1, a, b));
    u[1] = 0;

    auto layer = factorize("w", s, w, u, 0.5f);
    matvec(layer, 2, w, x, y, work);
    CHECK(y[0] == -2.f && y[1] == -4.f);
    REJECT(matvec(layer, 1, w, x, x, work));
    REJECT(matvec(layer, 1, w, x, y, {}));
    REJECT(matvec(layer, 1, w, x, w, work));
    REJECT(matvec(layer, nan, w, x, y, work));
    REJECT(matvec(layer, 1, u, x, y, work));
    REJECT(matvec(layer, 1, w, w, y, work));
    REJECT(matvec(layer, 1, w, x, layer.b, work));
    REJECT(WeightEdit(layer, w, w));
    REJECT(WeightEdit(layer, w, u));
    layer.a.clear();
    REJECT(matvec(layer, 1, w, x, y, work));

    auto sample = test::example();
    REJECT(encode_gguf(sample, {{}, 0}));
    REJECT(encode_gguf(sample, {{}, 4}));
    REJECT(encode_gguf(sample, {static_cast<Precision>(17)}));
    sample.layers[0].name.assign(57, 'w');
    CHECK(!encode_gguf(sample).bytes.empty());
    sample.layers[0].name.push_back('w');
    REJECT(encode_gguf(sample));
    sample.layers[0].name = "q.\xf0\x9f\x8c\x90";
    CHECK(decode_gguf(encode_gguf(sample).bytes).layers[0].name == sample.layers[0].name);
    for (const char* name : {"\xed\xa0\x80", "\xe0\x80\x80", "\xc2", "\xf4\x90\x80\x80"}) {
        sample.layers[0].name = name;
        REJECT(encode_gguf(sample));
    }
    sample = test::example();
    sample.layers[0].b[0] = nan;
    REJECT(encode_gguf(sample));
    sample = test::example();
    sample.alpha = inf;
    REJECT(encode_gguf(sample));
    sample = test::example();
    sample.architecture.clear();
    REJECT(encode_gguf(sample));
    sample = test::example();
    sample.layers.clear();
    REJECT(encode_gguf(sample));
}

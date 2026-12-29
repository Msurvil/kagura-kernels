#include "test.hpp"

#include <array>
#include <vector>

using namespace parity;
template<class T>
void check_half(std::span<const float> a, std::span<const float> b) {
    std::vector<T> w, x;
    std::vector<float> decoded_w, decoded_x;
    for (std::size_t i = 0; i < a.size(); ++i) {
        w.push_back(T::from_float(a[i]));
        x.push_back(T::from_float(b[i]));
        decoded_w.push_back(w.back().to_float());
        decoded_x.push_back(x.back().to_float());
    }
    const auto expected = dot(decoded_w, decoded_x, Backend::scalar);
    CHECK(test::same_bits(dot(w, x), expected));
    CHECK(test::same_bits(dot(w, x, Backend::scalar), expected));
}

int main() {
    for (std::size_t k = 0; k <= 97; ++k) {
        std::vector<float> a(k), b(k);
        generate(Pattern::normal, 999 + k, a, b);
        CHECK(test::same_bits(dot(a, b), dot(a, b, Backend::scalar)));
        CHECK(test::close(dot(a, b), gold_dot(a, b), 1e-5));
        check_half<Fp16>(a, b);
        check_half<Bf16>(a, b);
    }
    std::array<float, 16> a{}, b{};
    a[0] = -1;
    b[0] = 1;
    a[8] = 1.f + 0x1p-23f;
    b[8] = 1.f - 0x1p-23f;
    CHECK(dot(a, b) == -0x1p-46f);
    CHECK(dot(a, b, Backend::scalar) == -0x1p-46f);
    a.fill(0x1p-24f);
    b.fill(1.f);
    check_half<Fp16>(a, b);
    a.fill(0x1p-133f);
    check_half<Bf16>(a, b);
    a[8] = std::numeric_limits<float>::infinity();
    CHECK(std::isinf(dot(a, b)));
    b[8] = 0;
    CHECK(std::isnan(dot(a, b)));
    CHECK(test::rejects([&] { dot(a, std::span{b}.first(15)); }));
    CHECK(!available(Kernel::fp32, Backend::avx_vnni));
    CHECK(test::rejects([&] { dot(a, b, Backend::avx_vnni); }));
    CHECK(test::rejects([&] { resolve_backend(static_cast<Kernel>(42)); }));
    CHECK(test::rejects([&] { resolve_backend(Kernel::fp16, static_cast<Backend>(42)); }));
}

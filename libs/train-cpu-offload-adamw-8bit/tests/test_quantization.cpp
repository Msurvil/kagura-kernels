#include "check.hpp"

#include <limits>

using namespace adamw8;

static void round_trip(std::size_t width, Mapping mapping) {
    const auto n = width * 3 + 31;
    Moments state(n, width, mapping);
    check(state.state_bytes() == 2 * n && state.blocks() == 4);
    std::vector<float> m(n), v(n), a(n), b(n);
    state.load(a, b);
    check(m == a && v == b);
    for (std::size_t i = 0; i < n; ++i) {
        const float factor = i < width ? 1e-19f : i < width * 2 ? 1e12f : 0.5f;
        m[i] = float(int((i * 191) % 997) - 498) * factor;
        v[i] = float((i * 379) % 991) * factor;
    }
    m[0] = 0;
    v[0] = 0;
    m[31] = -600.0f;
    m[62] = 600.0f;
    v[63] = 1001.0f;
    state.store(m, v);
    state.load(a, b);
    check(a[0] == 0 && b[0] == 0 && a[31] == -600 && a[62] == 600 && b[63] == 1001);
    for (std::size_t k = 0; k < state.blocks(); ++k) {
        const auto start = k * width, end = std::min(start + width, n);
        float max_m = 0, max_v = 0;
        for (auto i = start; i < end; ++i) {
            max_m = std::max(max_m, std::abs(m[i]));
            max_v = std::max(max_v, v[i]);
        }
        const auto s = state.scales(k);
        check(s.m == max_m && s.v == max_v);
        for (auto i = start; i < end; ++i) {
            const bool packed = k < 3 && i - start < (k == 2 ? 128u : 64u);
            const double lm = packed ? 90 : 127, lv = packed ? 180 : 255;
            const double err_m = mapping == Mapping::power ? 1.0 : 0.5;
            const double err_v = mapping == Mapping::power ? 2.0 : 0.5;
            check(std::abs(a[i] - m[i]) <= max_m * (err_m / lm + 2e-7));
            check(std::abs(b[i] - v[i]) <= max_v * (err_v / lv + 2e-7));
            check(b[i] >= 0 && b[i] <= max_v && std::abs(a[i]) <= max_m);
            if (std::abs(m[i]) == max_m) check(a[i] == m[i]);
            if (v[i] == max_v) check(b[i] == v[i]);
        }
    }
    state.store(a, b);
    state.load(m, v);
    check(m == a && v == b);
    std::fill(m.begin(), m.end(), 0);
    std::fill(v.begin(), v.end(), 0);
    state.store(m, v);
    state.load(a, b);
    check(a == m && b == v && state.scales(0).m == 0 && state.scales(0).v == 0);
}

int main() {
    for (const auto width : {256u, 2048u})
        for (auto map : {Mapping::linear, Mapping::power}) round_trip(width, map);

    // Exercise all 181 digits in every packed position, including the four
    // positions represented by the high bits of the other pairs.
    Moments state(256, 256, Mapping::linear);
    std::vector<float> m(256), v(256), a(256), b(256);
    m.back() = 90;
    v.back() = 180;
    for (int k = 0; k <= 180; ++k) {
        for (int i = 0; i < 64; ++i) {
            m[i] = float((k + i * 47) % 181 - 90);
            v[i] = float((k + i * 71) % 181);
        }
        state.store(m, v);
        state.load(a, b);
        for (int i = 0; i < 64; ++i) {
            check(std::abs(a[i] - m[i]) < 1e-5f);
            check(std::abs(b[i] - v[i]) < 2e-5f);
        }
    }
    const float tiny = std::numeric_limits<float>::denorm_min();
    std::fill(m.begin(), m.end(), -tiny);
    std::fill(v.begin(), v.end(), tiny);
    state.store(m, v);
    state.load(a, b);
    check(m == a && v == b);
}

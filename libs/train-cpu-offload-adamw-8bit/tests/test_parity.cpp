#include "check.hpp"

using namespace adamw8;

static void compare(std::size_t width, Mapping map, std::size_t tail) {
    const auto n = width * 6 + tail;
    Config c;
    c.adam = {0.003f, 0.91f, 0.987f, 2e-7f, 0.04f, 1.7f};
    c.block_size = width;
    c.mapping = map;
    c.backend = Backend::scalar;
    AdamW8 scalar(n, c);
    c.backend = Backend::automatic;
    AdamW8 serial(n, c);
    c.threads = 4;
    if (avx2_available()) c.backend = Backend::avx2;
    AdamW8 parallel(n, c);
    check(parallel.threads() == 4 && serial.threads() == 1);
    check(scalar.backend() == Backend::scalar);
    check(serial.backend() == (avx2_available() ? Backend::avx2 : Backend::scalar));
    std::vector<float> g(n), a(n), b(n), x(n), ma(n), va(n), mb(n), vb(n);
    for (std::size_t i = 0; i < n; ++i) a[i] = b[i] = x[i] = float(int(i % 73) - 37) / 31;
    for (unsigned t = 0; t < 25; ++t) {
        for (std::size_t i = 0; i < n; ++i) {
            const float u = float(int((i * 89 + t * 41) % 541) - 270) / 270.0f;
            g[i] = (i / width == 2 || t == 14) ? 0 : u * u * u;
        }
        scalar.step(a, g);
        serial.step(b, g);
        parallel.step(x, g);
        check(a == b && b == x);
        scalar.moments().load(ma, va);
        for (auto* other : {&serial, &parallel}) {
            other->moments().load(mb, vb);
            check(ma == mb && va == vb);
            for (std::size_t k = 0; k < scalar.moments().blocks(); ++k) {
                const auto p = scalar.moments().scales(k), q = other->moments().scales(k);
                check(p.m == q.m && p.v == q.v);
            }
        }
    }
}

int main() {
    for (const auto width : {256, 2048})
        for (const auto map : {Mapping::power, Mapping::linear, Mapping::dynamic})
            for (const auto tail : {13, 112}) compare(width, map, tail);
}

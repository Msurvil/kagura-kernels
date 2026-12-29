#include <iq2xxs/iq2xxs.hpp>
#include <iq2xxs/tables.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<unsigned> allocations{0};
}

// Count global C++ allocations, including over-aligned containers.
void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t a) {
    ++allocations;
    const auto align = static_cast<std::size_t>(a);
#ifdef _MSC_VER
    void* p = _aligned_malloc(n ? n : 1, align);
#else
    void* p = std::aligned_alloc(align, n ? (n + align - 1) / align * align : align);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

namespace {
using namespace iq2xxs;
using std::size_t;
using std::vector;
constexpr Backend scalar = Backend::scalar;
constexpr Backend backends[] = {scalar, Backend::avx2, Backend::avx_vnni};

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); \
} } while (false)

void fill_weights(std::span<BlockIQ2XXS> w, unsigned seed) {
    std::mt19937 rng(seed);
    for (auto& b : w) {
        b.d = static_cast<std::uint16_t>(0x0a00 + rng() % 1536);
        for (auto& q : b.qs) q = static_cast<std::uint16_t>(rng());
    }
}

void fill_input(std::span<float> x) {
    std::mt19937 rng(413);
    for (float& value : x) value = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000;
}

void compare(std::span<const float> expected, std::span<const float> actual,
             bool requantized = false) {
    CHECK(expected.size() == actual.size());
    double dot = 0, aa = 0, bb = 0, err = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double a = expected[i], b = actual[i];
        CHECK(std::isfinite(a) && std::isfinite(b));
        aa += a * a;
        bb += b * b;
        dot += a * b;
        err += (a - b) * (a - b);
        if (!requantized) CHECK(std::abs(a - b) < 5e-5 * (1 + std::abs(a)));
    }
    const double cosine = dot / std::sqrt(aa * bb);
    std::printf("cosine %.10f relative L2 %.8g\n", cosine, std::sqrt(err / aa));
    CHECK(cosine >= 0.9999 && err <= aa * 0.0002);
}

void layout() {
    static_assert(std::is_trivially_copyable_v<BlockIQ2XXS>);
    static_assert(std::is_standard_layout_v<BlockIQ2XXS>);
    CHECK(sizeof(BlockIQ2XXS) == 66 && offsetof(BlockIQ2XXS, qs) == 2);
    CHECK(sizeof(BlockQ8K) == 260 && offsetof(BlockQ8K, qs) == 4);
    CHECK(std::size(grid) == 256 && signs.size() == 128);
}

void tables() {
    std::uint64_t checksum = 14695981039346656037ULL;
    std::uint64_t last = 0;
    for (const auto g : grid) {
        CHECK(g > last);
        last = g;
        for (unsigned shift = 0; shift < 64; shift += 8) {
            const auto v = (g >> shift) & 255;
            CHECK(v == 8 || v == 25 || v == 43);
            checksum = (checksum ^ v) * 1099511628211ULL;
        }
    }
    CHECK(checksum == 0xbb4ee025b5ac6e8eULL);
    for (unsigned i = 0; i < signs.size(); ++i) {
        CHECK((signs[i] & 127) == i && std::popcount(signs[i]) % 2 == 0);
        for (unsigned bit = 0; bit < 8; ++bit) {
            CHECK(detail::sign_vectors.lanes[i][bit] == (signs[i] & (1u << bit) ? -1 : 1));
        }
    }
}

void format() {
    // Known wire bytes: magnitude IDs 1,2,3,0 and sign IDs 1,2,4,8.
    BlockIQ2XXS w{};
    w.d = 0x3c00;
    w.qs[28] = 0x0201;
    w.qs[29] = 0x0003;
    constexpr unsigned meta = 1 | (2 << 7) | (4 << 14) | (8 << 21) | (15u << 28);
    w.qs[30] = meta & 65535;
    w.qs[31] = meta >> 16;
    BlockQ8K x{};
    x.d = 2;
    x.qs[224] = 1;  // -43
    x.qs[231] = 2;  // -8 (parity)
    x.qs[232] = 3;  // +25
    x.qs[233] = 4;  // -25
    x.qs[241] = 5;  // +43
    x.qs[251] = 6;  // -8
    constexpr float expected = (-43 - 16 + 75 - 100 + 215 - 48) * 15.5f * 0.25f * 2;
    for (auto b : backends) if (available(b)) {
        float out = 0;
        for (auto [bits, value] : {std::pair{0x3c00, 1.0f}, {0, 0.0f}, {1, 0x1p-24f},
                                  {0x0400, 0x1p-14f}, {0xc000, -2.0f}, {0x7bff, 65504.0f}}) {
            w.d = static_cast<std::uint16_t>(bits);
            CHECK(matmul_2row_q8k(&w, &x, 1, 1, 256, &out, b));
            CHECK(out == expected * value);
        }
    }
}

void quantize() {
    constexpr size_t m = 8, k = 1024;
    vector<float> x(m * k);
    fill_input(x);
    std::fill_n(x.begin(), 256, 0.0f);
    for (int j = 0; j < 256; ++j) x[256 + j] = static_cast<float>(j - 128) * 0.5f;
    x[256] = 127;
    x[257] = -127;
    x[512] = std::numeric_limits<float>::max();
    std::fill_n(x.begin() + 768, 256, 1e-38f);
    vector<BlockQ8K> ref(m * k / 256), result(ref.size());
    CHECK(quantize_activations_q8k(x.data(), ref.data(), m, k, scalar));
    CHECK(ref[0].d == 0 && ref[1].d == 1 && ref[1].qs[0] == 127 && ref[1].qs[1] == -127);
    CHECK(ref[1].qs[129] == 0 && ref[1].qs[131] == 2 && ref[2].qs[0] == 127);
    for (auto b : backends) if (available(b)) {
        CHECK(quantize_activations_q8k(x.data(), result.data(), m, k, b));
        CHECK(std::memcmp(ref.data(), result.data(), result.size() * sizeof(BlockQ8K)) == 0);
        for (const auto& block : result) for (int code : block.qs) CHECK(code >= -127);
    }
}

void dispatch() {
    CHECK(available(scalar) && available(Backend::automatic) && available(best_backend()));
    CHECK(best_backend() == (available(Backend::avx_vnni) ? Backend::avx_vnni :
                            available(Backend::avx2) ? Backend::avx2 : scalar));
    BlockIQ2XXS w{};
    BlockQ8K q{};
    for (auto b : backends) {
        float y = -7;
        CHECK(matmul_2row_q8k(&w, &q, 1, 1, 256, &y, b) == available(b));
        CHECK(y == (available(b) ? 0 : -7));
        std::printf("backend %d %s\n", int(b), available(b) ? "enabled" : "unsupported");
    }
}

void invalid() {
    BlockIQ2XXS w{};
    BlockQ8K q{};
    float y = 1;
    CHECK(!quantize_activations_q8k(nullptr, &q, 1, 256));
    CHECK(!quantize_activations_q8k(&y, &q, 0, 256));
    CHECK(!matmul_2row_q8k(nullptr, &q, 1, 1, 256, &y));
    CHECK(!matmul_2row_q8k(&w, &q, 9, 1, 256, &y));
    CHECK(!matmul_2row_q8k(&w, &q, 1, 0, 256, &y));
    CHECK(!matmul_2row_q8k(&w, &q, 1, 1, 257, &y));
    CHECK(!matmul_2row_q8k(&w, &q, 1, 2, 256, &y, scalar, 1));
    CHECK(!matmul_2row_q8k(&w, &q, 1, ~size_t{0}, 256, &y));
    CHECK(!swiglu_q8k(&w, nullptr, &q, 1, 1, 256, &y));
    CHECK(!fused_expert_2row({256, 256, &w, &w}, &y, 1, &y, {}));
    CHECK(y == 1);
}

void matrix(size_t m) {
    constexpr size_t n = 13, k = 5120, pitch = n + 3;
    vector<BlockIQ2XXS> w(n * k / 256);
    vector<float> x(m * k), ref(m * n), result(m * n);
    vector<BlockQ8K> q(m * k / 256);
    fill_weights(w, 987);
    fill_input(x);
    CHECK(quantize_activations_q8k(x.data(), q.data(), m, k, scalar));
    const auto saved = q;
    CHECK(matmul_2row_q8k(w.data(), q.data(), m, n, k, ref.data(), scalar));
    for (auto b : backends) if (available(b)) {
        CHECK(matmul_2row_q8k(w.data(), q.data(), m, n, k, result.data(), b));
        compare(ref, result);
        CHECK(matmul_1row_q8k(w.data(), q.data(), m, n, k, result.data(), b));
        compare(ref, result);
        if (m == 5) {
            std::fill(result.begin(), result.end(), 0);
            CHECK(matmul_2row_m5_q8k(w.data(), q.data(), n, k, result.data(), b));
            compare(ref, result);
        }
        vector<float> padded(m * pitch, -100);
        CHECK(matmul_2row_q8k(w.data(), q.data(), m, n, k, padded.data(), b, pitch));
        for (size_t t = 0; t < m; ++t) {
            CHECK(std::equal(result.begin() + t * n, result.begin() + (t + 1) * n,
                             padded.begin() + t * pitch));
            for (size_t j = n; j < pitch; ++j) CHECK(padded[t * pitch + j] == -100);
        }
    }
    CHECK(std::memcmp(q.data(), saved.data(), q.size() * sizeof(BlockQ8K)) == 0);
}

struct Fixture {
    size_t m, h, i;
    vector<BlockIQ2XXS> w13, w2;
    vector<float> x, y, inter;
    vector<BlockQ8K> qx, qi;
    Fixture(size_t tokens, size_t hidden, size_t inner) :
        m(tokens), h(hidden), i(inner), w13(2*i*h/256), w2(h*i/256),
        x(m*h), y(m*h), inter(m*i), qx(m*h/256), qi(m*i/256) {
        fill_weights(w13, 41);
        fill_weights(w2, 42);
        fill_input(x);
    }
    ExpertView view() const { return {h, i, w13.data(), w2.data()}; }
    Workspace workspace() { return {qx, qi, inter}; }
};

void expert_view() {
    static_assert(std::is_trivially_copyable_v<ExpertView>);
    Fixture f(5, 512, 256);
    const auto view = f.view();
    CHECK(view.w13 == f.w13.data() && view.w2 == f.w2.data());
    auto ws = f.workspace();
    ws.qinter = ws.qinter.first(ws.qinter.size() - 1);
    CHECK(!fused_expert_2row(view, f.x.data(), f.m, f.y.data(), ws));
    CHECK(fused_expert_2row(view, f.x.data(), f.m, f.y.data(), f.workspace()));
    vector<float> projections(2*f.i*f.m), ref(f.m*f.h);
    CHECK(matmul_1row_q8k(view.w13, f.qx.data(), f.m, 2*f.i, f.h, projections.data()));
    for (size_t t = 0; t < f.m; ++t) {
        const auto* p = projections.data() + t * 2 * f.i;
        for (size_t j = 0; j < f.i; ++j) {
            CHECK(f.inter[t*f.i+j] == (p[j] / (1.0f + std::exp(-p[j]))) * p[j+f.i]);
        }
    }
    CHECK(matmul_1row_q8k(view.w2, f.qi.data(), f.m, f.h, f.i, ref.data()));
    compare(ref, f.y);
    std::fill(f.w2.begin(), f.w2.end(), BlockIQ2XXS{});
    CHECK(fused_expert_2row(view, f.x.data(), f.m, f.y.data(), f.workspace()));
    CHECK(std::all_of(f.y.begin(), f.y.end(), [](float v) { return v == 0; }));
}

void fused(size_t m) {
    Fixture f(m, 5120, 2304);
    CHECK(fused_expert_2row(f.view(), f.x.data(), f.m, f.y.data(), f.workspace(), scalar));
    const auto ref = f.y, intermediate = f.inter;
    CHECK(std::any_of(ref.begin(), ref.end(), [](float x) { return std::abs(x) > 1e-4f; }));
    for (auto b : backends) if (b != scalar && available(b)) {
        CHECK(fused_expert_2row(f.view(), f.x.data(), f.m, f.y.data(), f.workspace(), b));
        compare(intermediate, f.inter);
        compare(ref, f.y, true);
    }
}

void audit() {
    Fixture f(5, 512, 256);
    const auto count = allocations.load();
    for (auto b : backends) if (available(b)) {
        CHECK(fused_expert_2row(f.view(), f.x.data(), f.m, f.y.data(), f.workspace(), b));
        CHECK(matmul_2row_m5_q8k(f.w2.data(), f.qi.data(), f.h, f.i, f.y.data(), b));
        CHECK(matmul_1row_q8k(f.w2.data(), f.qi.data(), f.m, f.h, f.i, f.y.data(), b));
    }
    CHECK(allocations.load() == count);
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view test = argv[1];
    if (test == "layout") layout();
    else if (test == "tables") tables();
    else if (test == "format") format();
    else if (test == "quantize") quantize();
    else if (test == "dispatch") dispatch();
    else if (test == "invalid") invalid();
    else if (test.size() == 2 && test[0] == 'm' && test[1] >= '1' && test[1] <= '8')
        matrix(static_cast<size_t>(test[1] - '0'));
    else if (test == "expert_view") expert_view();
    else if (test == "fused_5120_2304") { fused(1); fused(5); }
    else if (test == "allocations") audit();
    else return 2;
}

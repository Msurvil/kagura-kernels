// SPDX-License-Identifier: MIT
#include "../support/fixture.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string_view>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    if (!bytes) bytes = 1;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(bytes);
    } else {
#if defined(_WIN32)
        p = _aligned_malloc(bytes, alignment);
#else
        if (posix_memalign(&p, alignment, bytes) != 0) p = nullptr;
#endif
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void aligned_free(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }

namespace {
using namespace fixture;
#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); std::abort(); \
} } while (false)

void format() {
    CHECK(sizeof(BlockMXFP4) == 17);
    CHECK(offsetof(BlockMXFP4, qs) == 1);
    constexpr float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    for (int i = 0; i < 16; ++i)
        CHECK(e2m1_x2[i] == (i < 8 ? 2 : -2) * mag[i % 8]);
    CHECK(e8m0_scale(0) == 0x1p-127f);
    CHECK(e8m0_scale(1) == std::numeric_limits<float>::min());
    CHECK(e8m0_scale(127) == 1.0f);
    CHECK(e8m0_scale(254) == 0x1p127f);
    CHECK(std::isnan(e8m0_scale(255)));
    for (int e = 0; e < 255; ++e)
        CHECK(e8m0_scale(static_cast<std::uint8_t>(e)) == std::ldexp(1.0f, e - 127));
}

void packing() {
    BlockMXFP4 block{127, {}};
    for (int j = 0; j < 16; ++j)
        block.qs[j] = static_cast<std::uint8_t>(j | ((15 - j) << 4));
    const MatrixView w{{&block, 1}, 1, 32, 1};
    std::array<float, 32> x{};
    float result;
    std::vector<std::byte> scratch(gemv_scratch_bytes(32, 1));
    for (auto backend : backends) {
        if (!supported(backend)) continue;
        auto run = [&] {
            CHECK(gemv(w, 1, {x, 32}, {{&result, 1}, 1}, scratch, backend) == Status::ok);
            return result;
        };
        block.e8m0 = 127;
        for (int j = 0; j < 32; ++j) {
            x.fill(0);
            x[j] = 127;
            const int code = j < 16 ? j : 31 - j;
            CHECK(run() == 63.5f * e2m1_x2[code]);
        }
        x.fill(0);
        CHECK(run() == 0);
        x[2] = 127;
        block.e8m0 = 0;
        CHECK(run() == 127 * 0x1p-127f);
        block.e8m0 = 255;
        CHECK(std::isnan(run()));
    }
    // Keep the decoded weight finite at the highest valid exponent.
    block = {254, {1}};
    x.fill(0);
    x[0] = 1.0f;
    for (auto backend : backends) {
        if (!supported(backend)) continue;
        CHECK(gemv(w, 1, {x, 32}, {{&result, 1}, 1}, scratch, backend) == Status::ok);
        CHECK(std::abs(result / 0x1p126f - 1.0f) < 1e-6f);
    }
}

void validation() {
    CHECK(!MatrixView{}.valid());
    CHECK(!Mxfp4ExpertView{}.valid());
    Random rng{731};
    Expert weights(64, 32, rng, 2);
    auto e = weights.view();
    CHECK(e.valid());
    auto bad = e;
    bad.down.cols = 64;
    CHECK(!bad.valid());
    bad = e;
    bad.gate.stride_blocks = 1;
    CHECK(!bad.valid());
    bad = e;
    bad.up.blocks = bad.up.blocks.first((e.I - 1) * bad.up.stride_blocks + 1);
    CHECK(!bad.valid());
    bad = e;
    bad.I = 0;
    CHECK(!bad.valid());
    bad = e;
    bad.down.stride_blocks = SIZE_MAX;
    CHECK(!bad.valid());
    CHECK(!scratch_bytes(0, 32, 1));
    CHECK(!scratch_bytes(32, 33, 1));
    CHECK(!scratch_bytes(32, 32, 0));
    CHECK(!scratch_bytes(32, 32, 9));
    CHECK(!scratch_bytes(32, SIZE_MAX - 31, 8));
    CHECK(!gemv_scratch_bytes(SIZE_MAX - 31, 8));
    std::array<float, 128> x{}, y{};
    y.fill(-21.0f);
    std::vector<std::byte> scratch(scratch_bytes(64, 32, 2));
    const InputView in{x, 64};
    const OutputView out{y, 64};
    CHECK(forward(bad, 2, in, out, scratch) == Status::invalid_argument);
    CHECK(forward(e, 0, in, out, scratch) == Status::invalid_argument);
    CHECK(forward(e, 9, in, out, scratch) == Status::invalid_argument);
    CHECK(forward(e, 2, {x, 63}, out, scratch) == Status::invalid_argument);
    CHECK(forward(e, 2, in, {y, 65}, scratch) == Status::invalid_argument);
    CHECK(forward(e, 2, in, out, std::span(scratch).first(scratch.size() - 1))
          == Status::insufficient_scratch);
    CHECK(gemv(e.gate, 2, {x, SIZE_MAX}, out, {}) == Status::invalid_argument);
    CHECK(gemv(e.down, 1, in, {y, 63}, {}) == Status::invalid_argument);
    CHECK(gemv(e.gate, 1, in, out, {}, Backend::AVX_VNNI) ==
          (supported(Backend::AVX_VNNI) ? Status::insufficient_scratch : Status::unsupported_backend));
    for (auto b : backends) {
        if (!supported(b))
            CHECK(forward(e, 2, in, out, scratch, b) == Status::unsupported_backend);
    }
    CHECK(std::all_of(y.begin(), y.end(), [](float f) { return f == -21.0f; }));
    CHECK(forward(e, 2, in, out, scratch) == Status::ok);
    CHECK(std::all_of(y.begin(), y.end(), [](float f) { return f == 0; }));
    CHECK(supported(best_backend()));
}

void dispatch() {
    // The second (down) projection needs a larger Q8 buffer than the first.
    Random rng{10277};
    Expert weights(64, 224, rng, 1);
    const auto e = weights.view();
    constexpr std::size_t M = 5;
    const auto x = rng.inputs(e.H * M);
    std::vector<float> automatic(x.size()), forced(x.size()), oracle(x.size());
    std::vector<std::byte> scratch(scratch_bytes(e.H, e.I, M));
    CHECK(forward(e, M, {x, e.H}, {automatic, e.H}, scratch) == Status::ok);
    CHECK(forward(e, M, {x, e.H}, {forced, e.H}, scratch, best_backend()) == Status::ok);
    CHECK(automatic == forced);
    CHECK(forward(e, M, {x, e.H}, {oracle, e.H}, scratch, Backend::Scalar) == Status::ok);
    CHECK(cosine(oracle, automatic) >= threshold(best_backend()));
}

void parity(bool full, bool large) {
    Random rng{42131};
    const std::size_t H = large ? 5120 : 160;
    const std::size_t I = large ? 2304 : 96;
    Expert weights(H, I, rng, large ? 0 : 2);
    const auto e = weights.view();
    auto w = e.gate;
    if (!large) --w.rows; // Also exercise a final single SIMD output row.
    const auto width = full ? H : w.rows;
    const auto sx = H + 3;
    const auto sy = width + 5;
    const auto data = rng.inputs(sx * max_tokens);
    std::vector<float> reference(max_tokens * sy);
    std::vector<float> actual(reference.size());
    for (std::size_t M = 1; M <= 8; ++M) {
        if (large && (M == 3 || M == 6 || M == 7)) continue;
        const auto bytes = full ? scratch_bytes(H, I, M) : gemv_scratch_bytes(H, M);
        std::vector<std::byte> storage(bytes + 2, std::byte{0x73});
        const auto scratch = std::span(storage).subspan(1, bytes);
        auto run = [&](Backend b, std::span<float> output) {
            const InputView x{data, sx};
            const OutputView y{output, sy};
            CHECK((full ? forward(e, M, x, y, scratch, b)
                        : gemv(w, M, x, y, scratch, b)) == Status::ok);
            CHECK(storage.front() == std::byte{0x73} && storage.back() == std::byte{0x73});
        };
        run(Backend::Scalar, reference);
        for (auto b : {Backend::AVX2, Backend::AVX_VNNI}) {
            if (!supported(b)) continue;
            std::fill(actual.begin(), actual.end(), -111.0f);
            run(b, actual);
            double worst = 1.0;
            for (std::size_t m = 0; m < M; ++m) {
                const auto ref = std::span(reference).subspan(m * sy, width);
                const auto out = std::span(actual).subspan(m * sy, width);
                const double score = cosine(ref, out);
                CHECK(score >= threshold(b));
                worst = std::min(worst, score);
                double error = 0, norm = 0;
                for (std::size_t j = 0; j < width; ++j) {
                    const double delta = ref[j] - out[j];
                    error += delta * delta;
                    norm += double(ref[j]) * ref[j];
                }
                CHECK(std::sqrt(error / norm) < (b == Backend::AVX2 ? 0.0001 : 0.04));
                for (auto j = width; j < sy; ++j) CHECK(actual[m * sy + j] == -111.0f);
            }
            std::printf("%s  M=%zu  minimum cosine %.9f\n", name(b), M, worst);
        }
    }
}

void identity() {
    // Identity matrices make each output equal to SiLU(x) * x.
    std::array<BlockMXFP4, 32> blocks{};
    std::array<float, 32> x{}, y{};
    for (int j = 0; j < 32; ++j) {
        blocks[j].e8m0 = 127;
        blocks[j].qs[j % 16] = j < 16 ? 0x02 : 0x20;
        x[j] = (j - 16) * 0.4f;
    }
    const MatrixView w{blocks, 32, 32, 1};
    const Mxfp4ExpertView e{32, 32, w, w, w};
    std::vector<std::byte> scratch(scratch_bytes(32, 32, 1));
    for (auto b : {Backend::Scalar, Backend::AVX2}) {
        if (!supported(b)) continue;
        CHECK(forward(e, 1, {x, 32}, {y, 32}, scratch, b) == Status::ok);
        for (int j = 0; j < 32; ++j) {
            const double expected = double(x[j]) * x[j] / (1 + std::exp(-double(x[j])));
            CHECK(std::abs(y[j] - expected) <= 1e-6 * (1 + expected));
        }
    }
}

void exact_dot() {
    // Each block has a known, exactly representable Q8 scale and signed values.
    Random rng{1409};
    std::array<BlockMXFP4, 6> blocks{};
    rng.fill(blocks, 64);
    for (auto& b : blocks) b.e8m0 = 127;
    std::array<float, 8 * 64> x{};
    std::array<float, 8 * 3> y{};
    for (std::size_t j = 0; j < x.size(); ++j) {
        const int q = j % 32 == 0 ? -127 : int(rng.next() % 255) - 127;
        x[j] = (j % 64 < 32 ? 0.5f : 2.0f) * q;
    }
    std::vector<std::byte> scratch(gemv_scratch_bytes(64));
    const MatrixView w{blocks, 3, 64, 2};
    CHECK(gemv(w, 8, {x, 64}, {y, 3}, scratch, Backend::AVX_VNNI) == Status::ok);
    for (int m = 0; m < 8; ++m) {
        for (int r = 0; r < 3; ++r) {
            float expected = 0;
            for (int k = 0; k < 64; ++k) {
                auto byte = blocks[r * 2 + k / 32].qs[k % 16];
                const auto code = k % 32 < 16 ? byte & 15 : byte >> 4;
                expected += 0.5f * e2m1_x2[code] * x[m * 64 + k];
            }
            CHECK(y[m * 3 + r] == expected);
        }
    }
}

void no_allocations() {
    Random rng{459};
    Expert weights(128, 96, rng);
    const auto e = weights.view();
    auto x = rng.inputs(e.H * 8);
    std::vector<float> y(x.size());
    std::vector<std::byte> scratch(scratch_bytes(e.H, e.I));
    for (auto b : {Backend::Auto, Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI}) {
        if (!supported(b)) continue;
        const auto before = allocations.load();
        for (std::size_t M = 1; M <= 8; ++M) {
            CHECK(gemv(e.gate, M, {x, e.H}, {y, e.I}, scratch, b) == Status::ok);
            CHECK(forward(e, M, {x, e.H}, {y, e.H}, scratch, b) == Status::ok);
        }
        CHECK(allocations.load() == before);
        std::printf("%s  operator new calls 0\n", name(b));
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view test = argv[1];
    if (test == "format") format();
    else if (test == "packing") packing();
    else if (test == "validation") validation();
    else if (test == "dispatch") dispatch();
    else if (test == "gemv") parity(false, false);
    else if (test == "expert") parity(true, false);
    else if (test == "identity") identity();
    else if (test == "large_gemv") parity(false, true);
    else if (test == "large_expert") parity(true, true);
    else if (test == "allocations") no_allocations();
    else if (test == "vnni_exact") {
        if (!mxfp4::supported(mxfp4::Backend::AVX_VNNI)) return 77;
        exact_dot();
    } else return 2;
}

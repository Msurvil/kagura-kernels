// SPDX-License-Identifier: MIT
#include "avx_bf16_gemm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace avx_bf16;
using std::size_t;
using bf16 = std::uint16_t;

#define CHECK(test) do { if (!(test)) { \
    std::fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #test); \
    std::exit(1); \
} } while (false)

struct Shape { size_t m, n, k; };

// Vary mantissa and exponent to make rounding and reduction order observable.
struct Samples {
    std::uint32_t state = 777;
    bf16 operator()() {
        state = state * 1664525u + 1013904223u;
        return static_cast<bf16>(((state >> 16) & 0x807fu) | ((118u + (state >> 28)) << 7));
    }
};

struct Workspace {
    size_t bytes = gemm_bf16_scratch_bytes();
    std::vector<std::byte> storage = std::vector<std::byte>(bytes + 2, std::byte{0x5a});
    void* ptr() { return storage.data() + 1; } // Deliberately misaligned.
    void verify() const {
        CHECK(storage.front() == std::byte{0x5a} && storage.back() == std::byte{0x5a});
    }
};

void compare(Shape shape, bool ta, bool tb, size_t padding,
             float alpha, float beta, Backend backend, Workspace& scratch) {
    const auto [m, n, k] = shape;
    const size_t lda = (ta ? m : k) + padding;
    const size_t ldb = (tb ? k : n) + 2 * padding;
    const size_t ldc = n + 3 * padding;
    Samples sample;
    std::vector<bf16> a((ta ? k : m) * lda), b((tb ? n : k) * ldb);
    for (auto& x : a) x = sample();
    for (auto& x : b) x = sample();

    constexpr float guard = -123456.0f;
    std::vector<float> ref(m * ldc, guard);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j)
            ref[i * ldc + j] = beta == 0 ? std::numeric_limits<float>::quiet_NaN()
                                          : static_cast<float>(sample()) / 137.0f;
    }
    auto got = ref;
    CHECK(gemm_bf16(m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, ref.data(), ldc,
                    nullptr, 0, ta, tb, Backend::Scalar) == Status::Success);
    CHECK(gemm_bf16(m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, got.data(), ldc,
                    scratch.ptr(), scratch.bytes, ta, tb, backend) == Status::Success);
    scratch.verify();
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < ldc; ++j) {
            const float want = ref[i * ldc + j], have = got[i * ldc + j];
            if (std::bit_cast<std::uint32_t>(want) != std::bit_cast<std::uint32_t>(have)) {
                std::fprintf(stderr, "%zux%zux%zu trans=%d,%d alpha=%g beta=%g at (%zu,%zu)"
                                     " scalar=%a actual=%a\n",
                             m, n, k, ta, tb, alpha, beta, i, j, want, have);
                std::exit(1);
            }
            if (j >= n) CHECK(have == guard);
            else CHECK(have == have); // Initial NaNs must not survive beta=0.
        }
    }
}

void parity() {
    Workspace scratch;
    constexpr Shape shapes[] = {{1,1,1}, {5,15,7}, {6,16,32}, {13,33,65}, {128,256,512}};
    for (Shape shape : shapes)
        for (bool ta : {false, true})
            for (bool tb : {false, true})
                for (float alpha : {0.0f, 1.0f, 0.5f})
                    for (float beta : {0.0f, 1.0f, 0.5f})
                        compare(shape, ta, tb, 3, alpha, beta, Backend::AVX2, scratch);
}

void boundaries() {
    Workspace scratch;
    constexpr Shape shapes[] = {{7,17,577}, {6,16,288}, {145,259,291}, {144,128,289}};
    for (Shape shape : shapes)
        for (bool ta : {false, true})
            for (bool tb : {false, true})
                for (float beta : {0.0f, -0.3f})
                    compare(shape, ta, tb, 0, -1.7f, beta, Backend::Auto, scratch);
}

void api() {
    Workspace scratch;
    // A = [[1,2,3],[-1,0,0.5]], B = [[4,1],[2,-1],[0,3]].
    constexpr bf16 a[] = {0x3f80,0x4000,0x4040,0xbf80,0,0x3f00};
    constexpr bf16 at[] = {0x3f80,0xbf80,0x4000,0,0x4040,0x3f00};
    constexpr bf16 b[] = {0x4080,0x3f80,0x4000,0xbf80,0,0x4040};
    constexpr bf16 bt[] = {0x4080,0x4000,0,0x3f80,0xbf80,0x4040};
    constexpr std::array<float, 4> initial{1,2,3,4};
    constexpr std::array<float, 4> expected{4.5f,5.0f,-0.5f,2.25f};
    for (auto backend : {Backend::Scalar, Backend::Auto, Backend::AVX2}) {
        for (bool ta : {false, true}) {
            for (bool tb : {false, true}) {
                auto output = initial;
                auto status = gemm_bf16(2, 2, 3, 0.5f, ta ? at : a, ta ? 2 : 3,
                                        tb ? bt : b, tb ? 3 : 2, 0.5f, output.data(), 2,
                                        scratch.ptr(), scratch.bytes, ta, tb, backend);
                if (backend == Backend::AVX2 && !avx2_available()) {
                    CHECK(status == Status::UnsupportedBackend && output == initial);
                } else {
                    CHECK(status == Status::Success && output == expected);
                }
            }
        }
    }

    auto c = initial;
    auto run = [&](size_t lda, size_t ldb, size_t ldc, void* ptr, size_t bytes) {
        return gemm_bf16(2, 2, 3, 1, a, lda, b, ldb, 0, c.data(), ldc, ptr, bytes);
    };
    CHECK(run(2, 2, 2, nullptr, 0) == Status::InvalidArgument);
    CHECK(run(3, 1, 2, nullptr, 0) == Status::InvalidArgument);
    CHECK(run(3, 2, 1, nullptr, 0) == Status::InvalidArgument);
    CHECK(run(3, 2, std::numeric_limits<size_t>::max(), nullptr, 0) == Status::InvalidArgument);
    CHECK(gemm_bf16(2, 2, 3, 1, nullptr, 3, b, 2, 1, c.data(), 2, nullptr, 0)
          == Status::InvalidArgument);
    if (avx2_available()) {
        CHECK(run(3, 2, 2, scratch.ptr(), scratch.bytes - 1) == Status::InsufficientScratch);
        CHECK(run(3, 2, 2, nullptr, scratch.bytes) == Status::InsufficientScratch);
    }
    CHECK(c == initial);
    CHECK(gemm_bf16(0, 2, 3, 1, nullptr, 0, nullptr, 0, 1, nullptr, 0, nullptr, 0)
          == Status::Success);
    CHECK(gemm_bf16(2, 0, 3, 1, nullptr, 0, nullptr, 0, 1, nullptr, 0, nullptr, 0)
          == Status::Success);
    CHECK(gemm_bf16(2, 2, 0, 1, nullptr, 0, nullptr, 0, -2, c.data(), 2, nullptr, 0)
          == Status::Success);
    for (size_t i = 0; i < c.size(); ++i) CHECK(c[i] == -2 * initial[i]);
    c.fill(std::numeric_limits<float>::quiet_NaN());
    CHECK(gemm_bf16(2, 2, 3, 0, nullptr, 0, nullptr, 0, 0, c.data(), 2, nullptr, 0)
          == Status::Success);
    for (float x : c) CHECK(x == 0);
    scratch.verify();
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view test = argv[1];
    if (test == "parity") {
        if (!avx_bf16::avx2_available()) return 77;
        parity();
    } else if (test == "boundaries") boundaries();
    else if (test == "api") api();
    else return 1;
    return 0;
}

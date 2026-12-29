// SPDX-License-Identifier: MIT
#include "../support/fixtures.hpp"
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};
void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void* allocate_aligned(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto n = static_cast<std::size_t>(align);
#ifdef _MSC_VER
    auto p = _aligned_malloc(bytes ? bytes : 1, n);
#else
    auto p = std::aligned_alloc(n, bytes ? (bytes+n-1)/n*n : n);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void free_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace
void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n,a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n,a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

namespace {
using namespace iq1s;
using namespace fixtures;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #cond); std::abort(); } } while (false)
constexpr Backend backends[] = {Backend::scalar, Backend::avx2, Backend::avx_vnni};

void format_test() {
    static_assert(sizeof(BlockIQ1S) == 50 && sizeof(Q8_K) == 292);
    static_assert(fp16_to_float(1) == 0x1p-24f && fp16_to_float(0xbc00) == -1.0f);
    CHECK(std::isinf(fp16_to_float(0x7c00)) && std::isnan(fp16_to_float(0x7e01)));
    CHECK(std::signbit(fp16_to_float(0x8000)));
    CHECK(reinterpret_cast<std::uintptr_t>(pairs) % 64 == 0);
    // FNV-1a over the original 16,384 signed bytes of the standard grid.
    std::uint64_t hash = 14695981039346656037ull;
    for (auto code : pairs) {
        for (int k = 0; k < 8; ++k, code >>= 4) {
            CHECK((code & 15) <= 2);
            hash ^= static_cast<std::uint8_t>((code & 15) - 1);
            hash *= 1099511628211ull;
        }
    }
    CHECK(hash == 0x6703ed863501ae2eull);
    BlockIQ1S w{};
    w.d = 0x3c00;
    w.qh[0] = 0xf000 | (4 << 3) | (7 << 9);
    w.qs[3] = 255;
    std::array<float,256> d{};
    dequantize(w, d);
    CHECK(d[0] == -16.875f && d[8] == -1.875f && d[9] == 13.125f);
    CHECK(d[10] == -16.875f && d[31] == 13.125f && d[32] == -0.875f);
}

void quantize_test() {
    std::array<float,257> input{};
    std::array<Q8_K,2> q{};
    CHECK(!quantize(input,std::span(q).first(1)));
    CHECK(quantize(input,q));
    CHECK(q[0].d == 0 && q[1].d == 0);
    input[0] = 127;
    input[15] = 6;
    input[16] = -127;
    input[255] = -35;
    input[256] = -254;
    CHECK(quantize(input,q));
    CHECK(q[0].d == -1 && q[1].d == 2);
    CHECK(q[0].bsums[0] == -133 && q[0].bsums[1] == 127 && q[0].bsums[15] == 35);
    CHECK(q[1].bsums[0] == -127 && q[1].bsums[15] == 0);
    for (int j = 1; j < 256; ++j) CHECK(q[1].qs[j] == 0);
    input[0] = std::numeric_limits<float>::infinity();
    CHECK(!quantize(input,q));
}

void exact(std::span<const float> a, std::span<const float> b) {
    CHECK(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}
double check_fp32(std::span<const float> ref, std::span<const float> result,
                  std::size_t width, std::size_t m) {
    double worst = 1;
    for (std::size_t t = 0; t < m; ++t) {
        const double score = cosine(ref.subspan(t*width,width),result.subspan(t*width,width));
        CHECK(score >= 0.9995);
        worst = std::min(worst,score);
    }
    return worst;
}

// FP32 reference uses the original activations, including at the Down boundary.
std::vector<float> dense(MatrixView w, std::span<const float> x, std::size_t m) {
    std::vector<float> result(m*w.rows);
    for (std::size_t r = 0; r < w.rows; ++r) {
        for (std::size_t k = 0; k < blocks_for(w.cols); ++k) {
            std::array<float,QK_K> d;
            dequantize(w.blocks[r*blocks_for(w.cols)+k],d);
            const auto size = std::min(QK_K,w.cols-k*QK_K);
            for (std::size_t t = 0; t < m; ++t) {
                const auto* v = x.data() + t*w.cols + k*QK_K;
                float sum = 0;
                for (std::size_t j = 0; j < size; ++j) sum += d[j]*v[j];
                result[t*w.rows+r] += sum;
            }
        }
    }
    return result;
}

void compare_kernels(MatrixView w, std::span<const Q8_K> x, std::size_t m,
                     std::span<const float> ref, Executor& executor) {
    std::vector<float> expected(m*w.rows), got(m*w.rows);
    CHECK(gemv_1row(w,x,m,expected,Backend::scalar));
    if (!ref.empty()) check_fp32(ref,expected,w.rows,m);
    for (auto b : backends) {
        if (!supported(b)) continue;
        for (auto fn : {gemv_1row,gemv_2row}) {
            std::fill(got.begin(), got.end(), std::numeric_limits<float>::quiet_NaN());
            CHECK(fn(w,x,m,got,b,&executor));
            exact(expected,got);
        }
    }
}

void gemv_test() {
    Random rng{314};
    Executor executor(3);
    for (std::size_t cols : {1u,255u,256u,257u,769u,5120u}) {
        const std::size_t rows = 53;
        const auto n = blocks_for(cols);
        std::vector<BlockIQ1S> blocks(rows*n);
        rng.fill(blocks);
        MatrixView w{blocks,rows,cols};
        Buffers buf(cols,rows,8,rng);
        for (std::size_t t = 0; t < 8; ++t)
            CHECK(quantize(std::span(buf.input).subspan(t*cols,cols),std::span(buf.q).subspan(t*n,n)));
        auto ref = dense(w,buf.input,8);
        for (std::size_t m = 1; m <= 8; ++m)
            compare_kernels(w,buf.q,m,ref,executor);
    }
}

void corrections_test() {
    Executor executor(2);
    BlockIQ1S w[3]{};
    Q8_K x[8]{};
    for (int r = 0; r < 3; ++r) {
        w[r].d = 0x3c00;
        for (int s = 0; s < 8; ++s) {
            const int h = (r == 0 ? 0 : 4095) | ((r == 2 ? 7 : s) << 12);
            w[r].qh[s] = static_cast<std::uint16_t>(h | (((s+r)&1) << 15));
            for (int j = 0; j < 4; ++j) w[r].qs[4*s+j] = r == 0 ? 0 : 255;
        }
    }
    for (int t = 0; t < 8; ++t) {
        x[t].d = 1.0f;
        for (int j = 0; j < 256; ++j) {
            const auto v = static_cast<std::int8_t>(t < 2 ? (t ? 127 : -128) :
                                                    ((j/16 + t)%3 ? -97 : 123));
            x[t].qs[j] = v;
            x[t].bsums[j/16] += v;
        }
    }
    for (std::size_t m = 1; m <= 8; ++m) compare_kernels({w,3,256},x,m,{},executor);
    float out[24];
    CHECK(gemv_2row({w,3,256},x,8,out));
    CHECK(out[2] == -128.0f*15*256 && out[5] == 127.0f*15*256);
}

void expert_test(std::size_t h, std::size_t i) {
    Random rng{5678};
    Expert weights(h,i,rng);
    const auto expert = weights.view();
    Executor pool(3);
    Buffers buf(h,i,8,rng);
    auto projected = dense(expert.w13,buf.input,8);
    std::vector<float> hidden(8*i);
    for (std::size_t k = 0; k < 8*i; ++k) {
        const auto g = projected[2*k];
        hidden[k] = (g/(1.0f+std::exp(-g))) * projected[2*k+1];
    }
    auto ref = dense(expert.w2,hidden,8);
    for (std::size_t m : {1u,2u,4u,5u,8u}) {
        CHECK(forward(expert,buf.input,m,buf.scratch(),buf.output,Rows::one,Backend::scalar));
        auto expected = buf.output;
        auto mid = buf.hidden;
        const auto up_cos = check_fp32(hidden,mid,i,m);
        const auto down_cos = check_fp32(ref,expected,h,m);
        std::printf("H=%zu I=%zu M=%zu min cosine hidden %.9f output %.9f\n",h,i,m,up_cos,down_cos);
        for (auto b : backends) {
            if (!supported(b)) continue;
            for (auto mode : {Rows::one,Rows::two}) {
                std::fill(buf.output.begin(),buf.output.end(),-55.0f);
                std::fill(buf.hidden.begin(),buf.hidden.end(),-55.0f);
                CHECK(forward(expert,buf.input,m,buf.scratch(),buf.output,mode,b,&pool));
                exact(std::span(expected).first(m*h),std::span(buf.output).first(m*h));
                exact(std::span(mid).first(m*i),std::span(buf.hidden).first(m*i));
                CHECK(m == 8 || (buf.output[m*h] == -55.0f && buf.hidden[m*i] == -55.0f));
            }
        }
    }
}

void allocation_test() {
    Random rng{97};
    Executor pool(4);
    Expert expert(513,225,rng);
    Buffers buf(513,225,8,rng);
    const auto before = allocations.load();
    for (auto backend : backends) {
        if (!supported(backend)) continue;
        for (std::size_t m = 1; m <= 8; ++m) {
            for (auto rows : {Rows::one,Rows::two}) {
                CHECK(forward(expert.view(),buf.input,m,buf.scratch(),buf.output,rows,backend,&pool));
                CHECK(forward(expert.view(),buf.input,m,buf.scratch(),buf.output,rows,backend));
            }
            CHECK(gemv_1row(expert.view().w2,buf.q,m,buf.output,backend,&pool));
            CHECK(gemv_2row(expert.view().w2,buf.q,m,buf.output,backend,&pool));
        }
    }
    CHECK(allocations.load() == before);
}

void dispatch_test() {
    Random rng{4};
    Expert e(5,3,rng);
    Buffers buf(5,3,1,rng);
    Executor pool(1);
    CHECK(pool.num_threads() == 1 && supported(best_backend()));
    auto w = e.view().w2;
    CHECK(!gemv_2row(w,buf.q,0,buf.output));
    CHECK(!gemv_1row(w,buf.q,9,buf.output));
    CHECK(!gemv_1row(w,{},1,buf.output));
    CHECK(!gemv_2row(w,buf.q,1,{}));
    CHECK(!gemv_2row({{},1,1},buf.q,1,buf.output));
    CHECK(!forward(e.view(),buf.input,1,{},buf.output));
    CHECK(!forward({w,w},buf.input,1,buf.scratch(),buf.output));
    CHECK(!forward(e.view(),buf.input,0,buf.scratch(),buf.output));
    CHECK(forward(e.view(),buf.input,1,buf.scratch(),buf.output,Rows::two,Backend::automatic,&pool));
    for (auto b : backends)
        CHECK(gemv_2row(w,buf.q,1,buf.output,b) == supported(b));
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view test = argv[1];
    std::printf("Best backend %s\n",iq1s::name(iq1s::best_backend()));
    if (test == "format") format_test();
    else if (test == "quantize") quantize_test();
    else if (test == "gemv") gemv_test();
    else if (test == "corrections") corrections_test();
    else if (test == "expert") expert_test(257,513);
    else if (test == "large") expert_test(5120,2304);
    else if (test == "allocation") allocation_test();
    else if (test == "dispatch") dispatch_test();
    else return 1;
}

// SPDX-License-Identifier: MIT
#include <smocc/ptxas.hpp>

#include <cstdlib>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}

void* aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (void* p = _aligned_malloc(bytes ? bytes : 1, a)) return p;
#else
    void* p{};
    if (posix_memalign(&p, a, bytes ? bytes : 1) == 0) return p;
#endif
    throw std::bad_alloc{};
}

void release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

int main() {
    using namespace smocc;
    constexpr std::string_view log =
        "ptxas info : Compiling entry function 'allocation_audit' for 'sm_120'\n"
        "ptxas info : Function properties for allocation_audit\n"
        " 8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads\n"
        "ptxas info : Used 48 registers, used 2 barriers, 256 bytes smem\n";
    const auto before = allocations;
    for (unsigned i = 0; i < 10000; ++i) {
        PtxasParser parser(log);
        Entry e;
        if (parser.next(e) != ParseCode::entry || !e.arch) return 1;
        e.kernel.block_threads = i % 512 + 1;
        e.kernel.read_bytes = 4096;
        e.kernel.flops = i;
        e.kernel.stride_words = i;
        const auto a = solve(e.kernel, preset(*e.arch));
        if (!a.spill_violation || !a.active_warps_per_sm || !a.banking.banks_used ||
            parser.next(e) != ParseCode::end) return 1;
    }
    return allocations != before;
}

#include "support.hpp"

#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    const auto rounded = ((bytes ? bytes : 1) + a - 1) / a * a;
    void* p = std::aligned_alloc(a, rounded);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    const test::Picture source(337, 211, 3);
    const std::array tiles{source.full(), vpn::Roi{0, 0, 91, 89}, vpn::Roi{81, 3, 203, 109}};
    const auto opt = test::options(98, 70, 14, vpn::Filter::bicubic);
    const auto req = vpn::requirements(source.view(), tiles, opt);
    test::require(req.status == vpn::Status::ok, "workspace sizing");
    std::vector<std::byte> scratch(req.workspace_bytes);
    std::vector<float> fp32(req.elements);
    std::vector<vpn::BFloat16> bf16(req.elements);
    const auto before = allocations;
    test::require(before > 0, "allocation hook not active");
    for (auto backend : {vpn::Backend::automatic, vpn::Backend::scalar, test::fast()}) {
        for (auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
            auto config = opt;
            config.filter = filter;
            test::require(vpn::requirements(source.view(), tiles, config).status == vpn::Status::ok,
                          "repeat sizing");
            test::require(vpn::preprocess(source.view(), tiles, config, fp32, scratch, backend)
                              == vpn::Status::ok, "FP32 batch failed");
            test::require(vpn::preprocess(source.view(), tiles, config, bf16, scratch, backend)
                              == vpn::Status::ok, "BF16 batch failed");
        }
    }
    test::require(allocations == before, "heap allocation in batch processing");
    return 0;
}

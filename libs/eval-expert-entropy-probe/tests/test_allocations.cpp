#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <array>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size ? size : 1)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    void* ptr = _aligned_malloc(size ? size : 1, align);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, align, size ? size : 1) != 0) {
        throw std::bad_alloc{};
    }
#endif
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    using entropy_probe::Phase;
    constexpr std::size_t width = 64;
    entropy_probe::Probe probe(4, width, true);
    entropy_probe::Probe reference(4, width);
    entropy_probe::Analyzer analyzer(width);
    auto copy = analyzer;
    std::array<entropy_probe::Count, width> bins{};
    bins[63] = 1;
    const auto baseline = allocations;
    CHECK(baseline > 0);
    for (std::size_t repeat = 0; repeat < 50; ++repeat) {
        probe.clear();
        for (std::size_t layer = 0; layer < probe.layers(); ++layer) {
            for (std::size_t i = 0; i < 1000; ++i) {
                CHECK(probe.record(layer, i % 32, Phase::prefill));
                CHECK(reference.record(layer, i % 32));
            }
            CHECK(probe.add_histogram(layer, bins, Phase::decode));
            CHECK(reference.add_histogram(layer, bins));
            CHECK(!probe.record(layer, width, Phase::prefill));
            CHECK(!probe.add_histogram(layer, {}, Phase::decode));
            CHECK(analyzer.analyze(probe, layer, Phase::decode)->dead_count == 63);
            CHECK(analyzer.analyze(probe, layer)->dead_count == 31);
            CHECK(copy.analyze(probe, layer)->dead_count == 31);
            CHECK(entropy_probe::compare(probe, reference, layer)->total_variation == 0.0);
        }
    }
    CHECK(allocations == baseline);
}

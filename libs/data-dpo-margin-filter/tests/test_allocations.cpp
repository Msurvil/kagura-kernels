#include "support.hpp"

#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
thread_local std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* memory = std::malloc(bytes == 0 ? 1 : bytes)) {
        return memory;
    }
    throw std::bad_alloc{};
}

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    bytes = std::max<std::size_t>(bytes, 1);
#ifdef _MSC_VER
    void* memory = _aligned_malloc(bytes, align);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (align - 1)) {
        throw std::bad_alloc{};
    }
    void* memory = std::aligned_alloc(align, ((bytes + align - 1) / align) * align);
#endif
    if (memory) {
        return memory;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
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

int main() {
    constexpr std::size_t n = 2048;
    std::vector<dpo::PreferencePair> data(n);
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = test::row(i / 2, static_cast<double>(i / 2 % 37));
        if (i % 2) {
            std::swap(data[i].chosen_len, data[i].rejected_len);
        }
    }
    const dpo::PromptSplitter splitter;
    const dpo::MarginFilter margin;
    dpo::LengthDebiasFilter length(n);
    std::vector<dpo::PreferencePair> work(n);
    std::vector<std::size_t> indices(n);
    for (auto mode : {dpo::Curriculum::EasyToHard, dpo::Curriculum::HardMining,
                      dpo::Curriculum::BandedInterleaved}) {
        dpo::CurriculumScheduler scheduler(n, {mode, 5, 31, 567});
        const auto initial = allocations;
        for (int pass = 0; pass < 3; ++pass) {
            const auto train = splitter.select(dpo::Split::Train, data, work);
            auto pairs = std::span(work).first(train);
            const auto counts = margin.apply(pairs, pairs);
            pairs = pairs.first(counts.kept);
            CHECK(counts.low_margin > 0 && counts.kept > n / 2);
            CHECK(length.apply(pairs, pairs) == pairs.size());
            CHECK(dpo::bias_stats(pairs).count == pairs.size());
            scheduler.prepare(pairs);
            std::size_t visited = 0;
            for (std::size_t e = 0; e < 5; ++e) {
                if (e == 2) {
                    scheduler.refresh(e, pairs);
                }
                const auto batches = scheduler.epoch(e, indices);
                for (std::size_t i = 0; i < batches.batch_count(); ++i) {
                    visited += batches.batch(i).size();
                }
            }
            CHECK(visited == pairs.size());
        }
        CHECK(allocations == initial);
    }
}

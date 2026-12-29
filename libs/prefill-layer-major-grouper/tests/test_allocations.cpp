#include "support.hpp"
#include "prefill/planner.hpp"
#include "prefill/rows.hpp"

#include <array>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

// This test runs in one thread. Count even the first call through dispatch.
std::size_t allocations = 0;

} // namespace

void* operator new(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (bytes == 0) {
        bytes = 1;
    }
#ifdef _WIN32
    auto* p = _aligned_malloc(bytes, a);
#else
    if (bytes > (std::numeric_limits<std::size_t>::max)() - (a - 1)) {
        throw std::bad_alloc{};
    }
    auto* p = std::aligned_alloc(a, (bytes + a - 1) / a * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using Planner = prefill::LoadBalancedBucketPlanner;
    using BF = prefill::BFloat16;
    using prefill::Status;
    test::Fixture f({4096, 128, 6});
    for (std::size_t i = 0; i < f.ids.size(); ++i) {
        f.ids[i] = static_cast<std::uint16_t>((i % 3 == 0) ? 0 : i % f.shape.experts);
    }
    std::array<prefill::Worker, Planner::max_workers> workers{};
    std::array<prefill::Tile, Planner::max_tiles> tiles{};
    constexpr std::size_t width = 17;
    std::vector<float> tokens(f.shape.tokens * width, 0.5f);
    std::vector<float> grouped(f.shape.routes() * width), slots(grouped.size());
    std::vector<BF> input(tokens.size(), BF::from_float(0.5f));
    std::vector<BF> packed(grouped.size()), restored(grouped.size());

    const auto before = allocations;
    for (const auto kernel : {prefill::Kernel::automatic, prefill::Kernel::scalar}) {
        const auto b = f.run();
        CHECK(Planner::plan(b, workers, tiles).status == Status::ok);
        CHECK(Planner::plan(b, workers, tiles, prefill::Tiling::whole_experts).status == Status::ok);
        CHECK(prefill::gather(b, width, tokens, grouped, kernel) == Status::ok);
        CHECK(prefill::restore_slots(b, width, grouped, slots, kernel) == Status::ok);
        CHECK(prefill::scatter_add(b, width, grouped, tokens, kernel) == Status::ok);
        CHECK(prefill::gather(b, width, input, packed, kernel) == Status::ok);
        CHECK(prefill::restore_slots(b, width, packed, restored, kernel) == Status::ok);
        CHECK(prefill::scatter_add(b, width, packed, tokens, kernel) == Status::ok);
    }
    CHECK(allocations == before);
    CHECK(tokens[0] == 48.5f && restored.back() == input.back());
}

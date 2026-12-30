#include "test.hpp"

#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
    using gg::Op;
    const gg::Graph graph{3, {{Op::mul, {0, 1}}, {Op::add, {3, 2}}, {Op::relu, {4}}}, {5, 1}};
    const gg::Program plain(graph), fused(graph, gg::Fusion::enabled);
    constexpr gg::Id width = 257;
    std::vector<float> inputs(3 * width, 2.0f);
    std::vector<float> work(gg::workspace_size(plain, fused, width));
    gg::Report reports[2]{};
    const auto baseline = allocations;
    for (int i = 0; i < 100; ++i) {
        inputs[0] = static_cast<float>(i);
        CHECK(gg::check(plain, fused, width, inputs, work, reports));
        CHECK(fused.evaluate(width, inputs, work)[0][0] == 2 * inputs[0] + 2);
    }
    CHECK(allocations == baseline);
    return 0;
}

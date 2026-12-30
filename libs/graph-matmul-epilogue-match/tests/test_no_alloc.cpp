#include "graph_matmul_epilogue/matcher.hpp"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>

namespace test_no_alloc {

std::atomic<std::size_t> allocations{0};

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_no_alloc: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace test_no_alloc

void* operator new(std::size_t size) {
    if (void* pointer = std::malloc(size == 0U ? 1U : size)) {
        ++test_no_alloc::allocations;
        return pointer;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) {
    if (void* pointer = std::malloc(size == 0U ? 1U : size)) {
        ++test_no_alloc::allocations;
        return pointer;
    }
    throw std::bad_alloc{};
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
    using namespace graph_matmul_epilogue;
    Graph graph(32);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto bias_value = graph.add_input();
    const auto matrix = graph.add_matmul(lhs, rhs);
    const auto biased = graph.add_bias_add(matrix, bias_value);
    const auto activated = graph.add_activation(biased, ActivationKind::Relu);
    const auto output = graph.add_cast(activated, DataType::F16);
    PatternMatcher matcher;
    Match match{};
    test_no_alloc::require(matcher.try_match(graph, output, match), "warmup match succeeds");
    const std::size_t before = test_no_alloc::allocations.load();
    for (int iteration = 0; iteration < 10000; ++iteration) {
        test_no_alloc::require(matcher.try_match(graph, output, match), "repeated match succeeds");
    }
    test_no_alloc::require(test_no_alloc::allocations.load() == before,
                           "hot matcher path performs no heap allocation");
    return 0;
}

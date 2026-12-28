// SPDX-License-Identifier: MIT
#include "aps/simulator.hpp"

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace aps;
    constexpr Shape shape{8, 64, 8};
    const auto trace = make_trace(shape, 100);
    const ResidentSet cache(shape);
    MarkovTransitionPredictor markov(shape);
    WindowMomentumPredictor momentum(shape);
    OracleLookaheadPredictor oracle(shape);
    PrefetchScheduler scheduler(shape, 8);
    std::array<Expert, 8> out{};
    const auto before = allocations;
    for (Predictor* predictor : std::array<Predictor*, 3>{&markov, &momentum, &oracle}) {
        predictor->reset();
        for (std::size_t token = 0; token < trace.tokens(); ++token) {
            for (Layer l = 0; l < shape.num_layers; ++l) {
                const auto actual = trace.at(token, l);
                const auto future = l + 1 == shape.num_layers ? Route{} : trace.at(token, l + 1);
                scheduler.begin_layer(l, actual, cache);
                predictor->observe(l, actual);
                const auto n = predictor->predict(l, actual, out, future);
                for (const auto& issued : scheduler.plan(std::span(out).first(n), cache)) {
                    if (!scheduler.complete(issued)) return 1;
                }
                scheduler.end_layer();
            }
        }
    }
    return before == allocations ? 0 : 1;
}

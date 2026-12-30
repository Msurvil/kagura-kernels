#include "support.hpp"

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
    constexpr lora::Shape s{33, 27, 3};
    test::Data<float> data(s.rows, s.cols, {2, 3, 4});
    std::vector<float> a(s.rank_out * s.cols), b(s.rows * s.rank_out), delta(s.rows * s.cols);
    for (auto method : {lora::Method::Linear, lora::Method::TIES, lora::Method::DARE, lora::Method::SLERP}) {
        for (auto solver : {lora::Solver::Exact, lora::Solver::Randomized}) {
            lora::Options config{method};
            config.solver = solver;
            config.oversampling = 2;
            lora::Workspace<float> work(s, data.inputs, config);
            const auto before = allocations;
            for (int i = 0; i < 3; ++i) {
                work.delta(data.inputs, delta);
                auto report = work.merge(data.inputs, a, b);
                CHECK(report.explained_energy > 0);
            }
            CHECK(allocations == before);
        }
    }
}

// SPDX-License-Identifier: MIT
#include <rope/rope.hpp>

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes == 0 ? 1 : bytes)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

template <class T>
bool check(const rope::Table& table) {
    using namespace rope;
    const std::array<Position, 2> ids{4, 7};
    std::array<T, 2 * 3 * 129> data{};
    const auto before = allocations;
    for (auto backend : {Backend::Auto, Backend::Scalar}) {
        for (auto layout : {Layout::NeoX, Layout::GPTJ}) {
            const TensorView tensor{std::span<T>{data}, 3, 129, layout};
            apply_rope_1d(tensor, table, ids, backend);
            apply_mrope_3d(tensor, table, {ids, ids, ids}, {17, 23, 24}, backend);
        }
    }
    return allocations == before;
}

int main() {
    const auto initial = allocations;
    const rope::Table table(rope::Config{128, rope::Variant::YaRN, 10000, 8}, 64);
    return allocations > initial && check<float>(table) && check<rope::fp16>(table) &&
           check<rope::bf16>(table) ? 0 : 1;
}

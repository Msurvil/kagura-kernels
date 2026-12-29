#include "spec_tree_kv/spec_tree_kv.hpp"
#include "../support/cuda_device.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <vector>

namespace {
using namespace spec_tree_kv;

void compare(std::size_t width, std::size_t pad, cudaStream_t stream) {
    constexpr std::size_t capacity = 16, base = 3;
    constexpr Slot slots[]{3, 4, 5, 6, 7, 8, 12, 14};
    std::array<std::uint8_t, capacity> occupied{};
    std::fill_n(occupied.begin(), base, 1);
    for (Slot slot : slots) {
        occupied[slot] = 1;
    }
    const std::size_t bytes = capacity * width;
    std::vector<std::byte> input(pad + bytes + 23), actual(input.size());
    void* device = nullptr;
    cuda_check(cudaMalloc(&device, input.size()));
    auto* pool = static_cast<std::byte*>(device) + pad;
    Philox rng(1103, width);
    std::array<NodeId, 8> order{1, 2, 3, 4, 5, 0, 6, 7};
    for (std::size_t round = 0; round < 32; ++round) {
        for (auto& b : input) {
            b = static_cast<std::byte>(rng.next() & 255u);
        }
        const auto length = round == 0 ? max_depth : round % (max_depth + 1);
        CompactionPlan plan;
        CHECK(plan_compaction(base, slots, std::span{order}.first(length), occupied, plan)
              == Status::ok);
        auto expected = input;
        CHECK(compact_kv_slots(std::span{expected}.subspan(pad, bytes), width, plan)
              == Status::ok);
        cuda_check(cudaMemcpyAsync(device, input.data(), input.size(), cudaMemcpyHostToDevice, stream));
        CHECK(compact_kv_slots_async(pool, bytes, 0, plan, stream) == cudaErrorInvalidValue);
        cuda_check(compact_kv_slots_async(pool, bytes, width, plan, stream));
        cuda_check(cudaMemcpyAsync(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        CHECK(actual == expected);
        for (std::size_t i = order.size(); i > 1; --i) {
            std::swap(order[i - 1], order[rng.next() % i]);
        }
    }
    cuda_check(cudaFree(device));
}
} // namespace

int main() {
    if (!select_device()) {
        return 77;
    }
    cudaStream_t stream{};
    cuda_check(cudaStreamCreate(&stream));
    for (std::size_t bytes : {1, 8, 15, 16, 127, 4096, 65537, 131072}) {
        compare(bytes, 0, stream);
    }
    compare(4096, 1, stream);
    cuda_check(cudaStreamDestroy(stream));
    std::puts("288 CUDA/CPU KV pools matched, including guard bytes");
}

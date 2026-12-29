// SPDX-License-Identifier: MIT
#include "support.hpp"
#include "../tools/cuda_support.hpp"
#include <wddm/cuda_ring.hpp>

namespace {

using namespace wddm;
using gpu::check;
using test::Bytes;

// An independent device check. H2D transfers themselves use copy engines.
__global__ void count_mismatches(const unsigned char* a, const unsigned char* b,
                                 std::size_t size, unsigned* count) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && a[i] != b[i]) {
        atomicAdd(count, 1u);
    }
}

void local_memory() {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, count_mismatches));
    std::cout << "count_mismatches lmem = " << attributes.localSizeBytes << " bytes\n";
    CHECK(attributes.localSizeBytes == 0);

    constexpr unsigned n = 65'539;
    Bytes data(n, std::byte{91});
    gpu::Buffer actual(n), expected(n), counter(sizeof(unsigned));
    CudaRing ring(actual.data, n, {2, 1025, 4});
    const Chunk batch[]{{data, 0}};
    ring.wait(ring.submit(batch));
    check(cudaMemcpy(expected.data, data.data(), n, cudaMemcpyHostToDevice));
    for (unsigned errors : {0u, 1u}) {
        if (errors) {
            check(cudaMemset(static_cast<unsigned char*>(expected.data) + n - 1, 0, 1));
        }
        check(cudaMemset(counter.data, 0, sizeof(unsigned)));
        count_mismatches<<<(n + 255) / 256, 256>>>(
            static_cast<const unsigned char*>(actual.data),
            static_cast<const unsigned char*>(expected.data), n,
            static_cast<unsigned*>(counter.data));
        check(cudaGetLastError());
        unsigned result = 0;
        check(cudaMemcpy(&result, counter.data, sizeof(result), cudaMemcpyDeviceToHost));
        CHECK(result == errors);
    }
}

void parity_50000() {
    gpu::Buffer dst(test::capacity);
    check(cudaMemset(dst.data, std::to_integer<int>(test::guard), test::capacity));
    check(cudaDeviceSynchronize());
    CudaRing ring(dst.data, test::capacity, test::stress_config);
    for (std::size_t i = 0; i < ring.config().slots; ++i) {
        cudaPointerAttributes attributes{};
        check(cudaPointerGetAttributes(&attributes, ring.slot_data(i)));
        CHECK(attributes.type == cudaMemoryTypeHost);
        CHECK(reinterpret_cast<std::uintptr_t>(ring.slot_data(i)) % slot_alignment == 0);
    }
    test::parity(ring, [&](Bytes& out) {
        check(cudaMemcpy(out.data(), dst.data, out.size(), cudaMemcpyDeviceToHost));
    });
}

void graphs() {
    constexpr std::size_t n = 4096;
    Bytes expected(n), readback(n), source(n);
    gpu::Buffer dst(n);
    check(cudaMemset(dst.data, 0, n));
    check(cudaDeviceSynchronize());
    CudaRing ring(dst.data, n, {3, 2049, 2});
    const auto view = std::span<const std::byte>(source);
    const Chunk pattern[]{{view.last(333), 5}, {view.first(777), 338}, {view.subspan(800, 511), 1024}};
    const Chunk other[]{{view.first(777), 2000}, {view.last(333), 2777}};
    test::expect<std::invalid_argument>([&] { ring.capture({}); });
    const Chunk huge[]{{source, 0}};
    test::expect<std::length_error>([&] { ring.capture(huge); });
    ring.capture(pattern);
    CHECK(!ring.pending());
    for (unsigned i = 0; i < 97; ++i) {
        std::fill(source.begin(), source.end(), static_cast<std::byte>(i + 1));
        reference_copy(expected, pattern);
        const auto fence = ring.submit(pattern);
        if (i < 3 || i % 3 == 2) {
            if (!ring.ready(fence)) {
                ring.wait(fence);
            }
            check(cudaMemcpy(readback.data(), dst.data, n, cudaMemcpyDeviceToHost));
            CHECK(readback == expected);
        }
    }
    CHECK(ring.graph_launches() == 97);
    reference_copy(expected, other);
    (void)ring.submit(other);
    CHECK(ring.graph_launches() == 97); // unmatched layout uses direct copies
    ring.capture(other);
    CHECK(!ring.pending());
    std::fill(source.begin(), source.end(), std::byte{222});
    reference_copy(expected, other);
    ring.wait(ring.submit(other));
    CHECK(ring.graph_launches() == 98);
    check(cudaMemcpy(readback.data(), dst.data, n, cudaMemcpyDeviceToHost));
    CHECK(readback == expected);
}

} // namespace

int main(int argc, char** argv) try {
    if (!gpu::select_device()) {
        return 77;
    }
    const std::string_view scenario = argc == 2 ? argv[1] : "";
    if (scenario == "parity_50000") {
        parity_50000();
    } else if (scenario == "graphs") {
        graphs();
    } else if (scenario == "local_memory") {
        local_memory();
    } else {
        throw std::invalid_argument("unknown CUDA test case");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

// SPDX-License-Identifier: MIT
#include "kv_vmm/cache.hpp"

#ifdef KV_VMM_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>

using namespace kv_vmm;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

double allocation_cost(PagePool& pool, int iterations) {
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) pool.release(pool.allocate());
    return elapsed_us(start) / iterations;
}

void run(Backend backend) {
    constexpr auto pages = max_context / page_size;
    constexpr std::size_t slab_pages = 512;
    constexpr std::size_t width = 128;
    constexpr std::size_t slabs = pages / slab_pages;
    const auto slab_bytes = PagePool({0, width, slab_pages, backend}).stats().slab_bytes;
    PagePool pool({slabs * slab_bytes, width, slab_pages, backend});
    const bool gpu = backend == Backend::cuda;
    const int iterations = gpu ? 10000 : 500000;
    const int rounds = gpu ? 10 : 100;

    pool.release(pool.allocate()); // Warm up the first slab.
    const double sparse = allocation_cost(pool, iterations);
    std::vector<Page> handles(pages);
    for (std::size_t i = 0; i < pages - 1; ++i) handles[i] = pool.allocate();
    const double dense = allocation_cost(pool, iterations);
    handles.back() = pool.allocate();

    double compact_us = 0;
    for (int round = 0; round < rounds; ++round) {
        for (std::size_t i = 0; i < slab_pages; ++i) pool.release(handles[i]);
        const auto start = Clock::now();
        const auto result = pool.compact();
        compact_us += elapsed_us(start);
        if (result.copies != slab_pages || result.released_bytes != slab_bytes) {
            throw std::logic_error("unexpected tail migration");
        }
        for (std::size_t i = 0; i < slab_pages; ++i) {
            handles[i] = handles[pages - slab_pages + i];
            handles[pages - slab_pages + i] = pool.allocate();
        }
    }
    for (auto handle : handles) pool.release(handle);
    pool.compact();
    if (!pool.verify_invariants() || pool.stats().live_pages || pool.stats().committed_bytes) {
        throw std::logic_error("pool cleanup failed");
    }

    std::cout << std::fixed << std::setprecision(4)
              << (gpu ? "CUDA" : "CPU") << "  " << max_context << " tokens, " << pages
              << " pages, " << pool.page_bytes() << " bytes/page\n"
              << "alloc+free (warm, empty)     " << sparse << " us/op\n"
              << "alloc+free (warm, 8191 live) " << dense << " us/op\n"
              << "compact (512 moves + unmap)  " << compact_us / rounds << " us/op\n"
              << "compact per moved page       " << compact_us / rounds / slab_pages << " us/page\n"
              << "peak committed               " << pool.stats().peak_committed_bytes << " bytes\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) run(Backend::host);
        else if (argc == 2 && std::string_view(argv[1]) == "--cuda") {
            if (!cuda_available()) {
                std::cout << "CUDA sm_86 or newer with VMM is unavailable\n";
                return 77;
            }
#ifdef KV_VMM_HAS_CUDA
            int device = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&device) != cudaSuccess
                || cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
                throw std::runtime_error("cannot read CUDA device properties");
            }
            std::cout << prop.name << '\n';
#endif
            run(Backend::cuda);
        } else throw std::invalid_argument("usage: kv_vmm_bench [--cuda]");
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}

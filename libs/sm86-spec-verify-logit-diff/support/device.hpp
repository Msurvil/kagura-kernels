// SPDX-License-Identifier: MIT
#pragma once

// CUDA fixtures shared by the tests and timing driver, outside the library.
#include <spec_verify/cuda.hpp>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace device {

inline void require(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", cudaGetErrorName(err), cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

inline bool available() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaErrorNoDevice && status != cudaErrorInsufficientDriver) {
        require(status);
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp props{};
            require(cudaGetDeviceProperties(&props, i));
            if (props.major * 10 + props.minor < 86) continue;
            require(cudaSetDevice(i));
            std::printf("%s (sm_%d%d)\n", props.name, props.major, props.minor);
            return true;
        }
    }
    std::puts("Skipped: no accessible CUDA driver and device supporting sm_86 or later");
    return false;
}

template<class T>
class Buffer {
public:
    T* ptr = nullptr;
    explicit Buffer(std::size_t n, const T* input = nullptr) {
        if (!n) return;
        void* raw = nullptr;
        require(cudaMalloc(&raw, n * sizeof(T)));
        ptr = static_cast<T*>(raw);
        if (input) require(cudaMemcpy(ptr, input, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { if (ptr) require(cudaFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

class Fixture {
    Buffer<float> target, draft;
    Buffer<std::int32_t> proposals;
    Buffer<std::uint8_t> slots;
    Buffer<std::uint64_t> ids;
    Buffer<spec_verify::Result> results;
public:
    spec_verify::Batch batch;
    explicit Fixture(const spec_verify::Batch& b)
        : target(std::size_t(b.batch_size) * (b.steps + 1) * b.vocab_size, b.target),
          draft(b.draft ? std::size_t(b.batch_size) * b.steps * b.vocab_size : 0, b.draft),
          proposals(std::size_t(b.batch_size) * b.steps, b.proposals),
          slots(b.slots ? std::size_t(b.batch_size) * b.steps : 0, b.slots),
          ids(b.sequence_ids ? b.batch_size : 0, b.sequence_ids),
          results(b.batch_size), batch(b) {
        batch.target = target.ptr;
        batch.draft = draft.ptr;
        batch.proposals = proposals.ptr;
        batch.results = results.ptr;
        batch.slots = slots.ptr;
        batch.sequence_ids = ids.ptr;
        require(cudaDeviceSynchronize());
    }

    void read(spec_verify::Result* out) const {
        require(cudaMemcpy(out, results.ptr, batch.batch_size * sizeof(*out), cudaMemcpyDeviceToHost));
    }

    void update_inputs(const spec_verify::Batch& b) {
        require(cudaMemcpy(proposals.ptr, b.proposals,
                           std::size_t(batch.batch_size) * batch.steps * sizeof(*b.proposals),
                           cudaMemcpyHostToDevice));
        if (ids.ptr) require(cudaMemcpy(ids.ptr, b.sequence_ids,
                                        batch.batch_size * sizeof(*b.sequence_ids),
                                        cudaMemcpyHostToDevice));
        require(cudaDeviceSynchronize());
    }
};

} // namespace device

// SPDX-License-Identifier: MIT
#include <wddm/cuda_ring.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace wddm {
namespace {

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

struct CapturedGraph {
    cudaGraph_t handle = nullptr;
    ~CapturedGraph() {
        if (handle) {
            cudaGraphDestroy(handle);
        }
    }
};

} // namespace

struct CudaRing::Resources {
    struct Graphs {
        std::vector<Segment> layout;
        std::vector<cudaGraphExec_t> executables;

        ~Graphs() {
            for (auto executable : executables) {
                if (executable) {
                    cudaGraphExecDestroy(executable);
                }
            }
        }
    };

    std::byte* destination = nullptr;
    void* allocation = nullptr;
    std::byte* aligned = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<cudaEvent_t> events;
    std::unique_ptr<Graphs> graphs;
    std::uint64_t launches = 0;

    ~Resources() {
        // Includes partial submissions that failed before recording an event.
        if (stream) {
            cudaStreamSynchronize(stream);
        }
        graphs.reset();
        for (auto event : events) {
            if (event) {
                cudaEventDestroy(event);
            }
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
        if (allocation) {
            cudaFreeHost(allocation);
        }
    }

    cudaError_t copy(const std::byte* slot, std::span<const Segment> segments) const {
        for (const auto& segment : segments) {
            const auto result = cudaMemcpyAsync(destination + segment.destination_offset,
                                                slot + segment.source_offset, segment.bytes,
                                                cudaMemcpyHostToDevice, stream);
            if (result != cudaSuccess) {
                return result;
            }
        }
        return cudaSuccess;
    }
};

CudaRing::CudaRing(void* destination, std::size_t bytes, Config config)
    : Ring(bytes, config), resources_(std::make_unique<Resources>()) {
    if (!destination && bytes) {
        throw std::invalid_argument("null device destination");
    }
    constexpr auto padding = slot_alignment - 1;
    if (storage_bytes() > (std::numeric_limits<std::size_t>::max)() - padding) {
        throw std::length_error("pinned allocation size overflow");
    }

    auto& r = *resources_;
    r.destination = static_cast<std::byte*>(destination);
    auto size = storage_bytes() + padding;
    check(cudaHostAlloc(&r.allocation, size, cudaHostAllocDefault), "cudaHostAlloc");
    void* start = r.allocation;
    r.aligned = static_cast<std::byte*>(std::align(slot_alignment, storage_bytes(), start, size));
    if (!r.aligned) {
        throw std::runtime_error("unable to align pinned memory");
    }
    check(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking), "cudaStreamCreate");
    r.events.resize(config.slots);
    for (auto& event : r.events) {
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate");
    }
}

CudaRing::~CudaRing() = default;

std::byte* CudaRing::storage() const noexcept {
    return resources_->aligned;
}

void CudaRing::enqueue(std::size_t slot, std::span<const Segment> segments) {
    auto& r = *resources_;
    if (r.graphs && std::equal(segments.begin(), segments.end(),
                               r.graphs->layout.begin(), r.graphs->layout.end())) {
        check(cudaGraphLaunch(r.graphs->executables[slot], r.stream), "cudaGraphLaunch");
        ++r.launches;
    } else {
        check(r.copy(slot_data(slot), segments), "cudaMemcpyAsync");
    }
    check(cudaEventRecord(r.events[slot], r.stream), "cudaEventRecord");
}

bool CudaRing::complete(std::size_t slot, bool block) {
    const auto event = resources_->events[slot];
    if (block) {
        check(cudaEventSynchronize(event), "cudaEventSynchronize");
    } else {
        const auto result = cudaEventQuery(event);
        if (result == cudaErrorNotReady) {
            return false;
        }
        check(result, "cudaEventQuery");
    }
    return true;
}

void CudaRing::capture(std::span<const Chunk> pattern) {
    auto graphs = std::make_unique<Resources::Graphs>();
    graphs->layout = single_layout(pattern);
    if (graphs->layout.empty()) {
        throw std::invalid_argument("cannot capture an empty batch");
    }
    graphs->executables.resize(config().slots);
    drain();
    auto& r = *resources_;
    for (std::size_t i = 0; i < config().slots; ++i) {
        const auto* slot = slot_data(i);
        CapturedGraph graph;
        check(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal),
              "cudaStreamBeginCapture");
        // Always end capture, including after a failed copy. No allocation,
        // event polling or synchronization is allowed inside the capture.
        const auto copy_status = r.copy(slot, graphs->layout);
        const auto end_status = cudaStreamEndCapture(r.stream, &graph.handle);
        check(copy_status, "capture cudaMemcpyAsync");
        check(end_status, "cudaStreamEndCapture");
        check(cudaGraphInstantiate(&graphs->executables[i], graph.handle, 0),
              "cudaGraphInstantiate");
    }
    r.graphs = std::move(graphs);
}

std::uint64_t CudaRing::graph_launches() const noexcept {
    return resources_->launches;
}

} // namespace wddm

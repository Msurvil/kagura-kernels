// SPDX-License-Identifier: MIT
#pragma once

#include "workload.hpp"
#include "dual_lora/cuda.hpp"

#include <cstdio>
#include <cstring>

namespace device {
using namespace workload;

inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Prefer the target board, but allow parity and measurements on newer GPUs.
inline bool select_gpu() {
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver) return false;
    check(rc);
    int selected = -1;
    cudaDeviceProp device{};
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp candidate{};
        check(cudaGetDeviceProperties(&candidate, i));
        if (candidate.major * 10 + candidate.minor < 86) continue;
        const bool target = std::strstr(candidate.name, "3090") != nullptr;
        if (selected < 0 || target) {
            selected = i;
            device = candidate;
        }
        if (target) break;
    }
    if (selected < 0) return false;
    check(cudaSetDevice(selected));
    std::printf("GPU %s, sm_%d%d\n", device.name, device.major, device.minor);
    return true;
}

class Storage {
public:
    explicit Storage(std::size_t bytes) : bytes_(bytes) {
        check(cudaMalloc(&ptr_, bytes_));
    }
    ~Storage() { cudaFree(ptr_); }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    template<class T>
    T* as() const { return static_cast<T*>(ptr_); }

    void copy(const void* source, cudaStream_t stream) const {
        check(cudaMemcpyAsync(ptr_, source, bytes_, cudaMemcpyHostToDevice, stream));
    }

private:
    std::size_t bytes_;
    void* ptr_{};
};

inline std::size_t bytes(AdapterView v) {
    return v.size * (v.type == DType::fp32 ? sizeof(float) : sizeof(std::uint16_t));
}

struct Run {
    Problem p;
    Storage slots{p.table.slots.size * sizeof(Slot)};
    Storage words{p.table.active_words.size * sizeof(std::uint32_t)};
    Storage routes{p.route_slots.size * sizeof(std::uint32_t)};
    Storage a{bytes(p.a)};
    Storage b{bytes(p.b)};
    Storage x{p.x.size * sizeof(float)};
    Storage out{p.out_f32.size * sizeof(float)};
    Storage faults{sizeof(unsigned)};
    cudaStream_t stream{};

    explicit Run(Workload& w) : p(w.problem()) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        a.copy(p.a.data, stream);
        b.copy(p.b.data, stream);
        x.copy(p.x.data, stream);
        p.table.slots.data = slots.as<Slot>();
        p.table.active_words.data = words.as<std::uint32_t>();
        p.route_slots.data = routes.as<std::uint32_t>();
        p.a.data = a.as<void>();
        p.b.data = b.as<void>();
        p.x.data = x.as<float>();
        p.out_f32.data = out.as<float>();
        update(w);
        check(cudaStreamSynchronize(stream));
    }
    ~Run() { cudaStreamDestroy(stream); }

    // Keep all device addresses, capacities, and shape constants fixed.
    void update(const Workload& w) const {
        slots.copy(w.slots.data(), stream);
        words.copy(w.words.data(), stream);
        routes.copy(w.routes.data(), stream);
        reset(w);
    }

    void reset(const Workload& w) const {
        out.copy(w.base.data(), stream);
        check(cudaMemsetAsync(faults.as<void>(), 0, sizeof(unsigned), stream));
    }

    void enqueue() const { check(launch(p, stream, faults.as<unsigned>())); }

    unsigned read(Workload& w) const {
        unsigned errors{};
        check(cudaMemcpyAsync(w.out.data(), p.out_f32.data, w.out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(&errors, faults.as<void>(), sizeof(errors), cudaMemcpyDeviceToHost,
                              stream));
        check(cudaStreamSynchronize(stream));
        return errors;
    }
};

class Graph {
public:
    explicit Graph(const Run& run) {
        check(cudaStreamBeginCapture(run.stream, cudaStreamCaptureModeThreadLocal));
        run.enqueue();
        check(cudaStreamEndCapture(run.stream, &graph_));
        std::size_t nodes = 0;
        check(cudaGraphGetNodes(graph_, nullptr, &nodes));
        require(nodes == 1, "expected one captured kernel node");
#if CUDART_VERSION >= 12000
        check(cudaGraphInstantiate(&executable_, graph_, 0));
#else
        check(cudaGraphInstantiate(&executable_, graph_, nullptr, nullptr, 0));
#endif
    }
    ~Graph() {
        cudaGraphExecDestroy(executable_);
        cudaGraphDestroy(graph_);
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    void replay(cudaStream_t stream) const { check(cudaGraphLaunch(executable_, stream)); }

private:
    cudaGraph_t graph_{};
    cudaGraphExec_t executable_{};
};

}  // namespace device

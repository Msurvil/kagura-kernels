#pragma once

#include "synthetic.hpp"
#include <kld_lora/cuda.hpp>
#include <iostream>
#include <stdexcept>

namespace example {
namespace gpu = kld_lora::cuda;

inline void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline bool device_available() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::cerr << "No CUDA device or compatible driver available.\n";
        return false;
    }
    cuda_check(status);
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major * 10 + prop.minor < 86) {
        std::cerr << "sm_86 or newer required.\n";
        return false;
    }
    std::cout << prop.name << " sm_" << prop.major << prop.minor << '\n';
    return true;
}

template<class T = float>
class Buffer {
    std::size_t count;
public:
    T* ptr = nullptr;

    explicit Buffer(std::size_t n) : count(n) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
    }

    template<class U>
    explicit Buffer(const std::vector<U>& host) : Buffer(host.size()) {
        std::vector<T> copy(count);
        std::transform(host.begin(), host.end(), copy.begin(), [](U x) { return static_cast<T>(x); });
        cuda_check(cudaMemcpy(ptr, copy.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }

    void zero() { cuda_check(cudaMemset(ptr, 0, count * sizeof(T))); }

    Vector read() const {
        std::vector<T> host(count);
        cuda_check(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return Vector(host.begin(), host.end());
    }
};

struct DeviceTargets {
    Buffer<int> ids;
    Buffer<> probs, tail;
    explicit DeviceTargets(const Targets& t) : ids(t.ids), probs(t.probs), tail(t.tail) {}

    gpu::Teacher view(std::size_t first = 0) const {
        return {ids.ptr + first*top_k, probs.ptr + first*top_k, tail.ptr + first};
    }
};

struct GpuRun {
    LoRA shape;
    DeviceTargets targets;
    Buffer<> x, w, params, grad, m, v, dx, hidden, dh, logits, dy;
    Buffer<double> losses, norm;

    explicit GpuRun(const Data& data) : shape(data.shape), targets(data.targets),
        x(data.x), w(data.w), params(data.params), grad(shape.parameters()),
        m(shape.parameters()), v(shape.parameters()), dx(data.x.size()),
        hidden(std::size_t(shape.rows) * shape.rank), dh(std::size_t(shape.rows) * shape.rank),
        logits(std::size_t(shape.rows) * shape.outputs), dy(std::size_t(shape.rows) * shape.outputs),
        losses(shape.rows), norm(norm_workspace_size) {
        m.zero();
        v.zero();
    }

    void compute(Loss loss, std::size_t first, int rows, bool backward, bool accumulate) {
        LoRA s = shape;
        s.rows = rows;
        const auto i = first * s.inputs, j = first * s.outputs, h = first * s.rank;
        gpu::forward(s, x.ptr + i, w.ptr, params.ptr, logits.ptr + j, hidden.ptr + h);
        gpu::distill({rows, s.outputs, loss}, logits.ptr + j, targets.view(first),
                     losses.ptr + first, dy.ptr + j);
        if (backward)
            gpu::backward(s, x.ptr + i, w.ptr, params.ptr, hidden.ptr + h, dy.ptr + j,
                          grad.ptr, dx.ptr + i, dh.ptr + h, accumulate);
    }

    double evaluate(Loss loss) {
        compute(loss, 0, shape.rows, false, false);
        return mean(losses.read());
    }

    void update(const AdamW& opt, int step_index) {
        gpu::adamw(opt, step_index, shape.parameters(), params.ptr, grad.ptr,
                   m.ptr, v.ptr, norm.ptr, 1.0 / shape.rows);
    }

    void step(Loss loss, const AdamW& opt, int step_index) {
        compute(loss, 0, shape.rows, true, false);
        update(opt, step_index);
    }
};
} // namespace example

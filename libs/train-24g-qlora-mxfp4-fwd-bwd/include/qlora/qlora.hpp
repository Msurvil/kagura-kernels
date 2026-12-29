#pragma once

#include "qlora/format.hpp"

#include <concepts>
#include <type_traits>

namespace qlora {

enum class Backend { automatic, scalar, avx2 };

[[nodiscard]] bool avx2_available() noexcept;

struct Shape {
    std::size_t n, k, r, batch;

    [[nodiscard]] constexpr std::size_t blocks_per_row() const noexcept {
        return k / block_size + (k % block_size != 0);
    }
};

template<class T>
concept Adapter = std::same_as<T, float> || std::same_as<T, BFloat16> || std::same_as<T, double>;

template<Adapter T>
using Compute = std::conditional_t<std::same_as<T, double>, double, float>;

template<Adapter T>
struct Weights {
    std::span<const Block> base; // [n, ceil(k/32)]
    std::span<const T> a;        // [r, k]
    std::span<const T> b;        // [n, r]
};

template<class Real>
struct Gradients {
    std::span<Real> da, db, dx; // [r, k], [n, r], [batch, k]
};

struct Memory {
    std::size_t packed_bytes;
    std::size_t adapter_bytes;
    std::size_t adapter_gradient_bytes;
    std::size_t activation_bytes; // x, y, dy and dx kept resident together
    std::size_t forward_workspace_bytes;
    std::size_t backward_workspace_bytes;
    std::size_t dense_parameter_bytes; // One dense matrix at compute precision
};

template<Adapter T>
class Plan;

template<class Real>
class Workspace {
public:
    explicit Workspace(std::span<Real> storage) noexcept : storage_(storage) {}
    [[nodiscard]] std::size_t peak_bytes() const noexcept { return peak_; }

private:
    template<Adapter T> friend class Plan;
    std::span<Real> storage_;
    std::size_t peak_ = 0;
};

// A plan is immutable during execution. Each concurrent call needs its own scratch.
template<Adapter T>
class Plan {
public:
    using Real = Compute<T>;

    Plan(Shape shape, Real alpha, Backend backend = Backend::automatic);
    [[nodiscard]] Shape shape() const noexcept { return shape_; }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] Memory memory() const noexcept { return memory_; }

    void forward(Weights<T> weights, std::span<const Real> x, std::span<Real> y,
                 Workspace<Real>& workspace) const;
    // Overwrites all three gradients. Parameter gradients are summed across samples.
    void backward(Weights<T> weights, std::span<const Real> x, std::span<const Real> dy,
                  Gradients<Real> gradients, Workspace<Real>& workspace) const;

private:
    Shape shape_;
    Real gain_;
    Backend backend_;
    Memory memory_;
};

extern template class Plan<BFloat16>;
extern template class Plan<float>;
extern template class Plan<double>;

} // namespace qlora

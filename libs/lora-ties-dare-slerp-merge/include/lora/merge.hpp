#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace lora {

enum class Method { Linear, TIES, DARE, SLERP };
enum class Backend { Automatic, Scalar, AVX2 };
enum class Solver { Exact, Randomized };

struct Shape {
    std::size_t rows, cols, rank_out;
};

struct Options {
    Method method = Method::Linear;
    Backend backend = Backend::Automatic;
    Solver solver = Solver::Exact;
    double keep_fraction = 0.2;     // TIES, [0, 1]
    double drop_probability = 0.5;  // DARE, [0, 1)
    double t = 0.5;                 // SLERP, [0, 1] at each step of a left fold
    std::uint64_t seed = 42;
    std::size_t oversampling = 8;
    std::size_t power_iterations = 2; // additional Lanczos blocks
};

template<class T>
concept Real = std::same_as<T, float> || std::same_as<T, double>;

// Row-major update (alpha / rank) * B * A.
template<Real T>
struct Adapter {
    std::span<const T> a; // rank x cols
    std::span<const T> b; // rows x rank
    std::size_t rank;
    double alpha;
};

struct Report {
    double delta_norm;
    double output_norm;
    double explained_energy; // output_norm / delta_norm, defined as 1 for zero input
};

bool avx2_available() noexcept;

// The constructor sizes scratch from the adapter shapes. It retains no input views.
// Calls on distinct workspaces are independent. Outputs must be disjoint from
// one another and from the inputs. Empty weights mean equal linear/DARE weights.
template<Real T>
class Workspace {
public:
    Workspace(Shape shape, std::span<const Adapter<T>> adapters, Options options = {});
    ~Workspace();
    Workspace(Workspace&&) noexcept;
    Workspace& operator=(Workspace&&) noexcept;

    // The output uses unit scale (alpha_out = rank_out).
    Report merge(std::span<const Adapter<T>> adapters,
                 std::span<T> a_out, std::span<T> b_out,
                 std::span<const double> weights = {});

    // Materialize the exact pre-compression update, also available for Linear.
    void delta(std::span<const Adapter<T>> adapters, std::span<T> output,
               std::span<const double> weights = {});
    Backend backend() const noexcept;
    std::size_t scratch_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

extern template class Workspace<float>;
extern template class Workspace<double>;

} // namespace lora

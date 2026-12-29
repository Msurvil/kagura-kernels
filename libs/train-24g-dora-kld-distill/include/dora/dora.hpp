#pragma once

#include <cstddef>
#include <span>

#include "dora/backend.hpp"

namespace dora {

// Every matrix is column-major. The base is frozen.
struct Weights {
    std::size_t inputs, outputs, rank;
    double scale;
    std::span<const double> base;      // inputs x outputs
    std::span<const double> b;         // inputs x rank
    std::span<const double> a;         // rank x outputs
    std::span<const double> magnitude; // outputs
};

struct Gradients {
    std::span<double> dm, da, db, dx;
};

enum class NormGradient { exact, stop };

// Writes the inputs x outputs matrix. No additional storage is required.
void effective_weights(const Weights& w, std::span<double> matrix,
                       Backend backend = Backend::automatic);

// One example per call. Scratch holds exactly w.inputs doubles.
// All writable buffers must be disjoint from each other and from the inputs.
void forward(const Weights& w, std::span<const double> x, std::span<double> y,
             std::span<double> scratch, Backend backend = Backend::automatic);

// Overwrites all gradients. Use the same weights and input as in forward().
void backward(const Weights& w, std::span<const double> x, std::span<const double> dy,
              Gradients gradients, std::span<double> scratch,
              NormGradient norm = NormGradient::exact, Backend backend = Backend::automatic);

} // namespace dora

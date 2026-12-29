#include "detail.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace dora {
namespace {

std::size_t area(std::size_t rows, std::size_t columns) {
    if (columns && rows > std::numeric_limits<std::size_t>::max() / columns)
        throw std::invalid_argument("matrix size overflow");
    return rows * columns;
}

void validate(const Weights& w) {
    if (!w.inputs || !w.outputs || !std::isfinite(w.scale) ||
        w.base.size() != area(w.inputs, w.outputs) ||
        w.b.size() != area(w.inputs, w.rank) ||
        w.a.size() != area(w.rank, w.outputs) ||
        w.magnitude.size() != w.outputs)
        throw std::invalid_argument("invalid DoRA dimensions or scale");
}

} // namespace

void effective_weights(const Weights& w, std::span<double> matrix, Backend backend) {
    validate(w);
    if (matrix.size() != w.base.size())
        throw std::invalid_argument("invalid effective matrix size");
    detail::select(backend).effective(w, matrix.data());
}

void forward(const Weights& w, std::span<const double> x, std::span<double> y,
             std::span<double> scratch, Backend backend) {
    validate(w);
    if (x.size() != w.inputs || y.size() != w.outputs || scratch.size() != w.inputs)
        throw std::invalid_argument("invalid forward buffer size");
    detail::select(backend).forward(w, x.data(), y.data(), scratch.data());
}

void backward(const Weights& w, std::span<const double> x, std::span<const double> dy,
              Gradients g, std::span<double> scratch, NormGradient norm, Backend backend) {
    validate(w);
    if (x.size() != w.inputs || dy.size() != w.outputs || scratch.size() != w.inputs ||
        g.dm.size() != w.outputs || g.da.size() != w.a.size() ||
        g.db.size() != w.b.size() || g.dx.size() != w.inputs)
        throw std::invalid_argument("invalid backward buffer size");
    if (norm != NormGradient::exact && norm != NormGradient::stop)
        throw std::invalid_argument("unknown norm gradient mode");
    detail::select(backend).backward(w, x.data(), dy.data(), g, scratch.data(), norm);
}

} // namespace dora

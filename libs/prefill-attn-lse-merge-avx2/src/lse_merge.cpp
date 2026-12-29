#include "kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>

namespace prefill {
namespace {

bool valid(Stats s) noexcept {
    return (std::isfinite(s.max) || s.max == masked)
        && std::isfinite(s.sum_exp) && s.sum_exp >= 0;
}

// Express both masses relative to the larger maximum. At most one exp
// is needed and its argument is always negative.
template<class Input>
Status update(Stats& current, double* dst, Stats incoming, const Input* src,
              std::size_t dim, const detail::Kernels& kernels) noexcept {
    if (incoming.empty()) {
        return Status::ok;
    }
    if (current.empty()) {
        if constexpr (std::is_same_v<Input, float>) {
            kernels.load(dst, src, dim);
        } else {
            std::copy_n(src, dim, dst);
        }
        current = incoming;
        return Status::ok;
    }

    double left = current.sum_exp;
    double right = incoming.sum_exp;
    if (current.max < incoming.max) {
        left *= std::exp(current.max - incoming.max);
    } else if (incoming.max < current.max) {
        right *= std::exp(incoming.max - current.max);
    }
    const double mass = left + right;
    if (!std::isfinite(mass)) {
        return Status::invalid_metadata;
    }
    if (right != 0) {
        if constexpr (std::is_same_v<Input, float>) {
            kernels.add(dst, src, dim, left / mass, right / mass);
        } else {
            kernels.combine(dst, src, dim, left / mass, right / mass);
        }
    }
    current = {std::max(current.max, incoming.max), mass};
    return Status::ok;
}

template<class Out>
Result write_output(std::span<Out> output, std::size_t dim, Status status, Stats stats,
                    const double* src, const detail::Kernels* kernels) noexcept {
    if (status != Status::ok) {
        return {status, {}};
    }
    if (output.size() != dim) {
        return {Status::invalid_shape, {}};
    }
    if (stats.empty()) {
        std::fill(output.begin(), output.end(), Out{});
    } else if constexpr (std::is_same_v<Out, float>) {
        kernels->store(output.data(), src, dim);
    } else {
        kernels->store_bf16(output.data(), src, dim);
    }
    return {Status::ok, stats};
}

// Split at a power of two to reproduce adjacent pairing with an odd tail
// carried into the next round. Only right siblings need extra stack storage.
Status tree(Accumulator& left, std::span<const Split> splits, std::size_t dim,
            Backend backend) noexcept {
    if (splits.size() <= 2) {
        for (const Split& split : splits) {
            if (const auto s = left.add(split); s != Status::ok) {
                return s;
            }
        }
        return Status::ok;
    }
    const auto pivot = std::bit_floor(splits.size() - 1);
    if (const auto s = tree(left, splits.first(pivot), dim, backend); s != Status::ok) {
        return s;
    }
    const auto rest = splits.subspan(pivot);
    if (rest.size() == 1) {
        return left.add(rest.front());
    }
    Accumulator right(dim, backend);
    if (const auto s = tree(right, rest, dim, backend); s != Status::ok) {
        return s;
    }
    return left.combine(right);
}

template<class Out>
Result merge_into(std::span<const Split> splits, std::span<Out> output, Reduction order,
                  Backend backend) noexcept {
    Accumulator acc(output.size(), backend);
    if (acc.status() != Status::ok) {
        return {acc.status(), {}};
    }
    if (order == Reduction::pairwise) {
        if (const auto s = tree(acc, splits, output.size(), backend); s != Status::ok) {
            return {s, {}};
        }
    } else if (order == Reduction::sequential) {
        for (const Split& split : splits) {
            if (const auto s = acc.add(split); s != Status::ok) {
                return {s, {}};
            }
        }
    } else {
        return {Status::invalid_reduction, {}};
    }
    return acc.finish(output);
}

} // namespace

double Stats::lse() const noexcept {
    return empty() ? masked : max + std::log(sum_exp);
}

Accumulator::Accumulator(std::size_t head_dim, Backend backend) noexcept
    : dim_(head_dim), kernels_(detail::select(backend)) {}

Status Accumulator::status() const noexcept {
    if (!valid_head_dim(dim_)) {
        return Status::invalid_dimension;
    }
    return kernels_ ? Status::ok : Status::unavailable_backend;
}

Status Accumulator::add(Split split) noexcept {
    if (status() != Status::ok) {
        return status();
    }
    if (!valid(split.stats)) {
        return Status::invalid_metadata;
    }
    if (!split.stats.empty() && split.output.size() != dim_) {
        return Status::invalid_shape;
    }
    return update(stats_, values_.data(), split.stats, split.output.data(), dim_, *kernels_);
}

Status Accumulator::combine(const Accumulator& other) noexcept {
    if (status() != Status::ok) {
        return status();
    }
    if (other.status() != Status::ok) {
        return other.status();
    }
    if (dim_ != other.dim_) {
        return Status::invalid_shape;
    }
    return update(stats_, values_.data(), other.stats_, other.values_.data(), dim_, *kernels_);
}

Result Accumulator::finish(std::span<float> output) const noexcept {
    return write_output(output, dim_, status(), stats_, values_.data(), kernels_);
}

Result Accumulator::finish(std::span<BFloat16> output) const noexcept {
    return write_output(output, dim_, status(), stats_, values_.data(), kernels_);
}

Result merge(std::span<const Split> splits, std::span<float> output,
             Reduction order, Backend backend) noexcept {
    return merge_into(splits, output, order, backend);
}

Result merge(std::span<const Split> splits, std::span<BFloat16> output,
             Reduction order, Backend backend) noexcept {
    return merge_into(splits, output, order, backend);
}

} // namespace prefill

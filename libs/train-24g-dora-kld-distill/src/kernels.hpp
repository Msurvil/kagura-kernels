#pragma once

#include "projection.hpp"
#include "probability.hpp"

namespace dora::detail {
namespace {

template<class V>
constexpr Kernels kernels_for() {
    return {effective_impl<V>, forward_impl<V>, backward_impl<V>, distill_impl<V>};
}

} // namespace
} // namespace dora::detail

// SPDX-License-Identifier: MIT
#pragma once
#include <wkv/projection.hpp>

namespace wkv::detail {

// Addresses may belong to the device. Never dereference them during validation.
template<class A, class B>
bool overlaps(std::span<A> a, std::span<B> b) noexcept {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data());
    const auto y = reinterpret_cast<std::uintptr_t>(b.data());
    return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

template<class T>
bool overlaps_inputs(const Request& r, std::span<T> data) noexcept {
    return overlaps(data, r.weights.codes) || overlaps(data, r.weights.scales) ||
           overlaps(data, r.input) || overlaps(data, r.gate) || overlaps(data, r.residual);
}

template<class T>
bool valid_buffer(std::span<T> data, std::size_t required) noexcept {
    return data.size() >= required && data.data() &&
           reinterpret_cast<std::uintptr_t>(data.data()) % alignof(T) == 0;
}

template<class T>
Status validate_workspace(const Request& r, std::span<T> workspace, std::size_t required) noexcept {
    if (const auto status = validate(r); status != Status::success) return status;
    if (!valid_buffer(workspace, required)) return Status::invalid_buffer;
    if (overlaps_inputs(r, workspace) || overlaps(r.output, workspace)) return Status::overlap;
    return Status::success;
}

}  // namespace wkv::detail

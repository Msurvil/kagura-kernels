// SPDX-License-Identifier: MIT
#include "dual_lora/dual_lora.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace dual_lora {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

constexpr std::uint32_t round_shift(std::uint32_t v, unsigned shift) noexcept {
    const std::uint32_t half = 1u << (shift - 1);
    return (v + half - 1 + ((v >> shift) & 1u)) >> shift;
}

bool valid_storage(const void* ptr, std::size_t count, std::size_t width,
                   std::size_t alignment) noexcept {
    return count == 0 || (ptr && reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0 &&
                          count <= std::numeric_limits<std::size_t>::max() / width);
}

template<class T>
bool covers(Buffer<T> view, std::size_t required) noexcept {
    return view.size >= required && valid_storage(view.data, view.size, sizeof(T), alignof(T));
}

bool valid_adapter(AdapterView view) noexcept {
    switch (view.type) {
    case DType::fp16:
    case DType::bf16:
        return valid_storage(view.data, view.size, sizeof(std::uint16_t), alignof(std::uint16_t));
    case DType::fp32:
        return valid_storage(view.data, view.size, sizeof(float), alignof(float));
    }
    return false;
}

bool active(const DualLoraSlotTable& table, std::uint32_t id) noexcept {
    return (table.active_words.data[id / 32] & (1u << (id % 32))) != 0;
}

template<DType type>
inline float read(AdapterView view, std::size_t i) noexcept {
    if constexpr (type == DType::fp32) {
        return static_cast<const float*>(view.data)[i];
    } else {
        const auto v = static_cast<const std::uint16_t*>(view.data)[i];
        if constexpr (type == DType::fp16) return from_fp16(v);
        return from_bf16(v);
    }
}

template<class Real, DType a_type, DType b_type>
void compute(const Problem& p) noexcept {
    Real tmp[max_rank];
    Real delta[intermediate];
    for (unsigned row = 0; row < p.tokens * routes_per_token; ++row) {
        const auto id = p.route_slots.data[row];
        if (!active(p.table, id)) continue;

        const Slot& slot = p.table.slots.data[id];
        const float* x = p.x.data + (row / routes_per_token) * hidden;
        for (unsigned k = 0; k < p.rank; ++k) {
            const auto start = static_cast<std::size_t>(slot.a_offset) + k * hidden;
            Real dot = 0;
            for (unsigned h = 0; h < hidden; ++h) {
                dot += static_cast<Real>(x[h]) * read<a_type>(p.a, start + h);
            }
            tmp[k] = dot;
        }

        for (auto& v : delta) v = 0;
        for (unsigned k = 0; k < p.rank; ++k) {
            const auto start = static_cast<std::size_t>(slot.b_offset) + k * intermediate;
            for (unsigned i = 0; i < intermediate; ++i) {
                delta[i] += tmp[k] * read<b_type>(p.b, start + i);
            }
        }
        float* out = p.out_f32.data + row * intermediate;
        for (unsigned i = 0; i < intermediate; ++i) {
            out[i] = static_cast<float>(out[i] + slot.alpha_over_r * delta[i]);
        }
    }
}

template<class Real, DType a_type>
void dispatch_b(const Problem& p) noexcept {
    switch (p.b.type) {
    case DType::fp16: return compute<Real, a_type, DType::fp16>(p);
    case DType::bf16: return compute<Real, a_type, DType::bf16>(p);
    case DType::fp32: return compute<Real, a_type, DType::fp32>(p);
    }
}

template<class Real>
Status run(const Problem& p) noexcept {
    if (auto error = validate(p); error != Status::ok) return error;
    switch (p.a.type) {
    case DType::fp16: dispatch_b<Real, DType::fp16>(p); break;
    case DType::bf16: dispatch_b<Real, DType::bf16>(p); break;
    case DType::fp32: dispatch_b<Real, DType::fp32>(p); break;
    }
    return Status::ok;
}

}  // namespace

std::uint16_t to_fp16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const unsigned sign = (bits >> 16) & 0x8000u;
    const unsigned exponent = (bits >> 23) & 255u;
    const unsigned fraction = bits & 0x7fffffu;
    unsigned magnitude;
    if (exponent >= 143) {
        magnitude = (exponent == 255 && fraction != 0) ? 0x7e00u : 0x7c00u;
    } else if (exponent >= 113) {
        magnitude = ((exponent - 112) << 10) + round_shift(fraction, 13);
    } else if (exponent >= 102) {
        magnitude = round_shift(fraction | 0x800000u, 126 - exponent);
    } else {
        magnitude = 0;
    }
    return static_cast<std::uint16_t>(sign | magnitude);
}

float from_fp16(std::uint16_t bits) noexcept {
    const unsigned sign = (bits & 0x8000u) << 16;
    const unsigned exponent = (bits >> 10) & 31u;
    const unsigned fraction = bits & 1023u;
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -value : value;
    }
    const unsigned biased = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
}

std::uint16_t to_bf16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
    }
    return static_cast<std::uint16_t>(round_shift(bits, 16));
}

float from_bf16(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

Status validate_layout(const Problem& p) noexcept {
    if (!p.tokens || p.tokens > max_tokens || (p.rank != 16 && p.rank != 32 && p.rank != 64)) {
        return Status::bad_shape;
    }
    const auto& t = p.table;
    if (!covers(t.slots, 1) || t.slots.size > std::numeric_limits<std::uint32_t>::max() ||
        t.n_core > t.slots.size || !covers(t.active_words, mask_words(t.slots.size))) {
        return Status::bad_table;
    }
    const unsigned rows = p.tokens * routes_per_token;
    if (!covers(p.route_slots, rows) || !covers(p.x, p.tokens * hidden) ||
        !covers(p.out_f32, rows * intermediate)) {
        return Status::bad_buffer;
    }
    if (!valid_adapter(p.a) || !valid_adapter(p.b)) return Status::bad_adapter;
    return Status::ok;
}

Status validate(const Problem& p) noexcept {
    if (auto error = validate_layout(p); error != Status::ok) return error;
    for (unsigned row = 0; row < p.tokens * routes_per_token; ++row) {
        const auto id = p.route_slots.data[row];
        if (id >= p.table.slots.size) return Status::bad_route;
        if (!active(p.table, id)) continue;
        const Slot& slot = p.table.slots.data[id];
        if (slot.a_offset > p.a.size || p.rank * hidden > p.a.size - slot.a_offset ||
            slot.b_offset > p.b.size || p.rank * intermediate > p.b.size - slot.b_offset) {
            return Status::bad_offset;
        }
        if (!std::isfinite(slot.alpha_over_r)) return Status::bad_scale;
    }
    return Status::ok;
}

Status accumulate(const Problem& p) noexcept { return run<float>(p); }
Status oracle(const Problem& p) noexcept { return run<double>(p); }

}  // namespace dual_lora

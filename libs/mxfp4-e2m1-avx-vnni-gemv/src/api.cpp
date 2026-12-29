// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <memory>
#include <new>

namespace mxfp4 {
namespace {
using detail::Q8Block;
constexpr std::size_t limit = std::numeric_limits<std::ptrdiff_t>::max();
constexpr std::size_t pad = alignof(float) - 1;

bool valid_tokens(std::size_t M) noexcept {
    return M >= 1 && M <= max_tokens;
}

bool valid_width(std::size_t K) noexcept {
    return K != 0 && K % block_size == 0;
}

// Use division so even hostile dimensions and strides cannot wrap an offset.
template<class T>
bool fits(std::span<T> data, std::size_t stride, std::size_t rows, std::size_t width) noexcept {
    const auto available = std::min(data.size(), limit / sizeof(T));
    return data.data() && rows && width && stride >= width && width <= available &&
           rows - 1 <= (available - width) / stride;
}

const detail::Kernels* resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    if (!supported(backend)) return nullptr;
    if (backend == Backend::AVX_VNNI) return &detail::vnni;
    if (backend == Backend::AVX2) return &detail::avx2;
    return &detail::scalar;
}

std::byte* aligned_start(std::span<std::byte> scratch) noexcept {
    void* p = scratch.data();
    auto room = scratch.size();
    return static_cast<std::byte*>(std::align(alignof(float), 1, p, room));
}
} // namespace

bool MatrixView::valid() const noexcept {
    return valid_width(cols) && fits(blocks, stride_blocks, rows, cols / block_size);
}

bool Mxfp4ExpertView::valid() const noexcept {
    return gate.rows == I && gate.cols == H && up.rows == I && up.cols == H &&
           down.rows == H && down.cols == I && gate.valid() && up.valid() && down.valid();
}

std::size_t gemv_scratch_bytes(std::size_t K, std::size_t max_M) noexcept {
    if (!valid_width(K) || !valid_tokens(max_M)) return 0;
    const auto group_bytes = max_M * sizeof(Q8Block);
    if (K / block_size > (limit - pad) / group_bytes) return 0;
    return group_bytes * (K / block_size) + pad;
}

std::size_t scratch_bytes(std::size_t H, std::size_t I, std::size_t max_M) noexcept {
    if (!valid_width(H) || !valid_width(I)) return 0;
    const auto q = gemv_scratch_bytes(std::max(H, I), max_M);
    if (!q || I > (limit - q) / (max_M * sizeof(float))) return 0;
    return q + max_M * I * sizeof(float);
}

Status gemv(MatrixView w, std::size_t M, InputView x, OutputView y,
            std::span<std::byte> scratch, Backend backend) noexcept {
    if (!valid_tokens(M) || !w.valid() || !fits(x.values, x.stride, M, w.cols) ||
        !fits(y.values, y.stride, M, w.rows)) return Status::invalid_argument;
    const auto* kernels = resolve(backend);
    if (!kernels) return Status::unsupported_backend;
    Q8Block* q = nullptr;
    if (kernels == &detail::vnni) {
        const auto need = gemv_scratch_bytes(w.cols, M);
        if (!need || scratch.size() < need) return Status::insufficient_scratch;
        q = ::new (aligned_start(scratch)) Q8Block[M * (w.cols / block_size)];
    }
    kernels->gemv(w, M, x, y, q);
    return Status::ok;
}

Status forward(const Mxfp4ExpertView& expert, std::size_t M, InputView x, OutputView y,
               std::span<std::byte> scratch, Backend backend) noexcept {
    if (!valid_tokens(M) || !expert.valid() || !fits(x.values, x.stride, M, expert.H) ||
        !fits(y.values, y.stride, M, expert.H)) return Status::invalid_argument;
    const auto* kernels = resolve(backend);
    if (!kernels) return Status::unsupported_backend;
    const auto need = scratch_bytes(expert.H, expert.I, M);
    if (!need || scratch.size() < need) return Status::insufficient_scratch;
    auto* start = aligned_start(scratch);
    auto* hidden = ::new (start) float[M * expert.I];
    Q8Block* q = nullptr;
    if (kernels == &detail::vnni) {
        const auto count = M * (std::max(expert.H, expert.I) / block_size);
        q = ::new (start + M * expert.I * sizeof(float)) Q8Block[count];
    }
    kernels->forward(expert, M, x, y, hidden, q);
    return Status::ok;
}

} // namespace mxfp4

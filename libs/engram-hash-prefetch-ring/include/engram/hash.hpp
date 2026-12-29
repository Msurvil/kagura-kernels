// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace engram {

enum class HashBackend { automatic, scalar, avx2 };
[[nodiscard]] bool avx2_available() noexcept;

using HeadValues = std::array<std::uint64_t, 8>;

struct OrderHashes {
    HeadValues hashes{};
    HeadValues rows{};
};

struct HashFrame {
    // Valid orders are 2 through max_order, or none when max_order is 0.
    std::size_t max_order{};
    std::array<OrderHashes, 3> orders{};

    [[nodiscard]] const OrderHashes& order(std::size_t n) const noexcept {
        return orders[n - 2];
    }
};

namespace detail {
struct RollingState {
    HeadValues initial{};
    HeadValues factor{};
    std::array<HeadValues, 4> suffix{};
};
} // namespace detail

class RollingHasher {
public:
    explicit RollingHasher(std::uint64_t table_rows, std::size_t heads = 4,
                           HashBackend backend = HashBackend::automatic, std::uint64_t seed = 0);

    // The returned frame is owned by the hasher until the next operation.
    [[nodiscard]] const HashFrame& push(std::int32_t token) noexcept;
    [[nodiscard]] const HashFrame& hash_window(std::span<const std::int32_t> tokens) noexcept;
    void reset() noexcept;
    [[nodiscard]] std::size_t heads() const noexcept { return heads_; }
    [[nodiscard]] HashBackend backend() const noexcept { return backend_; }

private:
    using Kernel = void (*)(detail::RollingState&, HashFrame&, std::uint32_t,
                            std::size_t, std::size_t) noexcept;
    detail::RollingState state_{};
    HashFrame frame_{};
    std::size_t length_{};
    std::uint64_t table_rows_;
    std::size_t heads_;
    HashBackend backend_;
    Kernel kernel_;
};

} // namespace engram

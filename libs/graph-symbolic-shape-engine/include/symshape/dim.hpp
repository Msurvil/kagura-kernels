#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace symshape {

using Int = std::int64_t;
inline constexpr std::size_t no_axis = static_cast<std::size_t>(-1);

enum class Error {
    none, overflow, non_affine, zero_divisor, invalid_binding,
    negative_extent, rank_limit, incompatible
};

template<class T>
struct [[nodiscard]] Result {
    T value{};
    Error error{Error::none};
    std::size_t axis{no_axis};

    constexpr explicit operator bool() const noexcept { return error == Error::none; }
};

struct Bindings {
    Int b{}, s{}, h{};
    constexpr bool valid() const noexcept { return b >= 0 && s >= 0 && h >= 0; }
};

// The unique coefficient tuple represents b*B + s*S + h*H + offset.
class Dim {
public:
    constexpr Dim(Int offset = 0) noexcept : terms_{0, 0, 0, offset} {}
    constexpr Dim(Int b, Int s, Int h, Int offset) noexcept : terms_{b, s, h, offset} {}

    constexpr Error error() const noexcept { return error_; }
    constexpr auto coefficients() const noexcept { return terms_; }
    constexpr Int offset() const noexcept { return terms_[3]; }
    constexpr bool is_constant() const noexcept {
        return error_ == Error::none && !terms_[0] && !terms_[1] && !terms_[2];
    }
    constexpr bool operator==(const Dim&) const noexcept = default;

    Result<Int> resolve(Bindings values) const noexcept;

    friend Dim operator+(Dim lhs, Dim rhs) noexcept;
    friend Dim operator-(Dim lhs, Dim rhs) noexcept;
    friend Dim operator-(Dim expr) noexcept { return Dim{} - expr; }
    friend Dim operator*(Dim lhs, Dim rhs) noexcept;
    // Only exact division of all four terms stays in the integer affine domain.
    friend Dim operator/(Dim expr, Int divisor) noexcept;

private:
    explicit constexpr Dim(Error error) noexcept : error_(error) {}
    std::array<Int, 4> terms_{};
    Error error_{Error::none};
};

inline constexpr Dim B{1, 0, 0, 0};
inline constexpr Dim S{0, 1, 0, 0};
inline constexpr Dim H{0, 0, 1, 0};

} // namespace symshape

#include <symshape/shape.hpp>

#include <limits>
#include <numeric>

namespace symshape {

Result<std::uint64_t> ResolvedShape::elements() const noexcept {
    // A zero anywhere gives empty storage even if an earlier prefix overflows.
    for (Int extent : extents())
        if (extent == 0) return {0};

    std::uint64_t count = 1;
    for (std::size_t i = 0; i < rank_; ++i) {
        const auto extent = static_cast<std::uint64_t>(dims_[i]);
        if (count > (std::numeric_limits<std::uint64_t>::max)() / extent)
            return {0, Error::overflow, i};
        count *= extent;
    }
    return {count};
}

Result<ResolvedShape> resolve(ShapeView shape, Bindings values) noexcept {
    if (shape.size() > max_rank) return {{}, Error::rank_limit};
    if (!values.valid()) return {{}, Error::invalid_binding};
    ResolvedShape result;
    for (const Dim& dim : shape) {
        const auto extent = dim.resolve(values);
        if (!extent) return {{}, extent.error, result.rank_};
        result.dims_[result.rank_++] = extent.value;
    }
    return {result};
}

namespace {

Error validate(const Dim& dim) noexcept {
    if (dim.is_constant() && dim.offset() < 0) return Error::negative_extent;
    return dim.error();
}

Dim aligned(ShapeView input, std::size_t rank, std::size_t i) noexcept {
    const std::size_t padding = rank - input.size();
    return i < padding ? Dim{1} : input[i - padding];
}

// Unsigned subtraction also covers the distance between INT64_MIN and INT64_MAX.
std::uint64_t distance(Int a, Int b) noexcept {
    const auto u = static_cast<std::uint64_t>(a), v = static_cast<std::uint64_t>(b);
    return a > b ? u - v : v - u;
}

// Equality requires a coefficient that can close the gap with nonnegative
// bindings. Every attainable change is a multiple of the common stride.
bool may_equal(const Dim& lhs, const Dim& rhs) noexcept {
    const auto a = lhs.coefficients(), b = rhs.coefficients();
    if (a[3] == b[3]) return true;
    bool can_close = false;
    std::uint64_t stride = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        if (a[3] > b[3] ? a[i] < b[i] : a[i] > b[i]) can_close = true;
        stride = std::gcd(stride, distance(a[i], b[i]));
    }
    return can_close && distance(a[3], b[3]) % stride == 0;
}

} // namespace

Result<BroadcastPlan> broadcast(ShapeView lhs, ShapeView rhs) noexcept {
    const auto rank = lhs.size() > rhs.size() ? lhs.size() : rhs.size();
    if (rank > max_rank) return {{}, Error::rank_limit};
    BroadcastPlan plan;
    plan.rank_ = rank;
    for (std::size_t i = 0; i < rank; ++i) {
        const Dim a = aligned(lhs, rank, i);
        const Dim b = aligned(rhs, rank, i);
        if (const Error e = validate(a); e != Error::none) return {{}, e, i};
        if (const Error e = validate(b); e != Error::none) return {{}, e, i};

        if (a == b || b == 1) plan.axes_[i] = {a};
        else if (a == 1) plan.axes_[i] = {b};
        else {
            const bool a_unit = may_equal(a, 1), b_unit = may_equal(b, 1);
            if (!a_unit && !b_unit && !may_equal(a, b))
                return {{}, Error::incompatible, i};
            if (b.is_constant() || (a_unit && !b_unit))
                plan.axes_[i] = {b, a, BroadcastRule::check};
            else if (!a_unit)
                plan.axes_[i] = {a, b, BroadcastRule::check};
            else
                plan.axes_[i] = {a, b, BroadcastRule::select};
        }
    }
    return {plan};
}

Result<ResolvedShape> BroadcastPlan::resolve(Bindings values) const noexcept {
    if (!values.valid()) return {{}, Error::invalid_binding};
    ResolvedShape result;
    for (std::size_t i = 0; i < rank_; ++i) {
        const auto& axis = axes_[i];
        const auto a = axis.candidate.resolve(values);
        if (!a) return {{}, a.error, i};
        Int extent = a.value;
        if (axis.guarded()) {
            const auto b = axis.other.resolve(values);
            if (!b) return {{}, b.error, i};
            if (extent == 1) extent = b.value;
            else if (b.value != 1 && extent != b.value) return {{}, Error::incompatible, i};
        }
        result.dims_[result.rank_++] = extent;
    }
    return {result};
}

} // namespace symshape

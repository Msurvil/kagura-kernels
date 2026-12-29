// SPDX-License-Identifier: MIT
#include <tensor_shape_broadcast/tensor_layout.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <string_view>

namespace {
using namespace tsb;

int trial = -1;

[[noreturn]] void fail(const char* test, int line) {
    std::fprintf(stderr, "line %d, trial %d: %s\n", line, trial, test);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)
#define ERROR(expr, code) CHECK((expr).error() == ErrorCode::code)

template<class T>
T require(const Expected<T>& x, int line) {
    if (!x) {
        std::fprintf(stderr, "ErrorCode %d\n", static_cast<int>(x.error()));
        fail("expected success", line);
    }
    return *x;
}

#define OK(expr) require((expr), __LINE__)

static_assert(std::is_trivially_copyable_v<TensorLayout>);
static_assert(make_contiguous({3, 2}, 4)->slice(0, {}, {}, -1)->offset_bytes({2, 1}).value() == 4);
static_assert(make_contiguous({4, 2}, 4)->reshape({-1, 4})->shape[0] == 2);
constexpr index_t sample_shape[] = {3, 4};
static_assert(make_contiguous(sample_shape, 8)->element_offset({-1, -1}).value() == 11);

void same_shape(const Shape& a, const Shape& b) {
    CHECK(a.rank == b.rank);
    for (std::size_t i = 0; i < a.rank; ++i) CHECK(a[i] == b[i]);
}

// Reference calculations only operate on small shapes.
index_t elements(const Shape& s) {
    index_t n = 1;
    for (std::size_t i = 0; i < s.rank; ++i) n *= s[i];
    return n;
}

Shape coordinates(Shape s, index_t flat) {
    for (auto i = s.rank; i-- > 0;) {
        const auto extent = s[i];
        s.dims[i] = flat % extent;
        flat /= extent;
    }
    return s;
}

index_t flatten(const Shape& s, const Shape& coord) {
    index_t flat = 0;
    for (std::size_t i = 0; i < s.rank; ++i) flat = flat * s[i] + coord[i];
    return flat;
}

template<class Reference>
void verify(const TensorLayout& t, const Shape& s, Reference reference) {
    same_shape(t.extents(), s);
    const index_t n = elements(s);
    CHECK(OK(t.numel()) == n);
    index_t low = 0, high = 0;
    for (index_t f = 0; f < n; ++f) {
        const auto coord = coordinates(s, f);
        const index_t expected = reference(coord, f);
        CHECK(OK(t.offset_bytes(coord)) == expected);
        CHECK(OK(t.element_offset(coord)) == expected / t.elem_size);
        if (f == 0 || expected < low) low = expected;
        if (f == 0 || expected > high) high = expected;
    }
    CHECK(OK(t.span_bytes()) == (n ? high - low + t.elem_size : 0));
}

// Enumerate selected indices without using the library's length formula.
using Bound = std::optional<index_t>;
struct Selection {
    index_t count{};
    Dimensions indices{};
};

Selection select_indices(index_t n, Bound start, Bound stop, index_t step) {
    Selection result;
    if (start && *start < 0) *start += n;
    if (stop && *stop < 0) *stop += n;
    if (step > 0) {
        const auto begin = std::max<index_t>(0, start.value_or(0));
        for (auto j = begin; j < n && j < stop.value_or(n); j += step)
            result.indices[static_cast<std::size_t>(result.count++)] = j;
    } else {
        const auto begin = std::min(n - 1, start.value_or(n - 1));
        for (auto j = begin; j >= 0 && j > stop.value_or(-1); j += step)
            result.indices[static_cast<std::size_t>(result.count++)] = j;
    }
    return result;
}

void views() {
    const auto scalar = OK(make_contiguous({}, 8));
    CHECK(scalar.rank == 0 && scalar.is_contiguous() && !scalar.is_broadcasted());
    CHECK(OK(scalar.numel()) == 1 && OK(scalar.span_bytes()) == 8);
    CHECK(OK(scalar.offset_bytes({})) == 0);
    ERROR(scalar.slice(-1), InvalidAxis);
    const auto t = OK(make_contiguous({2, 3, 5}, 4));
    CHECK(t.strides[0] == 60 && t.strides[1] == 20 && t.strides[2] == 4);
    CHECK(t.is_contiguous() && !t.is_broadcasted());
    CHECK(OK(t.offset_bytes({-1, -2, -3})) == 88);
    ERROR(t.offset_bytes({0, 3, 2}), InvalidIndex);
    ERROR(t.offset_bytes({0, -4, 2}), InvalidIndex);
    ERROR(t.offset_bytes({1, 2}), InvalidIndex);
    ERROR(t.slice(0, 0, 2, 0), InvalidStep);
    ERROR(t.slice(-4), InvalidAxis);
    ERROR(t.transpose(3, -1), InvalidAxis);
    ERROR(t.permute({0, 0, 1}), InvalidPermutation);
    ERROR(t.permute({1, 0, -2}), InvalidPermutation);
    ERROR(t.permute({1, 0, 3}), InvalidPermutation);
    ERROR(t.permute({0, 1}), InvalidPermutation);

    const auto rev = OK(t.slice(-1, -1, {}, -2));
    CHECK(!rev.is_contiguous() && rev.byte_offset == 16 && rev.strides[2] == -8);
    const auto p = OK(rev.permute({-1, 0, 1}));
    verify(p, {3, 2, 3}, [](const Shape& c, index_t) {
        return 4 * (15 * c[1] + 5 * c[2] + 4 - 2 * c[0]);
    });
    const auto swapped = OK(p.transpose(-3, -2));
    verify(swapped, {2, 3, 3}, [](const Shape& c, index_t) {
        return 4 * (15 * c[0] + 5 * c[2] + 4 - 2 * c[1]);
    });
    const auto ones = OK(OK(swapped.unsqueeze(-1)).unsqueeze(0));
    same_shape(ones.extents(), {1, 2, 3, 3, 1});
    same_shape(OK(ones.squeeze(-1)).extents(), {1, 2, 3, 3});
    const auto squeezed = OK(ones.squeeze());
    verify(squeezed, swapped.extents(), [&](const Shape& c, index_t) {
        return OK(swapped.offset_bytes(c));
    });
    ERROR(ones.squeeze(2), NotSingleton);
    ERROR(ones.squeeze(-6), InvalidAxis);
    ERROR(t.unsqueeze(4), InvalidAxis);
    CHECK(OK(OK(t.unsqueeze(1)).transpose(0, 1)).is_contiguous());
    const auto eight = OK(make_contiguous({2, 2, 2, 2, 2, 2, 2, 2}, 1));
    CHECK(OK(eight.offset_bytes({1, 1, 1, 1, 1, 1, 1, 1})) == 255);
    ERROR(eight.unsqueeze(0), RankExceeded);

    const std::array<Bound, 10> bounds{{{}, -12, -5, -2, -1, 0, 1, 3, 6, 12}};
    for (index_t n = 0; n <= 7; ++n) {
        const auto base = OK(make_contiguous({2, n, 3}, 2));
        for (auto begin : bounds) for (auto end : bounds) for (auto step : {-4, -2, -1, 1, 2, 4}) {
            const auto selected = select_indices(n, begin, end, step);
            const auto cut = OK(base.slice(1, begin, end, step));
            verify(cut, {2, selected.count, 3}, [&](const Shape& c, index_t) {
                const auto j = selected.indices[static_cast<std::size_t>(c[1])];
                return 2 * ((c[0] * n + j) * 3 + c[2]);
            });
        }
    }
}

void broadcast() {
    same_shape(OK(broadcast_shapes({2, 1, 0}, {4, 1})), {2, 4, 0});
    same_shape(OK(broadcast_shapes({{2, 1, 1}, {4, 1}, {7}, {}})), {2, 4, 7});
    same_shape(OK(broadcast_shapes({}, {})), {});
    ERROR(broadcast_shapes({2, 3}, {2}), IncompatibleBroadcast);
    ERROR(broadcast_shapes({0}, {2}), IncompatibleBroadcast);
    ERROR(broadcast_shapes({-1}, {1}), InvalidExtent);
    const auto a = OK(make_contiguous({2, 1, 3, 1}, 4));
    const auto b = OK(make_contiguous({4, 1, 5}, 2));
    const auto c = OK(OK(make_contiguous({3, 1}, 4)).slice(0, {}, {}, -1));
    const auto scalar = OK(make_contiguous({}, 8));
    const auto all = OK(broadcast_layouts(a, b, c, scalar));
    const Shape target{2, 4, 3, 5};
    for (const auto& t : all) CHECK(t.is_broadcasted() && !t.is_contiguous());
    verify(all[0], target, [](const Shape& q, index_t) { return 4 * (q[0] * 3 + q[2]); });
    verify(all[1], target, [](const Shape& q, index_t) { return 2 * (q[1] * 5 + q[3]); });
    verify(all[2], target, [](const Shape& q, index_t) { return 4 * (2 - q[2]); });
    verify(all[3], target, [](const Shape&, index_t) { return 0; });
    CHECK(all[0].strides[1] == 0 && all[0].strides[3] == 0);
    CHECK(all[1].strides[0] == 0 && all[1].strides[2] == 0);
    CHECK(!OK(a.broadcast_to(a.extents())).is_broadcasted());
    CHECK(!OK(scalar.broadcast_to({1, 1})).is_broadcasted());
    const auto empty = OK(broadcast_to(a, {2, 0, 3, 1}));
    CHECK(OK(empty.span_bytes()) == 0 && empty.is_contiguous());
    ERROR(empty.offset_bytes({0, 0, 0, 0}), InvalidIndex);
    ERROR(empty.broadcast_to({2, 1, 3, 1}), IncompatibleBroadcast);
    ERROR(broadcast_to(a, {2, 1, 2, 1}), IncompatibleBroadcast);
    ERROR(b.broadcast_to({1, 5}), IncompatibleBroadcast);
}

void reshape() {
    const auto base = OK(make_contiguous({2, 3, 8}, 4));
    const auto even = OK(base.slice(-1, 0, {}, 2));
    CHECK(!even.is_contiguous());
    verify(OK(even.reshape({4, -1})), {4, 6}, [](const Shape&, index_t f) { return 8 * f; });
    const auto rows = OK(base.slice(-1, 1, 5));
    verify(OK(rows.reshape({6, 1, 2, 2})), {6, 1, 2, 2}, [](const Shape&, index_t f) {
        return 4 * (1 + (f / 4) * 8 + f % 4);
    });
    ERROR(rows.reshape({2, 12}), NonContiguousReshape);
    ERROR(rows.reshape({24}), NonContiguousReshape);
    const auto transpose = OK(base.transpose(0, 1));
    verify(OK(transpose.reshape({3, 2, 4, 2})), {3, 2, 4, 2}, [](const Shape& c, index_t) {
        return 4 * (24 * c[1] + 8 * c[0] + 2 * c[2] + c[3]);
    });
    ERROR(transpose.reshape({6, 8}), NonContiguousReshape);
    const auto rev = OK(OK(base.reshape({-1})).slice(0, {}, {}, -1));
    verify(OK(rev.reshape({6, 8})), {6, 8}, [](const Shape&, index_t f) { return 4 * (47 - f); });
    const auto repeat = OK(OK(make_contiguous({1, 6}, 2)).broadcast_to({5, 6}));
    verify(OK(repeat.reshape({5, 2, 3})), {5, 2, 3}, [](const Shape&, index_t f) {
        return 2 * (f % 6);
    });
    ERROR(repeat.reshape({30}), NonContiguousReshape);
    const auto empty = OK(base.slice(0, 1, 0));
    same_shape(OK(empty.reshape({4, -1})).extents(), {4, 0});
    CHECK(OK(empty.reshape({0, 3, 7})).is_contiguous());
    ERROR(empty.reshape({0, -1}), ShapeMismatch);
    CHECK(OK(OK(make_contiguous({1, 1}, 4)).reshape({})).rank == 0);
    ERROR(base.reshape({9, -1}), ShapeMismatch);
    ERROR(base.reshape({7}), ShapeMismatch);
    ERROR(base.reshape({-1, -1}), InvalidExtent);
    ERROR(base.reshape({-2, 2}), InvalidExtent);
}

// Count mandatory loop boundaries by observing single-axis address increments.
template<std::size_t N>
std::size_t minimum_rank(const std::array<TensorLayout, N>& inputs) {
    const auto s = inputs[0].extents();
    if (elements(s) == 0) return 1;
    std::size_t result = 0;
    std::array<index_t, N> inner{};
    for (auto i = s.rank; i-- > 0;) {
        if (s[i] == 1) continue;
        auto unit = coordinates(s, 0);
        unit.dims[i] = 1;
        bool boundary = result == 0;
        for (std::size_t j = 0; j < N; ++j) {
            const auto delta = OK(inputs[j].offset_bytes(unit)) - inputs[j].byte_offset;
            boundary |= inner[j] != delta;
            inner[j] = delta * s[i];
        }
        result += boundary;
    }
    return result;
}

template<std::size_t N>
void verify_coalesced(const std::array<TensorLayout, N>& inputs,
                      const std::array<TensorLayout, N>& outputs) {
    const auto before = inputs[0].extents();
    const auto after = outputs[0].extents();
    CHECK(after.rank == minimum_rank(inputs));
    CHECK(elements(before) == elements(after));
    for (std::size_t j = 0; j < N; ++j) {
        same_shape(outputs[j].extents(), after);
        CHECK(inputs[j].elem_size == outputs[j].elem_size);
        CHECK(inputs[j].byte_offset == outputs[j].byte_offset);
    }
    for (index_t f = 0; f < elements(before); ++f) {
        const auto a = coordinates(before, f);
        const auto b = coordinates(after, f);
        std::array<index_t, N> original{}, collapsed{};
        for (std::size_t j = 0; j < N; ++j) {
            original[j] = OK(inputs[j].offset_bytes(a));
            collapsed[j] = OK(outputs[j].offset_bytes(b));
        }
        CHECK(original == collapsed);
    }
}

void coalesce() {
    const auto out = OK(make_contiguous({2, 3, 1, 4, 5, 2}, 4));
    const auto a = OK(OK(make_contiguous({2, 3, 1, 1, 1, 1}, 2)).broadcast_to(out.extents()));
    const auto b = OK(OK(make_contiguous({4, 5, 2}, 4)).broadcast_to(out.extents()));
    const auto scalar = OK(OK(make_contiguous({}, 1)).broadcast_to(out.extents()));
    const auto plan = OK(coalesce_dims(a, b, out));
    same_shape(plan[0].extents(), {6, 40});
    verify_coalesced(std::array{a, b, out}, plan);
    verify_coalesced(std::array{a, b, out, scalar}, OK(coalesce_dims(a, b, out, scalar)));
    verify_coalesced(std::array{scalar}, OK(coalesce_dims(scalar)));
    auto rev = out;
    for (std::size_t i = 0; i < rev.rank; ++i)
        rev = OK(rev.slice(static_cast<index_t>(i), {}, {}, -1));
    const auto pair = OK(coalesce_dims(out, rev));
    CHECK(pair[1].rank == 1 && pair[1].strides[0] == -4);
    verify_coalesced(std::array{out, rev}, pair);
    const auto transposed = OK(out.transpose(0, 1));
    verify_coalesced(std::array{transposed}, OK(coalesce_dims(transposed)));
    ERROR(coalesce_dims(out, transposed), ShapeMismatch);
    const auto empty = OK(make_contiguous({2, 0, 5}, 4));
    const auto single = OK(make_contiguous({1, 1, 1}, 4));
    verify_coalesced(std::array{empty}, OK(coalesce_dims(empty)));
    verify_coalesced(std::array{single}, OK(coalesce_dims(single)));
    ERROR(coalesce_dims(out, empty), ShapeMismatch);
}

void overflow() {
    constexpr auto hi = std::numeric_limits<index_t>::max();
    constexpr auto lo = std::numeric_limits<index_t>::min();
    const Shape excessive{1, 2, 3, 4, 5, 6, 7, 8, 9};
    ERROR(make_contiguous(excessive, 1), RankExceeded);
    ERROR(make_contiguous({0, -2}, 1), InvalidExtent);
    ERROR(make_contiguous({1}, 0), InvalidElementSize);
    ERROR(make_contiguous({1}, -4), InvalidElementSize);
    ERROR(make_contiguous({hi, 2}, 1), Overflow);
    ERROR(make_contiguous({hi / 4 + 1}, 4), Overflow);
    ERROR(broadcast_shapes({hi, 1}, {2}), Overflow);
    const auto empty = OK(make_contiguous({hi, hi, 0}, 8));
    CHECK(OK(empty.numel()) == 0 && OK(empty.span_bytes()) == 0);
    CHECK(OK(coalesce_dims(empty))[0].shape[0] == 0);
    same_shape(OK(empty.reshape({hi, hi, -1})).extents(), {hi, hi, 0});
    auto manual = TensorLayout{2, {hi, 2}, {0, 0}, 0, 1};
    ERROR(manual.numel(), Overflow);
    ERROR(manual.span_bytes(), Overflow);
    ERROR(manual.offset_bytes({0, 0}), Overflow);
    manual.rank = MAX_RANK + 1;
    ERROR(manual.numel(), RankExceeded);
    ERROR(manual.slice(0), RankExceeded);
    ERROR(manual.offset_bytes({}), RankExceeded);
    ERROR(coalesce_dims(manual), RankExceeded);
    manual = TensorLayout{1, {3}, {hi / 2 + 1}, 0, 1};
    ERROR(manual.span_bytes(), Overflow);
    ERROR(manual.offset_bytes({2}), Overflow);
    manual = TensorLayout{1, {2}, {1}, hi - 1, 1};
    ERROR(manual.span_bytes(), Overflow);
    ERROR(manual.offset_bytes({1}), Overflow);
    manual = TensorLayout{1, {2}, {hi}, 3, 1};
    ERROR(manual.span_bytes(), Overflow);
    manual = TensorLayout{1, {3}, {lo}, hi - 1, 1};
    ERROR(manual.span_bytes(), Overflow);
    manual = TensorLayout{1, {2}, {-4}, 3, 4};
    ERROR(manual.span_bytes(), InvalidOffset);
    ERROR(manual.offset_bytes({1}), InvalidOffset);
    manual = TensorLayout{1, {2}, {5}, 0, 4};
    CHECK(OK(manual.offset_bytes({1})) == 5);
    ERROR(manual.element_offset({1}), InvalidOffset);
    ERROR(manual.element_offset({2}), InvalidIndex);
    manual = TensorLayout{2, {2, 2}, {0, hi - 1}, 0, 1};
    CHECK(OK(manual.span_bytes()) == hi);
    CHECK(OK(coalesce_dims(manual))[0].rank == 2);
    CHECK(OK(manual.unsqueeze(1)).strides[1] == 1);
    CHECK(OK(manual.reshape({2, 1, 2})).strides[1] == 1);
    manual = TensorLayout{0, {}, {}, -1, 4};
    ERROR(manual.span_bytes(), InvalidOffset);
    const auto bytes = OK(make_contiguous({hi}, 1));
    CHECK(OK(bytes.span_bytes()) == hi);
    CHECK(OK(bytes.offset_bytes({-1})) == hi - 1);
    ERROR(bytes.offset_bytes({lo}), InvalidIndex);
    const auto backwards = OK(bytes.slice(0, hi, lo, -1));
    CHECK(OK(backwards.numel()) == hi && OK(backwards.span_bytes()) == hi);
    CHECK(OK(backwards.offset_bytes({hi - 1})) == 0);
    CHECK(OK(bytes.slice(0, lo, hi, 1)).is_contiguous());
    CHECK(OK(bytes.slice(0, {}, {}, lo)).strides[0] == lo);
    ERROR(OK(bytes.slice(0, {}, {}, lo)).slice(0, {}, {}, -1), Overflow);
    ERROR(backwards.slice(0, {}, {}, lo), Overflow);
    ERROR(bytes.broadcast_to({2, hi}), Overflow);
    ERROR(bytes.reshape({hi, 2}), Overflow);
    ERROR(bytes.reshape(excessive), RankExceeded);
    ERROR(bytes.transpose(lo, hi), InvalidAxis);
    const auto words = OK(make_contiguous({3}, 8));
    ERROR(words.slice(0, {}, {}, hi), Overflow);
    ERROR(words.slice(0, {}, {}, lo), Overflow);
}

// Independent reshape oracle. The address of each unit coordinate determines
// the only possible stride for that axis. Check the resulting affine map.
using Addresses = std::array<index_t, 243>;

bool affine(const Addresses& addresses, const Shape& target) {
    const auto count = elements(target);
    if (count == 0) return true;
    Dimensions increments{};
    index_t pitch = 1;
    for (auto i = target.rank; i-- > 0;) {
        if (target[i] > 1)
            increments[i] = addresses[static_cast<std::size_t>(pitch)] - addresses[0];
        pitch *= target[i];
    }
    for (index_t f = 0; f < count; ++f) {
        const auto coord = coordinates(target, f);
        auto expected = addresses[0];
        for (std::size_t i = 0; i < target.rank; ++i) expected += coord[i] * increments[i];
        if (addresses[static_cast<std::size_t>(f)] != expected) return false;
    }
    return true;
}

void fuzz() {
    std::mt19937 rng(0x5eedb17u);
    auto pick = [&](std::size_t range) -> std::size_t { return rng() % range; };
    auto extent = [&]() { return static_cast<index_t>(1 + pick(3)); };
    auto bound = [&]() -> Bound {
        if (pick(2)) return {};
        return static_cast<index_t>(pick(11)) - 5;
    };

    for (trial = 0; trial < 20000; ++trial) {
        Shape original;
        original.rank = 1 + pick(5);
        for (std::size_t i = 0; i < original.rank; ++i) original.dims[i] = extent();
        const auto size = index_t{1} << pick(4);
        const auto base = OK(make_contiguous(original, size));
        const auto axis = pick(original.rank);
        const auto start = bound(), stop = bound();
        const auto step = (pick(2) ? -1 : 1) * extent();
        const auto selected = select_indices(original[axis], start, stop, step);
        const auto sliced = OK(base.slice(static_cast<index_t>(axis), start, stop, step));
        Shape order;
        order.rank = original.rank;
        for (std::size_t i = 0; i < order.rank; ++i) {
            order.dims[i] = static_cast<index_t>(i);
            std::swap(order.dims[i], order.dims[pick(i + 1)]);
        }

        Shape target, other;
        target.rank = other.rank = order.rank;
        for (std::size_t i = 0; i < order.rank; ++i) {
            const auto src = static_cast<std::size_t>(order[i]);
            const auto n = src == axis ? selected.count : original[src];
            target.dims[i] = n == 1 && pick(2) ? extent() : n;
            other.dims[i] = pick(2) ? target[i] : 1;
        }
        const auto view = OK(OK(sliced.permute(order)).broadcast_to(target));
        Addresses addresses{};
        verify(view, target, [&](const Shape& c, index_t f) {
            auto src = original;
            for (std::size_t i = 0; i < order.rank; ++i) {
                const auto j = static_cast<std::size_t>(order[i]);
                if (j == axis) {
                    const auto k = selected.count == 1 ? 0 : c[i];
                    src.dims[j] = selected.indices[static_cast<std::size_t>(k)];
                } else {
                    src.dims[j] = original[j] == 1 ? 0 : c[i];
                }
            }
            const auto address = flatten(original, src) * size;
            addresses[static_cast<std::size_t>(f)] = address;
            return address;
        });

        const auto n = elements(target);
        Shape requested{n};
        switch (pick(4)) {
        case 0: requested = target; break;
        case 1: {
            auto factor = extent();
            if (n % factor != 0) factor = 1;
            requested = Shape{n / factor, 1, factor};
            break;
        }
        case 2: {
            requested = target;
            for (std::size_t i = 0; i < target.rank; ++i)
                std::swap(requested.dims[i], requested.dims[pick(i + 1)]);
            break;
        }
        default: break;
        }
        const auto result = view.reshape(requested);
        if (affine(addresses, requested)) {
            verify(OK(result), requested, [&](const Shape&, index_t f) {
                return addresses[static_cast<std::size_t>(f)];
            });
        } else {
            ERROR(result, NonContiguousReshape);
        }

        const auto inputs = OK(broadcast_layouts(view, OK(make_contiguous(other, 2)),
                                                  OK(make_contiguous(view.extents(), 4))));
        verify_coalesced(inputs, OK(coalesce_dims(inputs)));
    }
    std::puts("20000 randomized transform cases passed");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view suite = argv[1];
    if (suite == "views") views();
    else if (suite == "broadcast") broadcast();
    else if (suite == "reshape") reshape();
    else if (suite == "coalesce") coalesce();
    else if (suite == "overflow") overflow();
    else if (suite == "fuzz") fuzz();
    else return 2;
    return 0;
}

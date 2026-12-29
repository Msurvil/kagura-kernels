#include "data.hpp"

#include <algorithm>
#include <string_view>

namespace {

using namespace mhc;
using sample::Data;
using sample::compare;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

constexpr auto b = bf16::from_float;
static_assert(b(1.0f).bits == 0x3f80 && b(-2.0f).to_float() == -2.0f);
static_assert(b(-0.0f).bits == 0x8000 && b(0x1.01p0f).bits == 0x3f80);

void conversions() {
    for (std::uint32_t top = 0; top < 65536; ++top) {
        const bf16 x{static_cast<std::uint16_t>(top)};
        CHECK(std::bit_cast<std::uint32_t>(x.to_float()) == (top << 16));
        // Independently check both sides of every BF16 midpoint.
        for (auto tail : {0U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU}) {
            const auto bits = (top << 16) | tail;
            const bool nan = (bits & 0x7fffffffU) > 0x7f800000U;
            const bool up = tail > 0x8000 || (tail == 0x8000 && top % 2 == 1);
            const auto expected = nan ? 0x7fffU : top + up;
            CHECK(b(std::bit_cast<float>(bits)).bits == expected);
        }
    }
}

void parity(Data& data, bool use_mix) {
    auto op = data.views().layer();
    if (!use_mix) op.mix = {};
    CHECK(split(op, data.views().scratch));
    op.output = data.odd;
    CHECK(fused(op));
    compare(data.odd, data.even);
}

void all_shapes() {
    for (int m = 1; m <= max_tokens; ++m) {
        Data d(m);
        parity(d, true);
        parity(d, false);
    }
}

void rounding() {
    Data d(1);
    std::fill(d.residual.begin(), d.residual.end(), b(-1.0f));
    std::fill(d.routed.begin(), d.routed.end(), b(1.0f));
    std::fill(d.shared.begin(), d.shared.end(), b(0.0f));
    d.shared[0] = b(0x1p-8f);
    d.shared[1] = b(0x1.8p-7f);
    d.post = {1.0f, 0x1.01p0f, 0x1.03p0f, -1.0f};
    parity(d, false);
    CHECK(d.sum[0] == b(1.0f));
    CHECK(d.sum[1] == b(1.015625f));
    CHECK(d.odd[0] == b(0.0f));
    CHECK(d.odd[1] == b(0.015625f));
    CHECK(d.expanded[hidden + 2] == b(1.0f));
    CHECK(d.odd[hidden + 2] == b(0.0f));
    CHECK(d.odd[2 * hidden + 2] == b(0.015625f));
    CHECK(d.odd[4 * hidden - 1] == b(-2.0f));
}

void ordered_fma() {
    Data d(1);
    std::fill(d.mix.begin(), d.mix.end(), 0.0f);
    std::fill(d.post.begin(), d.post.end(), 0.0f);
    d.residual[0] = b(1.0f);
    d.residual[hidden] = b(0x1.02p0f);
    d.mix[0] = -0x1.020002p0f;
    d.mix[1] = 0x1.000002p0f;
    // The second product has a low bit that an unfused multiply would lose.
    parity(d, true);
    CHECK(d.odd[0] == b(0x1p-30f));
}

void layout() {
    Data d(max_tokens);
    std::fill(d.mix.begin(), d.mix.end(), 0.0f);
    for (int t = 0; t < d.m; ++t) {
        for (int s = 0; s < streams; ++s) {
            const int row = t * streams + s;
            d.mix[row * streams + (s + 1) % streams] = 1.0f;
            d.post[row] = static_cast<float>(s + 1);
            for (int h = 0; h < hidden; ++h) {
                d.residual[row * hidden + h] = b(static_cast<float>(row));
                d.routed[t * hidden + h] = b(static_cast<float>(h % 9));
                d.shared[t * hidden + h] = b(static_cast<float>(t - 2));
            }
        }
    }
    parity(d, true);
    for (int row = 0; row < d.m * streams; ++row) {
        const int t = row / streams;
        const int s = row % streams;
        for (int h = 0; h < hidden; ++h) {
            const int expected = t * streams + (s + 1) % streams + (s + 1) * (h % 9 + t - 2);
            CHECK(d.odd[row * hidden + h] == b(static_cast<float>(expected)));
        }
    }
}

void specials() {
    Data d(2);
    sample::edge_inputs(d);
    parity(d, true);
    parity(d, false);
    CHECK(d.odd[0].bits == 0);
    CHECK(d.odd[2].bits == 2); // subnormal + subnormal
    CHECK(d.odd[7].bits == 0x7f80); // overflow
    CHECK(d.odd[10].bits == 0x7fff);
    d.residual[0] = d.shared[0] = d.routed[0] = b(-0.0f);
    parity(d, false);
    CHECK(d.odd[0].bits == 0x8000);
}

void in_place() {
    for (int m = 1; m <= max_tokens; ++m) {
        Data d(m);
        const auto original = d.residual;
        auto op = d.views().layer();
        CHECK(split(op, d.views().scratch));
        CHECK(original == d.residual);
        op.output = d.residual;
        CHECK(fused(op));
        compare(d.residual, d.even);
        std::copy(original.begin(), original.end(), d.residual.begin());
        CHECK(split(op, d.views().scratch));
        compare(d.residual, d.even);
    }
}

void invalid() {
    Data d(2);
    const auto good = d.views().layer();
    const auto scratch = d.views().scratch;
    const auto reject = [&](Operation op) {
        CHECK(!fused(op));
        CHECK(!split(op, scratch));
    };
    for (int m : {-1, 0, max_tokens + 1, std::numeric_limits<int>::max()}) {
        auto op = good;
        op.m = m;
        reject(op);
    }
    reject({});
    const auto truncate = [&]<class T>(T Operation::* field) {
        auto op = good;
        auto& view = op.*field;
        view = view.first(view.size() - 1);
        reject(op);
    };
    truncate(&Operation::residual);
    truncate(&Operation::routed);
    truncate(&Operation::shared);
    truncate(&Operation::post);
    truncate(&Operation::mix);
    truncate(&Operation::output);
    CHECK(!split(good, {scratch.sum.first(scratch.sum.size() - 1), scratch.expanded}));
    CHECK(!split(good, {scratch.sum, scratch.expanded.first(scratch.expanded.size() - 1)}));
    CHECK(std::all_of(d.even.begin(), d.even.end(), [](bf16 x) { return x.bits == 0; }));
    CHECK(std::all_of(d.sum.begin(), d.sum.end(), [](bf16 x) { return x.bits == 0; }));
}

void overlap() {
    Data d(1);
    const auto good = d.views().layer();
    const auto tmp = d.views().scratch;
    auto op = good;
    std::vector<bf16> space(op.output.size() + 1);
    op.output = std::span(space).subspan(1);
    op.residual = space;
    CHECK(!fused(op));
    op.output = space;
    op.residual = std::span(space).subspan(1);
    CHECK(!split(op, tmp));
    op = good;
    op.shared = op.output.last(hidden);
    CHECK(!fused(op));
    CHECK(!split(good, {tmp.expanded.last(hidden), tmp.expanded}));
    CHECK(!split(good, {tmp.sum, good.output}));
    CHECK(!split(good, {d.routed, tmp.expanded}));
    CHECK(!split(good, {tmp.sum, d.residual}));
    op = good;
    op.shared = op.routed; // read-only aliases are legal
    CHECK(fused(op));
}

void guards() {
    Data d(3);
    constexpr bf16 sentinel{0xdead};
    std::vector<bf16> guarded(d.even.size() + 2, sentinel);
    auto op = d.views().layer();
    CHECK(split(op, d.views().scratch));
    op.output = std::span(guarded).subspan(1);
    CHECK(fused(op));
    compare(op.output.first(d.even.size()), d.even);
    CHECK(guarded.front() == sentinel && guarded.back() == sentinel);
}

} // namespace

int main(int argc, char** argv) {
    const struct { std::string_view name; void (*run)(); } tests[] = {
        {"conversions", conversions}, {"all_shapes", all_shapes}, {"rounding", rounding},
        {"ordered_fma", ordered_fma}, {"layout", layout}, {"specials", specials},
        {"in_place", in_place}, {"invalid", invalid}, {"overlap", overlap}, {"guards", guards}
    };
    try {
        for (auto test : tests) {
            if (argc == 2 && test.name == argv[1]) {
                test.run();
                return 0;
            }
        }
        throw std::runtime_error("unknown test name");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

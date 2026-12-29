#include "edges.hpp"

#include <string_view>

namespace {
using namespace sample;

static_assert(e4m3fn(1) == 0x1p-9f && e4m3fn(0xfe) == -448.0f);
static_assert(e8m0(0) == 0x1p-127f && e8m0(254) == 0x1p127f);
static_assert(std::bit_cast<std::uint32_t>(e4m3fn(0x80)) == 0x80000000u);

void test_values() {
    for (unsigned b = 0; b < 256; ++b) {
        const auto v = e4m3fn(static_cast<std::uint8_t>(b));
        const int e = (b >> 3) & 15;
        const int m = b & 7;
        if (e == 15 && m == 7) {
            require(std::isnan(v), "E4M3fn NaN");
        } else {
            const float a = std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9);
            require(std::abs(v) == a && std::signbit(v) == (b >= 128), "E4M3fn value");
        }
    }
}

void test_scales() {
    for (int b = 0; b < 256; ++b) {
        const auto s = e8m0(static_cast<std::uint8_t>(b));
        require(b == 255 ? std::isnan(s) : s == std::ldexp(1.0f, b - 127), "E8M0 value");
    }
}

void test_layout() {
    std::size_t next = 0;
    for (int start = 0; start < intermediate; start += 16) {
        for (int h = 0; h < hidden; ++h) {
            for (int i = start; i < start + 16; ++i) {
                require(down_index(h, i) == next++, "strip ordering");
                require(down_scale_index(h, i) == std::size_t(i / 32 * hidden + h),
                        "scale ordering");
            }
        }
    }
    require(next == elements && down_scale_index(hidden - 1, intermediate - 1) == scales - 1,
            "packed sizes");
}

void rejected(const Problem& p, std::span<float> scratch) {
    require(!reference(p) && !fused(p) && !two_pass(p, scratch), "invalid problem accepted");
}

void test_shapes() {
    Fixture data;
    std::fill(data.y.begin(), data.y.end(), 42.0f);
    auto scratch = std::span{data.scratch}.first(intermediate);
    for (int n : {-1, 0, 9, std::numeric_limits<int>::max()}) {
        auto p = data.problem(1);
        p.tokens = n;
        rejected(p, scratch);
        require(workspace_floats(n) == 0, "invalid workspace size");
    }
    auto p = data.problem(1);
    p.input = p.input.subspan(1);
    rejected(p, scratch);
    p = data.problem(1);
    p.output = data.y;
    rejected(p, scratch);
    p = data.problem(1);
    for (auto* w : {&p.weights.gate, &p.weights.up, &p.weights.down}) {
        const auto original = *w;
        w->values = w->values.first(elements - 1);
        rejected(p, scratch);
        *w = original;
        w->exponents = {};
        rejected(p, scratch);
        *w = original;
    }
    require(!two_pass(p, scratch.subspan(1)) && !two_pass(p, data.scratch), "workspace size");
    require(std::all_of(data.y.begin(), data.y.end(), [](float x){ return x == 42; }),
            "invalid call wrote output");
}

void test_aliases() {
    Fixture data;
    auto p = data.problem(1);
    auto scratch = std::span{data.scratch}.first(intermediate);
    p.input = std::span{data.y}.subspan(hidden - 1, hidden);
    rejected(p, scratch);
    p = data.problem(1);
    require(!two_pass(p, p.output.last(intermediate)), "alias with output");
    require(!two_pass(p, std::span{data.x}.first(intermediate)), "alias with input");
    std::vector<float> buffer(scales / sizeof(float));
    p.weights.down.exponents = {reinterpret_cast<const std::uint8_t*>(buffer.data()), scales};
    require(!two_pass(p, std::span{buffer}.first(intermediate)), "workspace aliases scales");
    p.output = std::span{buffer}.first(hidden);
    rejected(p, scratch);
    p = data.problem(1);
    p.input = std::span{data.y}.subspan(hidden, hidden);
    require(two_pass(p, scratch), "adjacent buffers should be valid");
}

void test_zeros() {
    Fixture data;
    data.randomize();
    std::fill(data.x.begin(), data.x.end(), 0.0f);
    std::fill(data.y.begin(), data.y.end(), 123.0f);
    auto p = data.problem(1);
    auto zero = [](float v){ return v == 0; };
    require(fused(p) && std::all_of(p.output.begin(), p.output.end(), zero), "fused zero input");
    std::fill(p.output.begin(), p.output.end(), 456.0f);
    std::fill(data.scratch.begin(), data.scratch.end(), 123.0f);
    const auto scratch = std::span{data.scratch}.first(intermediate);
    require(two_pass(p, scratch) && std::all_of(p.output.begin(), p.output.end(), zero) &&
            std::all_of(scratch.begin(), scratch.end(), zero), "two-pass zero input");
    require(data.y[hidden] == 123 && data.scratch[intermediate] == 123, "wrote past M");
}

void test_sparse() {
    Fixture data;
    const auto expected = sparse(data);
    const auto p = data.problem(max_tokens);
    require(reference(p), "sparse reference");
    check_sparse(p.output, expected);
    require(fused(p), "sparse fusion");
    check_sparse(p.output, expected);
    require(two_pass(p, data.scratch), "sparse two-pass");
    check_sparse(p.output, expected);
}

void test_nan() {
    Fixture data;
    const auto p = data.problem(1);
    data.down.exponents.back() = 255;
    require(fused(p) && p.output.front() == 0 && std::isnan(p.output.back()), "NaN scale");
    data.down.exponents.back() = 127;
    data.gate.values[hidden - 1] = 0xff;
    require(two_pass(p, std::span{data.scratch}.first(intermediate)) &&
            std::isnan(data.scratch.front()) && std::isnan(p.output.front()), "NaN value");
}

void test_parity() {
    Fixture data;
    data.randomize();
    const auto expected = oracle(data);
    for (int m = 1; m <= max_tokens; ++m) {
        auto p = data.problem(m);
        require(fused(p), "fused launch");
        compare(p.output, expected, "CPU fused");
        require(two_pass(p, std::span{data.scratch}.first(workspace_floats(m))), "two-pass launch");
        compare(p.output, expected, "CPU two-pass");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc == 2 ? argv[1] : "";
        if (name == "e4m3fn") test_values();
        else if (name == "e8m0") test_scales();
        else if (name == "layout") test_layout();
        else if (name == "shapes") test_shapes();
        else if (name == "aliases") test_aliases();
        else if (name == "zeros") test_zeros();
        else if (name == "sparse") test_sparse();
        else if (name == "nan") test_nan();
        else if (name == "parity") test_parity();
        else return 2;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

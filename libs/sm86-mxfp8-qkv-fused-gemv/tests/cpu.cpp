#include "dequant.hpp"
#include "fixture.hpp"

#include <string_view>

namespace {

using namespace mxqkv;
using test::require;

bool same(float a, float b) {
    return (std::isnan(a) && std::isnan(b)) ||
           std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void elements() {
    static_assert(e4m3fn(0x01) == 0x1p-9f && e4m3fn(0x08) == 0x1p-6f);
    static_assert(e4m3fn(0x38) == 1.0f && e4m3fn(0xfe) == -448.0f);
    static_assert(std::bit_cast<std::uint32_t>(e4m3fn(0x80)) == 0x80000000u);
    for (unsigned i = 0; i < 256; ++i) {
        const int mag = i & 127;
        const float expected = mag == 127 ? std::numeric_limits<float>::quiet_NaN() :
            std::ldexp(static_cast<float>((mag & 7) + (mag < 8 ? 0 : 8)),
                       std::max(1, mag >> 3) - 10);
        const float signed_value = i & 128 ? -expected : expected;
        require(same(e4m3fn(static_cast<std::uint8_t>(i)), signed_value), "E4M3fn oracle");
        require(same(detail::element(i | 0xa5c30100u), signed_value), "E4M3fn bit decoder");
    }
}

void scales() {
    require(e8m0(0) == 0x1p-127f && e8m0(1) == 0x1p-126f, "smallest scales");
    require(e8m0(127) == 1.0f && e8m0(254) == 0x1p127f, "unit and largest scales");
    require(std::isnan(e8m0(255)), "NaN scale");
    for (unsigned i = 0; i < 256; ++i) {
        require(same(e8m0(static_cast<std::uint8_t>(i)), detail::scale(i)), "E8M0 bit decoder");
    }
}

void products() {
    for (unsigned s = 0; s < 256; ++s) {
        for (unsigned b = 0; b < 256; ++b) {
            const float expected = e4m3fn(static_cast<std::uint8_t>(b)) *
                                   e8m0(static_cast<std::uint8_t>(s));
            require(same(detail::element(b) * detail::scale(s), expected), "weight product");
        }
    }
}

void invalid() {
    test::Inputs in(max_m);
    test::Outputs out(max_m);
    std::fill(out.q.begin(), out.q.end(), -1.0f);
    std::fill(out.key.begin(), out.key.end(), -2.0f);
    std::fill(out.v.begin(), out.v.end(), -3.0f);
    const auto untouched = out;
    const auto p = in.problem(max_m, out);
    require(p.valid(), "valid spans rejected");
    auto reject = [](const Gemv& bad) {
        require(!bad.valid() && !reference(bad), "invalid input accepted");
    };
    reject({});
    for (int m : {-1, 0, 9, std::numeric_limits<int>::max()}) {
        auto bad = p;
        bad.m = m;
        reject(bad);
    }
    auto shorten = [&](auto member) {
        auto bad = p;
        auto& span = bad.*member;
        span = span.first(span.size() - 1);
        reject(bad);
    };
    shorten(&Gemv::values);
    shorten(&Gemv::scales);
    shorten(&Gemv::x);
    shorten(&Gemv::q);
    shorten(&Gemv::key);
    shorten(&Gemv::v);
    require(out == untouched, "invalid input modified output");
}

void layout() {
    test::Inputs in(max_m);
    test::Outputs out(max_m);
    // Probe both halves of a block, the 32-byte and 512-byte boundaries
    // and the tail. Vary magnitude by row and sign by projection.
    constexpr int cols[] = {0, 15, 16, 31, 32, 511, 512, k - 1};
    for (int t = 0; t < max_m; ++t) {
        in.x[t * k + cols[t]] = static_cast<float>(t + 1);
    }
    for (int r = 0; r < rows; ++r) {
        for (int j : cols) {
            in.values[r * k + j] = static_cast<std::uint8_t>(
                (r >= nq && r < nq + nkv ? 0xb8 : 0x38) + r % 7);
            in.scales[r * blocks_per_row + j / block_size] =
                static_cast<std::uint8_t>(127 + (j / block_size) % 4 + (r >= nq + nkv));
        }
    }
    for (int m = 1; m <= max_m; ++m) {
        auto p = in.problem(m, out);
        const auto sentinel = -1024.0f;
        for (auto span : {p.q, p.key, p.v}) {
            std::fill(span.begin(), span.end(), sentinel);
        }
        require(reference(p), "projection layout");
        for (int t = 0; t < max_m; ++t) {
            const int scale = 1 << ((cols[t] / block_size) % 4);
            for (int r = 0; r < rows; ++r) {
                const auto span = r < nq ? p.q : (r < nq + nkv ? p.key : p.v);
                const int width = r < nq ? nq : nkv;
                const int factor = r < nq ? 1 : (r < nq + nkv ? -1 : 2);
                const float value = (1.0f + (r % 7) / 8.0f) * (t + 1) * scale * factor;
                require(span[t * width + r % width] == (t < m ? value : sentinel),
                        "projection index, scale or output guard");
            }
        }
    }
}

void zeros() {
    test::Inputs in(1);
    test::Outputs out(1);
    in.randomize();
    std::fill(in.x.begin(), in.x.end(), 0.0f);
    std::fill(out.v.begin(), out.v.end(), 9.0f);
    require(reference(in.problem(1, out)) && out == test::Outputs(1), "zero input");
    std::fill(in.values.begin(), in.values.end(), 0x80);
    std::fill(in.x.begin(), in.x.end(), -2.0f);
    std::fill(out.q.begin(), out.q.end(), 7.0f);
    require(reference(in.problem(1, out)) && out == test::Outputs(1), "negative zero weights");
}

void nonfinite() {
    test::Inputs in(1);
    test::Outputs out(1);
    std::fill(in.x.begin(), in.x.end(), 1.0f);
    in.values[k - 1] = 0x7f;
    in.values[nq * k] = 0xff;
    in.scales.back() = 255;
    in.values[k] = 0x7e;
    in.scales[blocks_per_row] = 254;
    in.values[2 * k] = 1;
    in.scales[2 * blocks_per_row] = 0;
    require(reference(in.problem(1, out)), "exceptional input");
    require(std::isnan(out.q[0]) && std::isnan(out.key.front()) && std::isnan(out.v.back()),
            "NaN propagation");
    require(out.q[1] == std::numeric_limits<float>::infinity(), "weight overflow");
    require(out.q[2] == 0x1p-136f && out.q[3] == 0.0f, "gradual underflow and isolation");
}

// Exercise the kernel's bit arithmetic, lane ownership, FMA order and
// shuffle tree on hosts without CUDA. Keep this independent of the oracle.
void model(int m) {
    test::Inputs in(m);
    in.randomize();
    test::Outputs expected(m), actual(m);
    require(reference(in.problem(m, expected)), "reference");
    for (int r = 0; r < rows; ++r) {
        float sums[max_m][32]{};
        for (int j = 0; j < k; ++j) {
            const int lane = (j / 16) % 32;
            const float w = detail::element(in.values[r * k + j]) *
                            detail::scale(in.scales[r * blocks_per_row + j / block_size]);
            for (int t = 0; t < m; ++t) {
                sums[t][lane] = std::fma(w, in.x[t * k + j], sums[t][lane]);
            }
        }
        auto& dst = r < nq ? actual.q : (r < nq + nkv ? actual.key : actual.v);
        const int width = r < nq ? nq : nkv;
        for (int t = 0; t < m; ++t) {
            for (int offset = 16; offset > 0; offset /= 2) {
                for (int lane = 0; lane < offset; ++lane) {
                    sums[t][lane] += sums[t][lane + offset];
                }
            }
            dst[t * width + r % width] = sums[t][0];
        }
    }
    std::printf("CPU warp model M=%d min cosine=%.14f\n", m, test::verify(actual, expected, m));
}

} // namespace

int main(int argc, char** argv) {
    require(argc == 2, "expected test name");
    const std::string_view name(argv[1]);
    if (name == "e4m3fn") elements();
    else if (name == "e8m0") scales();
    else if (name == "products") products();
    else if (name == "invalid") invalid();
    else if (name == "layout") layout();
    else if (name == "zeros") zeros();
    else if (name == "nonfinite") nonfinite();
    else if (name == "model_1") model(1);
    else if (name == "model_4") model(4);
    else if (name == "model_5") model(5);
    else if (name == "model_8") model(8);
    else require(false, "unknown test name");
}

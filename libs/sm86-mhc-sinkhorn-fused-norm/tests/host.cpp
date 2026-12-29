// SPDX-License-Identifier: MIT
#include "../support/data.hpp"
#include "../src/detail.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <string_view>

namespace {
using sample::BF;
using sample::require;
using sample::marginal_error;
using mhc::Config;
using mhc::Matrix;
using mhc::Projection;

void bf16() {
    for (std::uint32_t hi = 0; hi < 65536; ++hi) {
        BF x;
        x.bits = static_cast<std::uint16_t>(hi);
        require(std::bit_cast<std::uint32_t>(float(x)) == hi << 16, "widening");
        require(BF(float(x)) == x, "BF16 round trip");
        if ((hi & 0x7f80U) == 0x7f80U) continue;
        for (auto lo : {0x7fffU, 0x8000U, 0x8001U}) {
            const auto rounded = BF(std::bit_cast<float>((hi << 16) | lo));
            const bool up = lo > 0x8000U || (lo == 0x8000U && (hi & 1U));
            require(rounded.bits == hi + up, "round to nearest even");
        }
    }
    for (auto u : {0x7f800001U, 0xffffffffU, 0xff800001U, 0x7fffffffU}) {
        const auto v = BF(std::bit_cast<float>(u));
        require(std::isnan(float(v)) && v.bits >> 15 == u >> 31, "NaN payload/sign");
    }
}

// Independent scalar oracle, with a single global exponent shift.
Matrix<double> reference_sweeps(Matrix<double> a, int n) {
    const double top = *std::max_element(a.data, a.data + 16);
    for (auto& v : a.data) v = std::exp(v - top);
    for (int k = 0; k < n; ++k) {
        for (int axis : {0, 1}) {
            double sum[4]{};
            for (int i = 0; i < 16; ++i) sum[axis ? i % 4 : i / 4] += a.data[i];
            for (int i = 0; i < 16; ++i) a.data[i] /= sum[axis ? i % 4 : i / 4];
        }
    }
    return a;
}

void fp32_reference() {
    int worst_ulp = 0;
    for (int i = 0; i <= 104 * 4096; ++i) {
        const float x = -float(i) / 4096.f;
        const auto ref = std::bit_cast<std::uint32_t>(float(std::exp(double(x))));
        const auto got = std::bit_cast<std::uint32_t>(mhc::detail::shifted_exp(x));
        worst_ulp = std::max(worst_ulp, std::abs(int(ref) - int(got)));
    }
    std::cout << "max exp error in ULP = " << worst_ulp << '\n';
    require(worst_ulp <= 2, "FP32 shifted exp");
    sample::Generator random;
    for (int n = 4; n <= 20; ++n) {
        Matrix<float> a;
        Matrix<double> oracle;
        for (int j = 0; j < 16; ++j) oracle.data[j] = a.data[j] = 10.f * random();
        const auto got = mhc::sinkhorn(a, n, Projection::fixed_sweeps);
        const auto ref = reference_sweeps(oracle, n);
        for (int j = 0; j < 16; ++j)
            require(std::abs(got.data[j] - ref.data[j]) < 1e-5, "FP32 fixed sweeps");
    }

    // Start from the same exactly representable BF16 inputs at all precisions.
    const Config c{5, 5120, 20};
    sample::Data<BF> b(c);
    sample::Data<float> f(c);
    sample::Data<double> d(c);
    const auto widen = [](const auto& in, auto& single, auto& wide) {
        for (std::size_t i = 0; i < in.size(); ++i) wide[i] = single[i] = float(in[i]);
    };
    widen(b.x, f.x, d.x);
    widen(b.weight, f.weight, d.weight);
    widen(b.branch, f.branch, d.branch);
    sample::Result<BF> rb(c);
    sample::Result<float> rf(c);
    sample::Result<double> rd(c);
    const auto run = [c](const auto& inputs, auto& outputs) {
        mhc::mhc_sinkhorn_pre_rmsnorm(c, inputs.layer, outputs.pre(inputs));
        mhc::mhc_post_expand_residual(c, inputs.layer, outputs.post(inputs));
    };
    run(b, rb);
    run(f, rf);
    run(d, rd);
    const auto compare = [](const auto& bf, const auto& single, const auto& wide) {
        for (std::size_t i = 0; i < bf.size(); ++i) {
            require(bf[i] == BF(single[i]), "BF16 output should round once");
            require(std::abs(wide[i] - single[i]) < 1e-5, "FP32 vs FP64");
        }
    };
    compare(rb.norm, rf.norm, rd.norm);
    compare(rb.y, rf.y, rd.y);
}

void sweeps() {
    sample::Data<double> d({1, 256});
    for (int n = 4; n <= 20; ++n) {
        const auto actual = mhc::sinkhorn(d.layer.logits, n, Projection::fixed_sweeps);
        const auto ref = reference_sweeps(d.layer.logits, n);
        for (int i = 0; i < 16; ++i)
            require(std::abs(actual.data[i] - ref.data[i]) < 1e-14, "fixed sweep reference");
        if (n == 20) require(marginal_error(actual) < 1e-5, "unassisted convergence");
    }
    const auto uniform = mhc::sinkhorn(Matrix<float>{}, 4);
    for (float v : uniform.data) require(v == 0.25f, "uniform logits");
}

void extreme() {
    const Matrix<float> hard{{50,-50,-50,-50, 50,50,-50,-50,
                              -50,-50,50,-50, -50,-50,-50,50}};
    require(marginal_error(mhc::sinkhorn(hard, 20, Projection::fixed_sweeps)) > 0.02,
            "fixed sweeps must not silently rebalance");
    double worst = 0;
    // Exhaust all binary sign patterns, including nearly empty columns,
    // incompatible row maxima and exactly supported permutations.
    for (unsigned bits = 0; bits < 65536; ++bits) {
        Matrix<float> a;
        for (int i = 0; i < 16; ++i) a.data[i] = (bits >> i) & 1U ? 50.f : -50.f;
        for (int n : {4, 20})
            worst = std::max(worst, marginal_error(mhc::sinkhorn(a, n)));
    }
    std::cout << "max marginal error (+/-50) = " << worst << '\n';
    require(worst < 1e-5, "extreme marginals");
}

void random_matrices() {
    sample::Generator random;
    double worst = 0;
    for (int n = 4; n <= 20; ++n) {
        for (float scale : {0.1f, 1.f, 10.f, 50.f}) {
            for (int trial = 0; trial < 64; ++trial) {
                Matrix<float> a;
                for (auto& v : a.data) v = scale * random();
                worst = std::max(worst, marginal_error(mhc::sinkhorn(a, n)));
            }
        }
    }
    std::cout << "max random marginal error = " << worst << '\n';
    require(worst < 1e-5, "random marginals");
}

void reference_f64() {
    const Config c{5, 513, 20, 1e-4f};
    sample::Data<double> d(c);
    sample::Result<double> fused(c), split(c);
    std::vector<double> tmp(d.x.size());
    mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, fused.pre(d));
    mhc::mhc_post_expand_residual(c, d.layer, fused.post(d));
    mhc::split_pre(c, d.layer, split.pre(d), tmp.data());
    mhc::split_post(c, d.layer, split.post(d), tmp.data());
    require(sample::max_error(fused.norm, split.norm) < 1e-13, "FP64 split norm");
    require(sample::max_error(fused.y, split.y) < 1e-13, "FP64 split post");
    const auto matrix = reference_sweeps(d.layer.logits, c.sinkhorn_iters);
    for (int m = 0; m < c.m; ++m) {
        std::vector<double> row(c.h);
        double sum = 0;
        for (int j = 0; j < c.h; ++j) {
            for (int i = 0; i < 4; ++i)
                row[j] += d.x[(4 * m + i) * c.h + j] * d.layer.alpha_pre[i];
            sum += row[j] * row[j];
        }
        for (int j = 0; j < c.h; ++j) {
            const int k = m * c.h + j;
            const double norm = d.weight[j] * row[j] / std::sqrt(sum / c.h + c.eps);
            require(std::abs(fused.norm[k] - norm) < 1e-12, "scalar RMS reference");
            for (int i = 0; i < 4; ++i) {
                double v = d.layer.alpha_post[i] * d.branch[k];
                for (int s = 0; s < 4; ++s)
                    v += d.x[(4 * m + s) * c.h + j] * matrix.data[i * 4 + s];
                require(std::abs(fused.y[(4 * m + i) * c.h + j] - v) < 1e-12,
                        "scalar post reference");
            }
        }
    }
}

template<class T>
void parity() {
    double worst = 0;
    for (int m : sample::batches) {
        for (int h : sample::widths) {
            for (int n : {4, 8, 20}) {
                const Config c{m, h, n};
                sample::Data<T> d(c);
                sample::Result<T> fused(c), split(c);
                std::vector<float> tmp(d.x.size());
                mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, fused.pre(d));
                mhc::mhc_post_expand_residual(c, d.layer, fused.post(d));
                mhc::split_pre(c, d.layer, split.pre(d), tmp.data());
                mhc::split_post(c, d.layer, split.post(d), tmp.data());
                require(marginal_error(fused.matrix) < 1e-5, "fused matrix marginals");
                for (int i = 0; i < 16; ++i)
                    require(fused.matrix.data[i] == split.matrix.data[i], "matrix mismatch");
                worst = std::max({worst, sample::max_error(fused.norm, split.norm),
                                  sample::max_error(fused.y, split.y)});
            }
        }
    }
    std::cout << "max split/fused error = " << worst << '\n';
    require(worst < (std::is_same_v<T, BF> ? 1e-3 : 1e-5), "split/fused parity");
}

void inplace() {
    for (int h : {1, 17, 257, 5120}) {
        const Config c{4, h};
        sample::Data<BF> d(c);
        sample::Result<BF> ref(c);
        mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, ref.pre(d));
        mhc::mhc_post_expand_residual(c, d.layer, ref.post(d));
        auto io = ref.post(d);
        io.y = d.x.data();
        mhc::mhc_post_expand_residual(c, d.layer, io);
        require(d.x == ref.y, "in-place residual update");
    }
}

void zero_rms() {
    const Config c{8, 256};
    sample::Data<float> d(c);
    sample::Result<float> out(c);
    std::fill(d.x.begin(), d.x.end(), 0.f);
    mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, out.pre(d));
    for (auto v : out.norm) require(v == 0.f, "zero row");
    mhc::mhc_post_expand_residual(c, d.layer, out.post(d));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < c.h; ++j)
            require(out.y[i * c.h + j] == d.layer.alpha_post[i] * d.branch[j], "branch");
}

template<class F>
void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void validation() {
    const Config c{1, 256};
    sample::Data<float> d(c);
    sample::Result<float> out(c);
    for (auto bad : std::array<Config, 10>{{
             {0, 256}, {9, 256}, {1, 0}, {1, 5121}, {1, 256, 3}, {1, 256, 21},
             {1, 256, 8, 0.f}, {1, 256, 8, -1.f},
             {1, 256, 8, std::numeric_limits<float>::infinity()},
             {1, 256, 8, std::numeric_limits<float>::quiet_NaN()}}}) {
        invalid([&] { mhc::mhc_sinkhorn_pre_rmsnorm(bad, d.layer, out.pre(d)); });
        invalid([&] { mhc::mhc_post_expand_residual(bad, d.layer, out.post(d)); });
    }
    invalid([&] { mhc::sinkhorn(d.layer.logits, 21); });
    invalid([&] { mhc::split_pre(c, d.layer, out.pre(d), nullptr); });
    invalid([&] { mhc::split_post(c, d.layer, out.post(d), nullptr); });
    invalid([&] { mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, mhc::Pre<float>{}); });
    invalid([&] { mhc::mhc_post_expand_residual(c, d.layer, mhc::Post<float>{}); });
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name = argv[1];
    if (name == "bf16") bf16();
    else if (name == "sinkhorn_sweeps") sweeps();
    else if (name == "sinkhorn_extreme") extreme();
    else if (name == "sinkhorn_random") random_matrices();
    else if (name == "fp32_reference") fp32_reference();
    else if (name == "reference_f64") reference_f64();
    else if (name == "parity_bf16") parity<BF>();
    else if (name == "parity_f32") parity<float>();
    else if (name == "inplace") inplace();
    else if (name == "zero_rms") zero_rms();
    else if (name == "validation") validation();
    else return 2;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

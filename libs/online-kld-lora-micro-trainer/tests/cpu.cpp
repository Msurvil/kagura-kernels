#include "check.hpp"

#include <limits>
#include <numeric>

namespace {
using namespace test;

double sum(const Vector& x) { return std::accumulate(x.begin(), x.end(), 0.0); }

void reference() {
    // Independent dense reference using positive probabilities and the full
    // softmax Jacobian projected onto the divergence derivative.
    for (int vocab : {64, 93, 1025}) {
        const Targets target(3, vocab);
        const Vector z = samples(3 * vocab, 45, 3.0);
        Vector losses(3), dz(z.size());
        for (auto loss : all_losses) {
            constexpr double t = 1.7;
            distill({3, vocab, loss, t}, z, target.view(), losses, dz);
            for (int row = 0; row < 3; ++row) {
                Vector q(vocab, vocab == 64 ? 0 : target.tail[row] / (vocab - 64));
                for (int j = row * 64; j < (row + 1) * 64; ++j)
                    q[target.ids[j]] = target.probs[j];
                Vector p(vocab), dp(vocab);
                for (int i = 0; i < vocab; ++i) p[i] = std::exp(z[row*vocab+i] / t);
                const double partition = sum(p);
                double value = 0, center = 0;
                for (int i = 0; i < vocab; ++i) {
                    p[i] /= partition;
                    const double mid = (p[i] + q[i]) / 2;
                    if (loss == Loss::ForwardKL) {
                        value += q[i] * std::log(q[i] / p[i]);
                        dp[i] = -q[i] / p[i];
                    } else if (loss == Loss::ReverseKL) {
                        value += p[i] * std::log(p[i] / q[i]);
                        dp[i] = std::log(p[i] / q[i]) + 1;
                    } else {
                        value += (q[i] * std::log(q[i] / mid) + p[i] * std::log(p[i] / mid)) / 2;
                        dp[i] = std::log(p[i] / mid) / 2;
                    }
                    center += dp[i] * p[i];
                }
                near(losses[row], value);
                for (int i = 0; i < vocab; ++i)
                    near(dz[row*vocab+i], p[i] * (dp[i] - center) / t);
            }
        }
    }
}

void tail() {
    Targets target(1, 128);
    Vector z(128), g(128), loss(1);
    std::iota(target.ids.begin(), target.ids.end(), 0);
    std::fill(target.probs.begin(), target.probs.end(), 0.75 / 64);
    distill({1, 128, Loss::ForwardKL, 2}, z, target.view(), loss, g);
    near(loss[0], 0.75 * std::log(1.5) + 0.25 * std::log(0.5));
    near(g[0], -0.25 / 128);
    near(g[65], 0.25 / 128);
    std::fill_n(z.begin(), 64, 2 * std::log(3.0));
    for (auto kind : all_losses) {
        distill({1, 128, kind, 2}, z, target.view(), loss, g);
        near(loss[0], 0);
        compare(g, Vector(128));
    }
    target.tail[0] = 0;
    std::fill(target.probs.begin(), target.probs.end(), 1.0 / 64);
    std::fill(z.begin(), z.end(), 0);
    distill({1, 128, Loss::ReverseKL}, z, target.view(), loss, g);
    near(loss[0], 0.5 * std::log(0.5) + 0.5 * std::log(1.0 / (128 * 1e-30)));
}

void extreme() {
    Targets target(2, 257);
    target.tail[0] = 0;
    std::fill_n(target.probs.begin(), 64, 0.0);
    target.probs[0] = 1;
    Vector z(514), g(z.size()), losses(2);
    for (double limit : {1e4, 1e35, std::numeric_limits<double>::max()}) {
        std::fill(z.begin(), z.end(), -limit);
        z[target.ids[1]] = limit;
        z[258] = z[510] = limit;
        for (auto kind : all_losses) {
            distill({2, 257, kind, 0.25}, z, target.view(), losses, g);
            for (double x : losses) check(std::isfinite(x) && x >= 0, "invalid extreme loss");
            for (double x : g) check(std::isfinite(x), "invalid extreme gradient");
            near(sum(g), 0);
            if (kind == Loss::ForwardKL) {
                if (limit < 1e100) near(losses[0], 8 * limit, 0, 1e-14);
                near(g[target.ids[0]], -4);
                near(g[target.ids[1]], 4);
            }
            if (kind == Loss::JSD) near(losses[0], std::log(2.0));
        }
    }
}

template<class Error = std::invalid_argument, class Fn>
void rejects(Fn fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("expected exception");
}

void invalid() {
    Targets target(1, 64);
    Vector z(64), losses(1), dz(64);
    auto evaluate = [&](double t) {
        distill({1, 64, Loss::ForwardKL, t}, z, target.view(), losses, dz);
    };
    rejects([&]{ evaluate(0); });
    target.tail[0] = 0.1;
    rejects([&]{ evaluate(1); });
    target.tail[0] = 0;
    target.ids[2] = target.ids[3];
    rejects([&]{ evaluate(1); });
    target.ids[2] = 64;
    rejects([&]{ evaluate(1); });
    target = Targets(1, 64);
    target.probs[0] = std::numeric_limits<double>::quiet_NaN();
    rejects([&]{ evaluate(1); });
    target = Targets(1, 64);
    target.probs[0] += 0.1;
    rejects([&]{ evaluate(1); });
    z.pop_back();
    rejects([&]{ evaluate(1); });
    for (int r : {7, 65}) rejects([&]{ LoRA{1, 2, 3, r}.parameters(); });
    rejects([]{ learning_rate({}, 0); });
    rejects([]{ adamw({}, 1, {}, {}, {}, {}); });
    rejects([]{ estimate_memory({1, 1, 1, 8, 1, 64, 2}); });
    rejects<std::overflow_error>([]{ estimate_memory({UINT64_MAX, 1, 1, 8, 1, 64, 0}); });
}

template<class F>
void gradcheck(const char* name, Vector& input, const Vector& analytical, F objective) {
    constexpr double h = 1e-5;
    double worst = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double original = input[i];
        input[i] = original + h;
        const double plus = objective();
        input[i] = original - h;
        const double minus = objective();
        input[i] = original;
        const double numerical = (plus - minus) / (2 * h);
        const double scale = std::max(std::abs(analytical[i]), std::abs(numerical));
        const double error = scale == 0 ? 0 : std::abs(analytical[i] - numerical) / scale;
        check(std::isfinite(error), "non-finite relative error");
        worst = std::max(worst, error);
    }
    std::cout << name << " max relative error " << worst << '\n';
    check(worst < 1e-3, "gradcheck failed");
}

void check_loss(Loss kind) {
    const Targets target(2, 79);
    Vector z = samples(158, 90, 2.4), dz(z.size()), loss(2);
    auto objective = [&] {
        distill({2, 79, kind, 0.73}, z, target.view(), loss, dz);
        return sum(loss);
    };
    objective();
    const auto analytical = dz;
    gradcheck("logits", z, analytical, objective);
}

void check_lora() {
    const LoRA s{3, 5, 7, 8, 0.37};
    Vector x = samples(15, 1, 0.8), w = samples(35, 2, 1), params = samples(s.parameters(), 3, 1);
    const Vector dy = samples(21, 4, 0.7);
    Vector y(21), hidden(24), grad(params.size()), dx(x.size());
    auto objective = [&] {
        forward(s, x, w, params, y, hidden);
        return std::inner_product(y.begin(), y.end(), dy.begin(), 0.0);
    };
    objective();
    for (int t = 0; t < s.rows; ++t) {
        for (int j = 0; j < s.outputs; ++j) {
            double expected = 0;
            for (int i = 0; i < s.inputs; ++i) {
                double weight = w[j*5+i];
                for (int k = 0; k < s.rank; ++k)
                    weight += s.scale * params[40+j*8+k] * params[k*5+i];
                expected += weight * x[t*5+i];
            }
            near(y[t*7+j], expected);
        }
    }
    backward(s, x, w, params, hidden, dy, grad, dx);
    gradcheck("dA and dB", params, grad, objective);
    gradcheck("dX", x, dx, objective);
}

void accumulation() {
    for (int rank : {8, 13, 16, 32, 64}) {
        const LoRA s{6, 9, 77, rank, 0.45};
        CpuRun run(s);
        auto& d = run.data;
        d.params = samples(s.parameters(), 39, 0.4);
        run.evaluate(Loss::JSD);
        backward(s, d.x, d.w, d.params, run.hidden, run.dy, run.grad, run.dx);
        Vector grad(s.parameters(), 99), dx(d.x.size()), logits(231), hidden(3 * rank);
        Vector dy(logits.size()), losses(3);
        for (int j = 0; j < 2; ++j) {
            const LoRA half{3, s.inputs, s.outputs, rank, s.scale};
            auto x = std::span(d.x).subspan(27 * j, 27);
            const auto teacher = d.targets.view();
            forward(half, x, d.w, d.params, logits, hidden);
            distill({3, 77, Loss::JSD}, logits,
                    {teacher.ids.subspan(192*j, 192), teacher.probs.subspan(192*j, 192),
                     teacher.tail.subspan(3*j, 3)}, losses, dy);
            backward(half, x, d.w, d.params, hidden, dy, grad, std::span(dx).subspan(27*j, 27), j > 0);
        }
        compare(grad, run.grad);
        compare(dx, run.dx);
        Vector full = d.params, m(grad.size()), v(grad.size());
        adamw({}, 1, full, run.grad, run.m, run.v, 1.0 / 6);
        adamw({}, 1, d.params, grad, m, v, 1.0 / 6);
        compare(full, d.params);
    }
}

void schedule_test() {
    AdamW a;
    a.peak_lr = 0.1;
    a.min_lr = 0.01;
    a.warmup_steps = 4;
    a.total_steps = 12;
    near(learning_rate(a, 1), 0.025);
    near(learning_rate(a, 4), 0.1);
    near(learning_rate(a, 8), 0.055);
    near(learning_rate(a, 12), 0.01);
    near(learning_rate(a, 100), 0.01);
    a.warmup_steps = 0;
    near(learning_rate(a, 1), 0.1);
    a.total_steps = 1;
    near(learning_rate(a, 1), 0.1);
}

void optimizer() {
    AdamW a;
    a.peak_lr = a.min_lr = 0.01;
    a.weight_decay = 0.1;
    a.beta1 = 0.5;
    a.beta2 = 0.75;
    a.epsilon = 0.1;
    a.max_grad_norm = 2.5;
    Vector p{2, -3, 8}, g{6, -8, 0}, m(3), v(3);
    const auto info = adamw(a, 1, p, g, m, v, 0.5);
    near(info.norm, 5);
    near(info.clip, 0.5);
    compare(m, {0.75, -1, 0});
    compare(v, {0.5625, 1, 0});
    compare(p, {2 * 0.999 - 0.01 * 1.5 / 1.6, -3 * 0.999 + 0.02 / 2.1, 8 * 0.999});
    const double old = p[0];
    a.max_grad_norm = 0;
    const auto next = adamw(a, 2, p, g, m, v);
    near(next.clip, 1);
    near(m[0], 3.375);
    near(v[0], 9.421875);
    near(p[0], old * 0.999 - 0.01 * 4.5 / (std::sqrt(9.421875 / 0.4375) + 0.1));
    a.max_grad_norm = 2.5;
    g = {3e200, -4e200, 0};
    m.assign(3, 0);
    v.assign(3, 0);
    const auto large = adamw(a, 1, p, g, m, v);
    near(large.norm, 5e200, 0, 1e-14);
    compare(m, {0.75, -1, 0});
    compare(v, {0.5625, 1, 0});
}

void memory() {
    MemoryPlan p{4'200'000'000ULL, 240, 4096, 32, 2048, 32768, 0};
    const auto stored = estimate_memory(p);
    p.checkpoint_interval = 16;
    const auto replay = estimate_memory(p);
    check(!stored.fits() && replay.fits(), "24 GiB budget");
    check(!replay.fits(replay.total), "budget must be strict");
    check(replay.trainable == 4ULL * 4 * 240 * 2 * 4096 * 32, "missing trainable state");
    check(replay.activations == 4ULL * 2048 * (31 * 4096 + 16 * 32), "checkpoint accounting");
    check(replay.total == replay.frozen + replay.trainable + replay.activations +
          replay.workspace + gib, "missing reserve");
    std::cout << "GiB stored " << double(stored.total) / gib
              << " checkpointed " << double(replay.total) / gib << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    using namespace test;
    const std::string_view test = argc == 2 ? argv[1] : "";
    if (test == "reference") reference();
    else if (test == "tail") tail();
    else if (test == "extreme") extreme();
    else if (test == "invalid") invalid();
    else if (test == "gradcheck_forward") check_loss(Loss::ForwardKL);
    else if (test == "gradcheck_reverse") check_loss(Loss::ReverseKL);
    else if (test == "gradcheck_jsd") check_loss(Loss::JSD);
    else if (test == "gradcheck_lora") check_lora();
    else if (test == "accumulation") accumulation();
    else if (test == "schedule") schedule_test();
    else if (test == "adamw") optimizer();
    else if (test == "memory") memory();
    else if (test == "converge_forward" || test == "converge_jsd") {
        CpuRun run(convergence_shape);
        convergence(run, test == "converge_forward" ? Loss::ForwardKL : Loss::JSD);
    } else throw std::runtime_error("unknown test");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

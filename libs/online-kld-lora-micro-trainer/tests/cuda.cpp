#include "check.hpp"
#include "../support/device.hpp"
#include <limits>

namespace {
using namespace test;

// Compare like inputs. Round all reference inputs to device precision first.
Vector fp32(const Vector& x) {
    Vector result(x.size());
    std::transform(x.begin(), x.end(), result.begin(), [](double v) { return static_cast<float>(v); });
    return result;
}

void divergence(bool extreme) {
    for (int vocab : {64, 79, 257, 32771}) {
        Targets t(4, vocab);
        Vector z = samples(4 * vocab, 135, 8.0);
        if (extreme) {
            std::fill_n(t.probs.begin(), top_k, 0);
            t.probs[0] = 1;
            t.tail[0] = 0;
            const double limit = std::numeric_limits<float>::max();
            std::fill_n(z.begin(), vocab, -limit);
            z[t.ids[1]] = limit;
            std::fill_n(z.begin() + vocab, vocab, limit);
            for (int i = 2 * vocab; i < 3 * vocab; ++i) z[i] *= 1e6;
        }
        z = fp32(z);
        t.probs = fp32(t.probs);
        t.tail = fp32(t.tail);
        const DeviceTargets teacher(t);
        Buffer<> logits(z), grad(z.size());
        Buffer<double> losses(4);
        for (auto kind : all_losses) {
            const Distillation d{4, vocab, kind, extreme ? 0.25 : 1.47};
            Vector reference(4), dz(z.size());
            distill(d, z, t.view(), reference, dz);
            gpu::distill(d, logits.ptr, teacher.view(), losses.ptr, grad.ptr);
            compare(losses.read(), reference, 3e-11, 3e-11);
            compare(grad.read(), dz, 2e-12, 1e-7);
        }
    }
}

// Exercise exact equality on representable data in addition to testing the
// error bounds of FP32 GEMMs and reductions with different accumulation orders.
void exact() {
    Targets t(1, 64);
    Vector z(64, -1000), loss(1), dz(64);
    std::fill(t.probs.begin(), t.probs.end(), 1.0 / 64);
    t.probs[0] = 3.0 / 128;
    t.probs[1] = 1.0 / 128;
    z[t.ids[0]] = z[t.ids[1]] = 0;
    DeviceTargets target(t);
    Buffer<> logits(z), grad(64);
    Buffer<double> out(1);
    for (auto kind : all_losses) {
        Distillation d{1, 64, kind};
        distill(d, z, t.view(), loss, dz);
        gpu::distill(d, logits.ptr, target.view(), out.ptr, grad.ptr);
        compare(fp32(out.read()), fp32(loss), 0);
        compare(grad.read(), fp32(dz), 0);
    }

    // One-hot, disjoint support gives an exactly representable forward loss.
    std::fill(t.probs.begin(), t.probs.end(), 0);
    t.probs[2] = 1;
    z[t.ids[1]] = -1000;
    DeviceTargets one_hot(t);
    Buffer<> peaked(z);
    for (auto kind : {Loss::ForwardKL, Loss::JSD}) {
        Distillation d{1, 64, kind};
        distill(d, z, t.view(), loss, dz);
        gpu::distill(d, peaked.ptr, one_hot.view(), out.ptr, grad.ptr);
        compare(out.read(), loss, 0);
        compare(grad.read(), dz, 0);
    }

    AdamW a;
    a.peak_lr = a.min_lr = 0.125;
    a.beta1 = a.beta2 = 0.5;
    a.weight_decay = 0.125;
    a.max_grad_norm = 2.5;
    a.epsilon = 0.5;
    Vector p{2, -1}, g{3, 4}, m(2), v(2);
    Buffer<> dp(p), dg(g), dm(m), dv(v);
    Buffer<double> norm(norm_workspace_size);
    for (int i = 1; i <= 4; ++i) {
        adamw(a, i, p, g, m, v);
        gpu::adamw(a, i, p.size(), dp.ptr, dg.ptr, dm.ptr, dv.ptr, norm.ptr);
        p = fp32(p);
        compare(dp.read(), p, 0);
        compare(dm.read(), m, 0);
        compare(dv.read(), v, 0);
    }
}

void lora() {
    for (int rank : {8, 13, 16, 32, 64}) {
        const LoRA s{19, 35, 71, rank, 0.5};
        Vector x = samples(19 * 35, 13, 1), w = samples(35 * 71, 7, 1);
        Vector p = samples(s.parameters(), 99, 0.4), dy = samples(19 * 71, 17, 0.5);
        for (Vector* data : {&x, &w, &p, &dy}) {
            if (rank == 8) {
                for (double& value : *data) value = std::round(value * 8) / 8;
            } else *data = fp32(*data);
        }
        Vector y(dy.size()), h(19 * rank), grad(s.parameters()), dx(x.size());
        forward(s, x, w, p, y, h);
        backward(s, x, w, p, h, dy, grad, dx);
        Buffer<> input(x), weights(w), params(p), output(y.size()), hidden(h.size());
        Buffer<> upstream(dy), gradients(p.size()), d_hidden(h.size()), d_input(dx.size());
        gpu::forward(s, input.ptr, weights.ptr, params.ptr, output.ptr, hidden.ptr);
        gpu::backward(s, input.ptr, weights.ptr, params.ptr, hidden.ptr, upstream.ptr,
                      gradients.ptr, d_input.ptr, d_hidden.ptr);
        const double tol = rank == 8 ? 0.0 : 6e-6;
        compare(output.read(), y, tol, tol);
        compare(hidden.read(), h, tol, tol);
        compare(gradients.read(), grad, tol, tol);
        compare(d_input.read(), dx, tol, tol);
    }
}

void optimizer() {
    const std::size_t count = 70123;
    const auto a = schedule(12);
    Vector p = fp32(samples(count, 166, 0.4)), m(count), v(count);
    Buffer<> params(p), first(m), second(v);
    Buffer<double> norm(norm_workspace_size);
    for (int i = 1; i <= 12; ++i) {
        const Vector g = fp32(samples(count, 123 + i, 2.0));
        Buffer<> grad(g);
        const auto info = adamw(a, i, p, g, m, v, 0.125);
        gpu::adamw(a, i, count, params.ptr, grad.ptr, first.ptr, second.ptr, norm.ptr, 0.125);
        near(norm.read()[0], info.norm, 1e-10);
        compare(params.read(), p, 3e-7, 1e-6);
        compare(first.read(), m, 2e-11, 3e-7);
        compare(second.read(), v, 1e-15, 4e-7);
    }
}

void accumulation() {
    Data data({18, 37, 103, 32, 0.7});
    data.params = samples(data.params.size(), 419, 0.12);
    GpuRun full(data), split(data);
    for (auto kind : all_losses) {
        full.compute(kind, 0, 18, true, false);
        split.compute(kind, 0, 9, true, false);
        split.compute(kind, 9, 9, true, true);
        compare(split.grad.read(), full.grad.read(), 1e-7, 1e-5);
        compare(split.dx.read(), full.dx.read(), 1e-7, 1e-5);
    }
    full.update(schedule(), 1);
    split.update(schedule(), 1);
    compare(split.params.read(), full.params.read(), 1e-6);
}
} // namespace

int main(int argc, char** argv) try {
    using namespace test;
    if (!device_available()) return 77;
    const std::string_view test = argc == 2 ? argv[1] : "";
    if (test == "lmem") gpu::verify_no_local_memory();
    else if (test == "distill") divergence(false);
    else if (test == "extreme") divergence(true);
    else if (test == "exact") exact();
    else if (test == "lora") lora();
    else if (test == "adamw") optimizer();
    else if (test == "accumulation") accumulation();
    else if (test == "converge_forward" || test == "converge_jsd") {
        const Data data(convergence_shape);
        GpuRun run(data);
        convergence(run, test == "converge_forward" ? Loss::ForwardKL : Loss::JSD);
    } else throw std::runtime_error("unknown test");
    cuda_check(cudaDeviceSynchronize());
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

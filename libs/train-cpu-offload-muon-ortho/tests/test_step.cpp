#include "reference.hpp"

#include <array>

using namespace test;

namespace {

void trajectory(size_t m, size_t n, muon::Backend backend) {
    muon::Workspace workspace(m, n, backend);
    const muon::Options opt{0.03125f, 0.875f, 0.125f, 1.0e-5f};
    auto weights = random_buffer(m * n, 45);
    auto velocity = random_buffer(m * n, 13);
    Buffer expected_v = velocity;
    std::vector<double> expected_w(weights.begin(), weights.end());
    for (unsigned t = 0; t < 9; ++t) {
        const auto gradient = random_buffer(m * n, 90 + t * 367);
        const auto snapshot = gradient;
        Buffer direction(m * n);
        for (size_t i = 0; i < m * n; ++i) {
            expected_v[i] = std::fma(opt.momentum, expected_v[i], gradient[i]);
            direction[i] = std::fma(opt.momentum, expected_v[i], gradient[i]);
        }
        const auto update = reference_project<double>(m, n, direction, opt.epsilon);
        const double rms = std::sqrt(static_cast<double>(std::max(m, n)));
        for (size_t i = 0; i < m * n; ++i) {
            expected_w[i] -= opt.learning_rate * (opt.weight_decay * expected_w[i] + rms * update[i]);
        }
        workspace.step(weights, gradient, velocity, opt);
        check(gradient == snapshot, "gradient modified");
        close(velocity, expected_v, 2.0e-7);
        close(weights, expected_w, 6.0e-6);
    }
}

} // namespace

int main() {
    using Shape = std::array<size_t, 2>;
    for (auto backend : backends) {
        for (auto [m, n] : {Shape{1, 1}, Shape{7, 17}, Shape{16, 16}, Shape{23, 9}}) {
            trajectory(m, n, backend);
        }

        muon::Workspace work(2, 3, backend);
        const Buffer zeros(6);
        Buffer weights(6, 8.0f), velocity(6);
        work.step(weights, zeros, velocity, {0.25f, 0.9f, 0.5f});
        check(weights == Buffer(6, 7.0f) && velocity == zeros, "decoupled decay");
        const Buffer ones(6, 1.0f);
        work.step(weights, ones, velocity, {0.0f, 0.5f, 1.0f});
        check(weights == Buffer(6, 7.0f) && velocity == ones, "zero learning rate");
        work.step(weights, zeros, velocity, {0.1f, 0.0f, 0.0f});
        check(weights == Buffer(6, 7.0f) && velocity == zeros, "zero momentum");
    }
}

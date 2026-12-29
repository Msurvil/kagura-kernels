#include "support.hpp"

using namespace test;

void verify(Model& model) {
    const auto w = model.weights();
    Values effective(w.base.size());
    dora::effective_weights(w, effective);
    model.project();
    for (std::size_t j = 0; j < w.outputs; ++j) {
        std::vector<long double> direction(w.inputs);
        long double norm = 0.0L;
        for (std::size_t i = 0; i < w.inputs; ++i) {
            long double update = 0.0L;
            for (std::size_t k = 0; k < w.rank; ++k)
                update += static_cast<long double>(w.b[w.inputs * k + i]) * w.a[w.rank * j + k];
            direction[i] = w.base[j * w.inputs + i] + w.scale * update;
            norm = std::hypot(norm, direction[i]);
        }
        long double y = 0.0L;
        for (std::size_t i = 0; i < w.inputs; ++i) {
            const auto weight = w.magnitude[j] * (direction[i] / norm);
            close(effective[j * w.inputs + i], static_cast<double>(weight));
            y += model.x[i] * weight;
        }
        close(model.y[j], static_cast<double>(y));
    }
}

int main() {
    Model model(17, 7, 3);
    model.m[3] = 0.0;
    model.scale = -0.37;
    verify(model);
    model.scale = 0.0;
    verify(model);
    model.differentiate();
    for (auto g : model.da) CHECK(g == 0.0);
    for (auto g : model.db) CHECK(g == 0.0);

    Model extremes(4, 2, 0);
    extremes.base = {3e210, 4e210, 0, 0, 0, 0, 3e-210, 4e-210};
    verify(extremes);
    extremes.differentiate();
    for (auto g : extremes.dx) CHECK(std::isfinite(g));

    Model one(1, 1, 1);
    one.base[0] = -2.0;
    one.m[0] = 3.5;
    verify(one);
    one.differentiate();
    close(one.da[0], 0.0);
    close(one.db[0], 0.0);
    close(one.dx[0], -3.5 * one.dy[0]);
}

#include "support.hpp"

using namespace test;

double entry(const Model& model, std::size_t i, std::size_t j) {
    double update = 0.0;
    for (std::size_t k = 0; k < model.r; ++k)
        update += model.b[k * model.n + i] * model.a[j * model.r + k];
    return model.base[j * model.n + i] + model.scale * update;
}

void check_gradients(dora::NormGradient mode, dora::Backend backend) {
    Model model(9, 5, 3);
    model.m[0] = 0.0;
    model.scale = -1.3;
    model.differentiate(mode, backend);
    Values norms(model.o);
    for (std::size_t j = 0; j < model.o; ++j)
        for (std::size_t i = 0; i < model.n; ++i)
            norms[j] = std::hypot(norms[j], entry(model, i, j));

    const auto objective = [&] {
        if (mode == dora::NormGradient::exact) {
            model.project(backend);
            return std::inner_product(model.dy.begin(), model.dy.end(), model.y.begin(), 0.0);
        }

        // The local surrogate holds the unperturbed denominators constant.
        double loss = 0.0;
        for (std::size_t j = 0; j < model.o; ++j)
            for (std::size_t i = 0; i < model.n; ++i)
                loss += model.dy[j] * model.m[j] * entry(model, i, j) * model.x[i] / norms[j];
        return loss;
    };
    const auto check = [&](Values& values, const Values& analytic) {
        constexpr double h = 1e-5;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double saved = values[i];
            values[i] = saved + h;
            const double plus = objective();
            values[i] = saved - h;
            const double minus = objective();
            values[i] = saved;
            close(analytic[i], (plus - minus) / (2 * h), 1e-9);
        }
    };
    check(model.m, model.dm);
    check(model.a, model.da);
    check(model.b, model.db);
    check(model.x, model.dx);
}

int main() {
    for (auto mode : {dora::NormGradient::exact, dora::NormGradient::stop}) {
        check_gradients(mode, dora::Backend::scalar);
        check_gradients(mode, dora::Backend::automatic);
    }

    // A radial update only changes the length of the column.
    Model radial(2, 1, 1);
    radial.base = {3, 4};
    radial.b = radial.base;
    radial.a = {0.0};
    radial.x = {1, 2};
    radial.m = {1.0};
    radial.dy = {1.0};
    radial.differentiate();
    close(radial.da[0], 0.0);
    radial.differentiate(dora::NormGradient::stop);
    close(radial.da[0], radial.scale * 11.0 / 5.0);
}

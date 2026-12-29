#include "support.hpp"

using namespace test;

int main() {
    Model model(12, 80, 3);
    const auto frozen = model.base;
    // A second adapter on the same base produces the synthetic teacher.
    Model target = model;
    Random gen{7249};
    gen.fill(target.m, 1.5);
    gen.fill(target.a, 0.7);
    gen.fill(target.b, 0.7);
    target.project(dora::Backend::scalar);

    Ids ids(model.o);
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    std::sort(ids.begin(), ids.end(), [&](auto i, auto j) { return target.y[i] > target.y[j]; });
    constexpr double t = 1.25;
    Values p;
    double total = 0;
    for (auto id : ids) {
        p.push_back(std::exp(target.y[id] / t));
        total += p.back();
    }
    const double tail = std::accumulate(p.begin() + 64, p.end(), 0.0) / total;
    p.resize(64);
    ids.resize(64);
    for (auto& value : p) value /= total;
    const dora::Teacher teacher{ids, p, tail};

    const auto update = [](Values& parameter, const Values& gradient) {
        for (std::size_t i = 0; i < parameter.size(); ++i)
            parameter[i] -= 5.0 * gradient[i];
    };
    double first = 0, previous = 0;
    for (int step = 0; step <= 200; ++step) {
        model.project();
        const auto loss = dora::distill(teacher, model.y, model.dy, {t, 1.0, 0.0});
        if (step == 0) first = loss.kl;
        else CHECK(loss.kl < previous);
        previous = loss.kl;
        if (step == 200) break;
        model.differentiate();
        update(model.m, model.dm);
        update(model.a, model.da);
        update(model.b, model.db);
    }
    CHECK(model.base == frozen);
    std::printf("KL %.10g -> %.10g in 200 steps\n", first, previous);
    CHECK(previous >= 0.0 && previous < first * 0.1);
}

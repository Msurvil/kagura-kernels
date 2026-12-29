#include "support.hpp"

#include <stdexcept>

using namespace qlora;

template<class Exception = std::invalid_argument, class F>
void rejects(F&& action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

int main() {
    constexpr Shape d{3, 33, 2, 2};
    for (auto bad : {Shape{0, 1, 1, 1}, Shape{1, 0, 1, 1}, Shape{1, 1, 0, 1}, Shape{1, 1, 1, 0}})
        rejects([&] { Plan<float>(bad, 1); });
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    for (auto bad : {Shape{max_size, 1, 1, 1}, Shape{1, max_size, 1, 1},
                     Shape{1, 1, max_size, 1}, Shape{1, 1, 1, max_size},
                     Shape{12, max_size / 32, 1, 1}})
        rejects<std::overflow_error>([&] { Plan<float>(bad, 1); });
    rejects([&] { Plan<float>(d, std::numeric_limits<float>::infinity()); });
    rejects([&] { Plan<float>(d, std::numeric_limits<float>::quiet_NaN()); });
    rejects([&] { Plan<double>(d, 1, Backend::avx2); });
    if (!avx2_available()) rejects([&] { Plan<float>(d, 1, Backend::avx2); });

    Plan<float> plan(d, 1);
    test::Fixture<float> f(d);
    auto w = f.weights();
    auto g = f.grads();
    Workspace<float> space(f.scratch);
    Workspace<float> short_pass(std::span<float>(f.scratch).first(3));
    Workspace<float> just_forward(std::span<float>(f.scratch).first(4));
    Workspace<float> overlap(std::span<float>(f.x).subspan(1));
    const auto prior = f;
    rejects([&] { plan.forward({w.base.first(5), w.a, w.b}, f.x, f.y, space); });
    rejects([&] { plan.forward({w.base, w.a.first(65), w.b}, f.x, f.y, space); });
    rejects([&] { plan.forward({w.base, w.a, w.b.first(5)}, f.x, f.y, space); });
    rejects([&] { plan.forward(w, f.x, {}, space); });
    rejects([&] { plan.forward(w, {}, f.y, space); });
    rejects([&] { plan.forward(w, f.x, f.y, short_pass); });
    rejects([&] { plan.forward(w, f.x, f.y, overlap); });
    rejects([&] { plan.forward(w, f.x, std::span<float>(f.x).subspan(60), space); });
    rejects([&] { plan.backward(w, f.x, f.dy, g, just_forward); });
    rejects([&] { plan.backward(w, f.x, {}, g, space); });
    rejects([&] { plan.backward(w, f.x, f.dy, {g.da, g.db, f.x}, space); });
    rejects([&] { plan.backward(w, f.x, f.dy, {g.da, g.db, g.da}, space); });
    rejects([&] { plan.backward(w, f.x, f.dy, {f.a, g.db, g.dx}, space); });
    rejects([&] { plan.backward(w, f.x, f.dy, {g.da, {}, g.dx}, space); });
    rejects([&] { plan.backward(w, f.x, f.dy, {g.da.first(1), g.db, g.dx}, space); });
    rejects([&] { plan.backward(w, f.x, f.dy, {g.da, g.db, {}}, space); });
    CHECK(f.x == prior.x && f.y == prior.y && f.a == prior.a && f.b == prior.b);
    CHECK(f.dx == prior.dx && f.da == prior.da && f.db == prior.db);
    CHECK(space.peak_bytes() == 0 && f.scratch == prior.scratch);
    plan.forward(w, f.x, f.y, just_forward);
    CHECK(just_forward.peak_bytes() == 4 * sizeof(float));
}

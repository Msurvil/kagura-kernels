#include "support.hpp"

#include <limits>

using namespace test;

int main() {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    Model model(5, 7, 2);
    auto w = model.weights();
    auto project = [&] { dora::forward(w, model.x, model.y, model.scratch); };
    for (auto length : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
        w.inputs = length;
        rejects(project);
        w = model.weights();
        w.outputs = length;
        rejects(project);
        w = model.weights();
    }
    w.rank = std::numeric_limits<std::size_t>::max();
    rejects(project);
    w = model.weights();
    w.a = w.a.subspan(1);
    rejects(project);
    w = model.weights();
    w.scale = inf;
    rejects(project);
    w = model.weights();
    rejects([&] { dora::effective_weights(w, model.y); });
    rejects([&] { dora::forward(w, model.x, model.y, {}); });
    auto gradients = model.gradients();
    gradients.db = gradients.db.first(1);
    rejects([&] { dora::backward(w, model.x, model.dy, gradients, model.scratch); });
    rejects([&] { model.differentiate(static_cast<dora::NormGradient>(42)); });
    rejects([&] { model.project(static_cast<dora::Backend>(42)); });
    if (!dora::avx2_available())
        rejects<std::runtime_error>([&] { model.project(dora::Backend::avx2); });

    std::fill(model.base.begin(), model.base.end(), 0.0);
    model.scale = 0;
    rejects<std::domain_error>([&] { model.project(); });
    rejects<std::domain_error>([&] { model.differentiate(); });
    model.base[0] = nan;
    rejects<std::domain_error>([&] { model.project(); });

    Distribution d(70, 64);
    for (const auto options : {dora::LossOptions{0, 1, 1}, {-1, 1, 1}, {inf, 1, 1},
                               {1, -1, 1}, {1, 1, nan}, {1, inf, 0}})
        rejects([&] { d.evaluate(options); });
    rejects([&] { (void)dora::distill(d.teacher(), d.logits, {}); });
    rejects([&] { (void)dora::distill({{}, {}, 1.0}, d.logits, d.gradient); });
    rejects([&] { (void)dora::distill({d.ids, {}, d.tail}, d.logits, d.gradient); });
    for (auto invalid : {inf, -inf, nan}) {
        const auto saved = d.logits[69];
        d.logits[69] = invalid;
        rejects([&] { d.evaluate(); });
        d.logits[69] = saved;
        d.logits[4] = invalid;
        rejects([&] { d.evaluate(); });
        d.logits[4] = 0;
    }
    const auto original = d;
    d.ids.back() = d.ids.front();
    rejects([&] { d.evaluate(); });
    d.ids.back() = 70;
    rejects([&] { d.evaluate(); });
    for (double invalid : {-0.01, 1.4, nan, inf}) {
        d = original;
        d.probabilities[2] = invalid;
        rejects([&] { d.evaluate(); });
        d = original;
        d.tail = invalid;
        rejects([&] { d.evaluate(); });
    }
    Distribution oversized(66, 65);
    rejects([&] { oversized.evaluate(); });
    Distribution dense(3, 3);
    dense.probabilities = {0, 0, 0};
    dense.tail = 1;
    rejects([&] { dense.evaluate(); });

    // Unaligned spans with sentinel values immediately beside both outputs.
    Values buf(7, 93.0);
    Values out(9, 82.0);
    Model unaligned(5, 7, 2);
    dora::forward(unaligned.weights(), unaligned.x, std::span(out).subspan(1, 7),
                  std::span(buf).subspan(1, 5));
    CHECK(buf.front() == 93.0 && buf.back() == 93.0);
    CHECK(out.front() == 82.0 && out.back() == 82.0);
    Distribution guarded(7, 4);
    (void)dora::distill(guarded.teacher(), guarded.logits, std::span(out).subspan(1, 7));
    CHECK(out.front() == 82.0 && out.back() == 82.0);
}

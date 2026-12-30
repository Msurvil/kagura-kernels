#include "test.hpp"
#include <limits>

namespace test {
template<class F>
bool rejects(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}
} // namespace test

int main() {
    using kquant::SB4;
    kquant::Engine engine;
    CHECK(test::rejects([] { kquant::Engine bad(0); }));
    sample::Data<SB4> d({1, 256, 1});
    d.result[0] = 13;
    for (auto s : {kquant::Shape{1, 255, 1}, {1, 0, 1}, {1, 256, 0}, {1, 256, 9},
                   {std::numeric_limits<std::size_t>::max(), 256, 1}, {1, 512, 1}}) {
        CHECK(test::rejects([&] { engine.gemv<SB4>(s, d.weights, d.q, d.result); }));
    }
    CHECK(test::rejects([&] { engine.gemv<SB4>(d.shape, {}, d.q, d.result); }));
    CHECK(test::rejects([&] { engine.gemv<SB4>(d.shape, d.weights, {}, d.result); }));
    CHECK(test::rejects([&] { engine.gemv<SB4>(d.shape, d.weights, d.q, {}); }));
    CHECK(test::rejects([&] { kquant::float_reference<SB4, float>(d.shape, d.weights, {}, d.result); }));
    CHECK(test::rejects([&] { d.run(engine, static_cast<kquant::Backend>(33)); }));
    for (auto b : {kquant::Backend::vnni, kquant::Backend::avx2})
        if (!kquant::available(b)) CHECK(test::rejects([&] { d.run(engine, b); }));
    engine.gemv<SB4>({0, 256, 1}, {}, d.q, {});
    CHECK(d.result[0] == 13);
    std::array<float, 32> values{};
    for (auto v : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        values[31] = v;
        CHECK(test::rejects([&] { kquant::quantize(values); }));
    }
    sample::Data<SB4> odd({3, 512, 5});
    std::array<float, 17> out{};
    out.front() = 5;
    out.back() = 11;
    engine.gemv<SB4>(odd.shape, odd.weights, odd.q, std::span(out).subspan(1, 15));
    CHECK(out.front() == 5 && out.back() == 11);
}

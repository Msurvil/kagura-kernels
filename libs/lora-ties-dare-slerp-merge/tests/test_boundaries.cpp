#include "support.hpp"

#include <limits>

int main() {
    using Invalid = std::invalid_argument;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    test::Data<double> data(3, 4, {1, 2});
    auto& inputs = data.inputs;
    using Work = lora::Workspace<double>;
    constexpr lora::Shape s{3, 4, 2};
    for (auto shape : {lora::Shape{0, 4, 1}, {3, 0, 1}, {3, 4, 0}, {3, 4, 4}})
        test::rejects<Invalid>([&]{ Work work(shape, inputs); });
    test::rejects<std::length_error>([&]{ Work work({limit, 2, 1}, inputs); });
    test::rejects<Invalid>([&]{ Work work(s, {inputs.data(), 1}); });
    for (double v : {-0.1, 1.1, nan}) {
        test::rejects<Invalid>([&]{ Work work(s, inputs, {.keep_fraction=v}); });
        test::rejects<Invalid>([&]{ Work work(s, inputs, {.t=v}); });
        test::rejects<Invalid>([&]{ Work work(s, inputs, {.drop_probability=v}); });
    }
    test::rejects<Invalid>([&]{ Work work(s, inputs, {.drop_probability=1}); });
    if (!lora::avx2_available())
        test::rejects<Invalid>([&]{ Work work(s, inputs, {.backend=lora::Backend::AVX2}); });

    Work work(s, inputs);
    test::Vector a(8), b(6), delta(12);
    test::rejects<Invalid>([&]{ work.delta(inputs, b); });
    test::rejects<Invalid>([&]{ work.merge(inputs, b, a); });
    test::rejects<Invalid>([&]{ work.merge(inputs, a, b, a); });
    test::rejects<std::domain_error>([&]{ work.delta(inputs, delta, std::array{nan, 1.0}); });
    test::Data<double> more(3, 4, {2, 2});
    test::rejects<Invalid>([&]{ work.merge(more.inputs, a, b); });
    Work ties(s, inputs, {lora::Method::TIES});
    test::rejects<Invalid>([&]{ ties.delta(inputs, delta, std::array{1.0, 1.0}); });
    inputs[0].rank = 0;
    test::rejects<Invalid>([&]{ work.merge(inputs, a, b); });
    inputs[0].rank = 2;
    test::rejects<Invalid>([&]{ work.delta(inputs, delta); });
    inputs[0].rank = 1;
    inputs[0].alpha = nan;
    test::rejects<Invalid>([&]{ work.merge(inputs, a, b); });
    inputs[0].alpha = 1;
    data.b[0][1] = nan;
    test::rejects<std::domain_error>([&]{ work.delta(inputs, delta); });
}

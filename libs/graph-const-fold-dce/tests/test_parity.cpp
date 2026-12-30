#include "check.hpp"

#include <random>
#include <type_traits>

using namespace gcfd;

namespace test {

template<class T>
std::vector<T> evaluate(const Graph& g, T input) {
    std::vector<T> values;
    for (const auto& n : g.nodes) {
        const auto [a, b, c] = n.inputs;
        T value{};
        switch (n.op) {
        case Op::input_i64: case Op::input_f64: value = input; break;
        case Op::const_i64: value = static_cast<T>(n.integer); break;
        case Op::const_f64: value = static_cast<T>(n.real); break;
        case Op::add: value = values.at(a) + values.at(b); break;
        case Op::sub: value = values.at(a) - values.at(b); break;
        case Op::mul: value = values.at(a) * values.at(b); break;
        case Op::div: value = values.at(a) / values.at(b); break;
        case Op::select: value = values.at(a) != 0 ? values.at(b) : values.at(c); break;
        default: CHECK(false);
        }
        values.push_back(value);
    }
    std::vector<T> outputs;
    for (Id id : g.outputs) outputs.push_back(values.at(id));
    return outputs;
}

template<class T>
void parity() {
    constexpr bool fp = std::is_same_v<T, double>;
    std::mt19937 random(73531);
    for (int trial = 0; trial < 64; ++trial) {
        Graph g{{{Op::input_i64}, Node::i64(0), Node::i64(-1),
                 {fp ? Op::input_f64 : Op::input_i64}}, {}};
        for (int k = 0; k < 128; ++k) {
            const auto a = static_cast<Id>(3 + random() % (g.nodes.size() - 3));
            const auto pick = random() % 5;
            const int factor = static_cast<int>(random() % 17) - 8;
            const int operand = pick == 3 ? 3 : pick == 2 ? factor % 2 : factor;
            const Id b = g.add(fp ? Node::f64(pick == 3 ? 3.0 : operand / 1.3) : Node::i64(operand));
            constexpr Op ops[]{Op::add, Op::sub, Op::mul, Op::div};
            const Id id = pick == 4 ? g.add({Op::select, static_cast<Id>(random() % 3), a, b})
                                    : g.add({ops[pick], a, b});
            if (k % 5 == 0) g.outputs.push_back(id);
        }
        Graph optimized = g;
        CHECK(test::run(optimized).changed());
        CHECK(!test::run(optimized).changed());
        for (int x : {-7, 0, 13}) {
            const auto ref = test::evaluate<T>(g, static_cast<T>(x));
            const auto actual = test::evaluate<T>(optimized, static_cast<T>(x));
            CHECK(ref.size() == actual.size());
            for (std::size_t j = 0; j < ref.size(); ++j)
                CHECK(std::bit_cast<std::uint64_t>(ref[j]) == std::bit_cast<std::uint64_t>(actual[j]));
        }
    }
}
} // namespace test

int main() {
    test::parity<std::int64_t>();
    test::parity<double>();
    return 0;
}

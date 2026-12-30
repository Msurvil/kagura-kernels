#include "check.hpp"

#include <limits>

int main() {
    using ir::DType;
    using ir::TensorType;
    constexpr ir::Dim limit = std::numeric_limits<ir::Dim>::max();
    const TensorType widest{DType::i8, {limit}};
    CHECK(widest.bytes() == limit);
    CHECK(TensorType(DType::f64, {limit / 8}).bytes() == limit - 7);
    CHECK(TensorType(DType::f64, {limit, limit, 0}).bytes() == 0);
    THROWS(std::overflow_error, TensorType(DType::f64, {limit / 8 + 1}));
    THROWS(std::overflow_error, TensorType(DType::i8, {2, limit}));
    const TensorType rank8{DType::i32, {1, 2, 3, 4, 5, 6, 7, 8}};
    CHECK(rank8.shape().size() == TensorType::max_rank && rank8.elements() == 40320);
    THROWS(std::invalid_argument, TensorType(DType::i8, {1, 1, 1, 1, 1, 1, 1, 1, 1}));

    ir::Graph g;
    g.input(widest);
    CHECK(ir::serialize(g.view()).find("i8[18446744073709551615]") != std::string::npos);
    const auto a = g.input({DType::i8, {limit, 0}});
    const auto b = g.input({DType::i8, {0, 2}});
    THROWS(std::overflow_error, g.matmul(a, b));
    const auto c = g.input({DType::i8, {2, 1}});
    THROWS(std::overflow_error, g.add({0}, c));
    THROWS(std::overflow_error, g.cast({0}, DType::f16));

    constexpr std::size_t count = 100000;
    g.clear();
    g.reserve(count, 1);
    auto last = g.input({DType::i32});
    for (std::size_t i = 1; i < count; ++i) last = g.relu(last);
    g.output(last);
    ir::Workspace work;
    const auto order = work.topological_sort(g.view());
    CHECK(order.size() == count);
    for (std::size_t i = 0; i < count; ++i) CHECK(order[i].id == i);
    return 0;
}

#include "test_support.hpp"

namespace tests {

template<class T>
void tails() {
    for (std::size_t dim = 1; dim <= 135; ++dim) {
        const auto window = 8 + dim % 17;
        for (const std::size_t group : {1U, 2U, 3U}) {
            Example<T> ex({window, window, window - 2, 4, group, 1, dim}, 321);
            ex.compare();
        }
    }
}

} // namespace tests

int main() {
    tests::tails<float>();
    tests::tails<dm::BFloat16>();
    tests::tails<dm::Float16>();
}

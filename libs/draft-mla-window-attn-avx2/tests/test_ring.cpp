#include "test_support.hpp"

namespace tests {

template<class T>
void rotations(std::size_t window, std::size_t capacity) {
    dm::Config c{window, capacity, 0, std::min(window, std::size_t{3}), 6, 2, 33};
    Example<T> contiguous(c);
    contiguous.compare();
    for (std::size_t first = 0; first < capacity; ++first) {
        c.first = first;
        Example<T> rotated(c);
        rotated.compare();
        tests::check(rotated.out == contiguous.out, "rotation changed the result");
    }
}

} // namespace tests

int main() {
    tests::rotations<float>(1, 11);
    tests::rotations<dm::Float16>(7, 7);
    tests::rotations<dm::BFloat16>(16, 27);
    tests::rotations<float>(33, 47);
    tests::rotations<float>(384, 384);
}

#include "support.hpp"

namespace test {

template<class Block>
void verify_descent() {
    test::random_stream stream;
    double initial = 0, refined = 0;
    unsigned improved = 0;
    for (unsigned i = 0; i < 128; ++i) {
        const auto x = stream.signal();
        const double one = test::loss<Block>(x, 1, {}, {});
        const double two = test::loss<Block>(x, 2, {}, {});
        const double four = test::loss<Block>(x, 4, {}, {});
        CHECK(four <= two && two <= one);
        initial += one;
        refined += two;
        improved += two < one;
    }
    std::printf("%zu bytes: MSE %.9g -> %.9g, %u/128 strictly improved\n",
                sizeof(Block), initial / 128, refined / 128, improved);
    CHECK(refined < initial);
    CHECK(improved > 96);
}

} // namespace test

int main() {
    test::verify_descent<iq::block15>();
    test::verify_descent<iq::block20>();
}

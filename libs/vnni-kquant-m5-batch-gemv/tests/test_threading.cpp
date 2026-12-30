#include "test.hpp"
#include <algorithm>

int main() {
    kquant::Engine single, parallel(4);
    test::formats([&]<class W> {
        for (auto rows : {1u, 2u, 3u, 11u, 24u}) {
            for (auto m : {1u, 5u, 8u}) {
                sample::Data<W> d({rows, 5632, m});
                test::backends([&](auto b) {
                    d.run(single, b);
                    const auto baseline = d.result;
                    for (int repeat = 0; repeat < 4; ++repeat) {
                        std::fill(d.result.begin(), d.result.end(), -12345.f);
                        d.run(parallel, b);
                        CHECK(d.result == baseline);
                    }
                });
            }
        }
    });
}

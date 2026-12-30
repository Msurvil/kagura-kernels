#include "test.hpp"
#include <algorithm>

int main() {
    kquant::Engine engine;
    double worst = 1;
    float error = 0;
    test::formats([&]<class W> {
        for (unsigned m = 1; m <= 8; ++m) {
            for (unsigned width : {256, 768, 5120, 5376}) {
                sample::Data<W> d({9, width, m}, width + m);
                d.run(engine, kquant::Backend::scalar);
                const auto gold = d.result;
                std::vector<float> fp(gold.size());
                kquant::float_reference<W, float>(d.shape, d.weights, d.input, fp);
                test::backends([&](auto b) {
                    d.run(engine, b);
                    const auto sim = sample::cosine(d.result, fp);
                    CHECK(sim >= .999);
                    worst = std::min(worst, sim);
                    for (std::size_t i = 0; i < gold.size(); ++i) {
                        const auto diff = std::abs(d.result[i] - gold[i]);
                        CHECK(diff <= 1e-4f);
                        error = std::max(error, diff);
                    }
                });
            }
        }
    });
    std::printf("AVX2 %d, VNNI %d, minimum cosine %.9f, maximum Q8 error %.9g\n",
                kquant::available(kquant::Backend::avx2), kquant::available(kquant::Backend::vnni),
                worst, error);
}

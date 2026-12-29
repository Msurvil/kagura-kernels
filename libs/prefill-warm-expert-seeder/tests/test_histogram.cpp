#include "check.hpp"

#include <array>
#include <limits>

namespace ws = warm_seeder;

int main() {
    ws::Histogram histogram(2, 4, 3, ws::Weighting::exponential(1));
    CHECK(histogram.layers() == 2 && histogram.experts() == 4 && histogram.tokens() == 3);
    const std::array<ws::ExpertId, 2> ids{3, 1};
    const std::array gates{0.25f, 0.75f};
    CHECK(histogram.add(1, {2, ids, gates}));
    CHECK(histogram.add(1, {0, ids, gates}));
    test::add(histogram, 0, 1, 3, 2);
    test::add(histogram, 1, 1, 1, 0);
    CHECK(histogram.utility(0)[3] == 1);
    CHECK(histogram.frequency(0)[3] == 1);
    CHECK(histogram.utility(1)[3] == 0.3125);
    CHECK(histogram.utility(1)[1] == 0.9375);
    CHECK(histogram.frequency(1)[3] == 2);
    CHECK(histogram.frequency(1)[1] == 3);
    CHECK(histogram.utility(1)[0] == 0 && histogram.frequency(1)[2] == 0);

    const std::array<ws::ExpertId, 2> duplicate{3, 3}, invalid{3, 4};
    const std::array<ws::ExpertId, 1> one{3};
    CHECK(!histogram.add(2, {0, ids, gates}));
    CHECK(!histogram.add(1, {3, ids, gates}));
    CHECK(!histogram.add(1, {0, {}, {}}));
    CHECK(!histogram.add(1, {1, one, gates}));
    CHECK(!histogram.add(1, {1, invalid, gates}));
    CHECK(!histogram.add(1, {1, duplicate, gates}));
    for (float value : {-0.01f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
        const std::array bad{1.0f, value};
        CHECK(!histogram.add(1, {1, ids, bad}));
    }
    CHECK(histogram.frequency(1)[3] == 2 && histogram.frequency(1)[1] == 3);
    CHECK(histogram.utility(1)[3] == 0.3125 && histogram.utility(1)[1] == 0.9375);
    CHECK(histogram.add(1, {1, ids, gates}));
    CHECK(histogram.utility(1)[3] == 0.4375);
    histogram.clear();
    for (std::size_t layer = 0; layer < histogram.layers(); ++layer) {
        for (std::size_t id = 0; id < histogram.experts(); ++id) {
            CHECK(histogram.frequency(layer)[id] == 0 && histogram.utility(layer)[id] == 0);
        }
    }
    test::add(histogram, 0, 0, 0);
    CHECK(histogram.utility(0)[0] == 0.25);
}

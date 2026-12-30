#include "check.hpp"

int main() {
    const gla::Tensor tensors[]{{8, 0, 8}, {5, 1, 2}, {7, 1, 4, true}, {12, 3}, {0, 2}};
    const gla::Use uses[]{{1, 4}, {0, 2}, {1, 2}, {0, 1}, {1, 4}, {2, 3}};
    gla::Interval ranges[5]{};
    CHECK(gla::analyze(6, tensors, uses, ranges) == gla::Status::ok);
    const gla::Interval expected[]{{0, 2, 8, 8}, {1, 4, 5, 2}, {1, 6, 7, 4}, {3, 3, 12}, {2, 2, 0}};
    for (std::size_t i = 0; i < std::size(tensors); ++i) {
        CHECK(ranges[i].first == expected[i].first && ranges[i].last == expected[i].last);
        CHECK(ranges[i].bytes == expected[i].bytes && ranges[i].alignment == expected[i].alignment);
    }
    CHECK(gla::analyze(0, {}, {}, {}) == gla::Status::ok);
    const gla::Tensor input[]{{1, 0, 1, true}};
    CHECK(gla::analyze(0, input, {}, ranges) == gla::Status::ok);
    CHECK(ranges[0].first == 0 && ranges[0].last == 0);
    return 0;
}

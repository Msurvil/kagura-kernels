#include "check.hpp"

int main() {
    using gla::Status;
    gla::Tensor tensors[]{{12, 2}};
    gla::Interval ranges[1]{};
    CHECK(gla::analyze(2, tensors, {}, {}) == Status::insufficient_storage);
    CHECK(gla::analyze(1, tensors, {}, ranges) == Status::invalid_producer);
    for (auto use : {gla::Use{1, 3}, gla::Use{0, 2}, gla::Use{0, 1}, gla::Use{0, 4}}) {
        CHECK(gla::analyze(3, tensors, {&use, 1}, ranges) == Status::invalid_use);
    }
    std::size_t offsets[]{99};
    gla::Scratch scratch[1];
    for (auto alignment : {0u, 3u, 12u}) {
        tensors[0].alignment = alignment;
        CHECK(gla::analyze(2, tensors, {}, ranges) == Status::invalid_alignment);
        ranges[0] = {0, 0, 0, alignment};
        CHECK(gla::plan(ranges, offsets, scratch).status == Status::invalid_alignment);
    }
    ranges[0] = {2, 1, 1};
    CHECK(gla::plan(ranges, offsets, scratch).status == Status::invalid_interval);
    CHECK(gla::plan(ranges, {}, scratch).status == Status::insufficient_storage);
    CHECK(gla::plan(ranges, offsets, {}).status == Status::insufficient_storage);
    CHECK(offsets[0] == 99);
    return 0;
}

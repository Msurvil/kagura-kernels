#include "support.hpp"

int main() {
    using Status = gt::Status;
    constexpr gt::Matmul mm{1, 1, 1};
    for (auto axis : {&gt::Conv2D::height, &gt::Conv2D::width, &gt::Conv2D::in_channels,
                      &gt::Conv2D::out_channels, &gt::Conv2D::kernel_h, &gt::Conv2D::kernel_w,
                      &gt::Conv2D::stride_h, &gt::Conv2D::stride_w}) {
        gt::Conv2D op{1, 1, 1, 1, 1, 1};
        op.*axis = 0;
        CHECK(gt::solve(op).status == Status::invalid_shape);
    }
    CHECK(gt::solve(gt::Matmul{0, 1, 1}).status == Status::invalid_shape);
    for (u32 size : {0u, 3u, 128u})
        CHECK(gt::solve(gt::Matmul{2, 3, 4, size}).status == Status::invalid_element_size);
    for (auto cache : {gt::CacheHierarchy{{0, 256, 512}}, gt::CacheHierarchy{{256, 1024, 512}},
                       gt::CacheHierarchy{{512, 256, 512}}, gt::CacheHierarchy{{256, 256, 256}, 0},
                       gt::CacheHierarchy{{256, 256, 256}, 24},
                       gt::CacheHierarchy{{256, 256, 256}, 64, 0},
                       gt::CacheHierarchy{{256, 256, 256}, 64, 101}}) {
        const auto plan = gt::solve(mm, cache);
        CHECK(!plan && plan.status == Status::invalid_cache);
    }
    CHECK(gt::solve(mm, {{239, 256, 512}}).status == Status::insufficient_cache);
    const auto exact = gt::solve(mm, {{240, 240, 240}});
    CHECK(exact);
    for (const auto& level : exact.levels) {
        CHECK(level.budget_bytes == 192);
        CHECK(level.blocked == gt::Estimate{{1, 1, 1, 1}, 192, 3});
    }
    return 0;
}

#include "support.hpp"

int main() {
    constexpr u32 m = 37, n = 29, k = 71;
    const auto plan = gt::solve(gt::Matmul{m, n, k}, {{1536, 6144, 16384}});
    CHECK(plan);
    CHECK(plan.levels[0].blocked.tile.k < k);
    CHECK(plan.levels[2].blocked.tile != plan.extent);

    const auto a = test::values(m * k, 41), b = test::values(k * n, 52);
    std::vector<float> reference(m * n), actual(m * n);
    for (u32 i = 0; i < m; ++i)
        for (u32 j = 0; j < n; ++j)
            for (u32 z = 0; z < k; ++z)
                reference[i * n + j] += a[i * k + z] * b[z * n + j];

    // Store B transposed for the planned kernel.
    std::vector<float> bt(n * k);
    for (u32 z = 0; z < k; ++z)
        for (u32 j = 0; j < n; ++j)
            bt[j * k + z] = b[z * n + j];
    gt::for_each_tile(plan, [&](gt::Block block) {
        const auto [lo, hi] = block;
        for (u32 i = lo.w; i < hi.w; ++i)
            for (u32 j = lo.n; j < hi.n; ++j)
                for (u32 z = lo.k; z < hi.k; ++z)
                    actual[i * n + j] += a[i * k + z] * bt[j * k + z];
    });
    CHECK(actual == reference);
    return 0;
}

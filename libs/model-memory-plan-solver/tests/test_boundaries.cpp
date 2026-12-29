#include "support.hpp"

#include <bit>

int main() {
    using namespace mem_plan;
    constexpr auto max = std::numeric_limits<Bytes>::max();
    CHECK(mem_plan::packed_bytes(max, Precision::fp8) == max);
    CHECK(mem_plan::packed_bytes(max, Precision::mxfp4) == (Bytes{1} << 63));
    CHECK(mem_plan::packed_bytes(max, Precision::bit1_5) == 3 * (Bytes{1} << 60));
    CHECK(mem_plan::packed_bytes(0, Precision::int2) == 0);
    CHECK(mem_plan::packed_bytes(5, Precision::int2) == 2);
    CHECK(mem_plan::packed_bytes(6, Precision::bit1_5) == 2);
    CHECK(mem_plan::packed_bytes(5, Precision::bit1_5) == 1);

    Problem empty;
    test::verify(empty, mem_plan::solve(empty));
    empty.hardware.os_reserve = 1;
    empty.hardware.wddm_headroom = 2;
    const auto no_room = mem_plan::solve(empty);
    CHECK(!no_room.feasible() && no_room.shortfall.ram == 1 && no_room.shortfall.vram == 2);

    auto p = test::fixture();
    p.hardware.vram_total--;
    p.hardware.nvme_total -= 2 * MiB + 1;
    p.hardware.ram_total -= 8 * MiB;
    p.hardware.pinned_limit -= 3 * MiB + 7;
    const auto insufficient = mem_plan::solve(p);
    CHECK(!insufficient.feasible() && insufficient.layers.empty());
    const auto& s = insufficient.shortfall;
    CHECK(s.vram == 1 && s.ram == 2 * MiB && s.pinned == 7 && s.nvme == 2 * MiB + 1);
    p.hardware.vram_total += s.vram;
    p.hardware.ram_total += s.ram;
    p.hardware.pinned_limit += s.pinned;
    p.hardware.nvme_total += s.nvme;
    const auto exact = mem_plan::solve(p);
    test::verify(p, exact);
    CHECK(exact.pageable_slots == 0 && exact.pinned_slots == 0);

    Problem many;
    constexpr auto n = std::numeric_limits<std::uint32_t>::max();
    many.request.min_dyn_slots = n - 1;
    many.model.layers = {{0, 0, n, 16, 1}};
    many.hardware = {3ULL * n, 3, 3ULL * n};
    const auto large = mem_plan::solve(many);
    test::verify(many, large);
    CHECK(large.layers[0].dyn_vram_slots == n - 1);

    auto invalid = [](auto change) {
        auto input = test::fixture();
        change(input);
        test::expect_throw<std::invalid_argument>([&] { mem_plan::solve(input); });
    };
    invalid([](Problem& x) { x.request.min_dyn_slots = 5; });
    invalid([](Problem& x) { x.request.page_tokens = 0; });
    invalid([](Problem& x) { x.request.concurrency = 0; });
    invalid([](Problem& x) { x.model.layers.front().active_experts = 0; });
    invalid([](Problem& x) { x.staging.clear(); });
    invalid([](Problem& x) { x.staging[0].exposed_fraction = 1.1; });
    invalid([](Problem& x) { x.hardware.pageable_gib_s = 0; });
    invalid([](Problem& x) { x.model.layers[0].sensitivity.rank_exponent = -1; });
    invalid([](Problem& x) {
        constexpr auto nan = std::bit_cast<double>(0x7ff8000000000000ULL);
        x.request.kl_penalty_us = nan;
    });
    p.request.min_ctx_pages = max;
    test::expect_throw<std::overflow_error>([&] { mem_plan::solve(p); });
    p = test::fixture();
    p.model.layers.front().expert_params = max;
    test::expect_throw<std::overflow_error>([&] { mem_plan::solve(p); });
    p = test::fixture();
    p.model.fixed_pageable = max;
    test::expect_throw<std::overflow_error>([&] { mem_plan::solve(p); });
}

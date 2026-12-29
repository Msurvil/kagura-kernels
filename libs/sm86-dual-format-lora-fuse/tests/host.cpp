// SPDX-License-Identifier: MIT
#include "workload.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

std::size_t allocation_count() noexcept;

namespace {
using namespace workload;

void formats() {
    for (unsigned i = 0; i < 65536; ++i) {
        const auto code = static_cast<std::uint16_t>(i);
        const float h = from_fp16(code);
        const float b = from_bf16(code);
        if ((i & 0x7fffu) > 0x7c00u) require(std::isnan(h), "fp16 NaN");
        else require(to_fp16(h) == code, "fp16 round trip");
        if ((i & 0x7fffu) > 0x7f80u) require(std::isnan(b), "bf16 NaN");
        else require(to_bf16(b) == code, "bf16 round trip");
    }
    require(to_fp16(1.0f + 0x1p-11f) == 0x3c00 && to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02,
            "fp16 ties");
    require(to_fp16(0x1p-25f) == 0 && to_fp16(3 * 0x1p-25f) == 2 &&
            from_fp16(1) == 0x1p-24f && from_fp16(1024) == 0x1p-14f, "fp16 subnormals");
    require(to_fp16(65504.0f) == 0x7bff && to_fp16(65520.0f) == 0x7c00, "fp16 overflow");
    require(to_bf16(1.0f + 0x1p-8f) == 0x3f80 && to_bf16(1.0f + 3 * 0x1p-8f) == 0x3f82,
            "bf16 ties");
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    require(std::isnan(from_fp16(to_fp16(nan))) && std::isnan(from_bf16(to_bf16(nan))), "NaN");
}

void parity(unsigned rank) {
    float worst = 0;
    for (unsigned m : {1u, 4u, 5u, 8u}) {
        for (auto type : types) {
            Workload w(m, rank, type, type);
            for (auto mask : masks) {
                w.set_mask(mask);
                w.out = w.base;
                const auto ref = expected(w);
                require(accumulate(w.problem()) == Status::ok, "FP32 rejected workload");
                worst = std::max(worst, compare(w, ref));
            }
        }
    }
    std::printf("r=%u max_abs_err=%.9g\n", rank, static_cast<double>(worst));
}

void check_masks() {
    Workload w(5, 32);
    w.set_mask(Mask::mixed);
    for (unsigned j : {1u, 3u, 5u}) {
        w.slots[ids[j]] = {UINT64_MAX, UINT64_MAX, std::numeric_limits<float>::quiet_NaN()};
    }
    for (std::size_t i = 0; i < w.routes.size(); ++i) {
        const auto id = w.routes[i];
        if (id == 7 || id == 32 || id == 64) {
            w.base[i * intermediate] = -0.0f;
            w.base[i * intermediate + 1] = std::bit_cast<float>(0x7fc12345u);
        }
    }
    w.out = w.base;
    const auto ref = expected(w);
    require(accumulate(w.problem()) == Status::ok, "inactive offsets validated");
    compare(w, ref);

    w.set_mask(Mask::none);
    w.out = w.base;
    auto p = w.problem();
    p.a = {};
    p.b = {};
    require(accumulate(p) == Status::ok && oracle(p) == Status::ok, "empty inactive pools");
    require(std::memcmp(w.base.data(), w.out.data(), w.out.size() * sizeof(float)) == 0,
            "inactive output changed");
}

void slot_symmetry() {
    Workload w(4, 32, DType::bf16, DType::fp16);
    w.set_mask(Mask::mixed);
    require(accumulate(w.problem()) == Status::ok, "first pass");
    const auto first = w.out;
    w.out = w.base;
    for (unsigned j = 0; j < 3; ++j) std::swap(w.slots[ids[j]], w.slots[ids[j + 3]]);
    w.words.fill(0);
    for (auto& id : w.routes) {
        const auto index = static_cast<unsigned>(std::find(ids.begin(), ids.end(), id) - ids.begin());
        id = ids[(index + 3) % routes_per_token];
        if (index % 2 == 0) w.words[id / 32] |= 1u << (id % 32);
    }
    require(accumulate(w.problem()) == Status::ok && w.out == first, "core/LRU asymmetry");
}

void bounds() {
    Workload w(1, 16);
    auto reject = [&](Problem bad, Status expected_error) {
        require(validate(bad) == expected_error && accumulate(bad) == expected_error &&
                oracle(bad) == expected_error, "wrong validation status");
        require(w.out == w.base, "partial write on validation failure");
    };
    const auto p = w.problem();
    auto bad = p;
    for (unsigned m : {0u, 9u, UINT32_MAX}) {
        bad.tokens = m;
        reject(bad, Status::bad_shape);
    }
    bad = p;
    for (unsigned rank : {0u, 8u, 48u, 65u}) {
        bad.rank = rank;
        reject(bad, Status::bad_shape);
    }
    bad = p;
    bad.table.n_core = w.slots.size() + 1;
    reject(bad, Status::bad_table);
    bad = p;
    --bad.table.active_words.size;
    reject(bad, Status::bad_table);
    bad = p;
    bad.table.slots.data = nullptr;
    reject(bad, Status::bad_table);
    bad = p;
    --bad.x.size;
    reject(bad, Status::bad_buffer);
    bad = p;
    --bad.out_f32.size;
    reject(bad, Status::bad_buffer);
    bad = p;
    --bad.route_slots.size;
    reject(bad, Status::bad_buffer);
    bad = p;
    bad.a.type = static_cast<DType>(42);
    reject(bad, Status::bad_adapter);
    bad = p;
    bad.b.data = nullptr;
    reject(bad, Status::bad_adapter);
    bad = p;
    --bad.a.size;
    reject(bad, Status::bad_offset);
    bad = p;
    --bad.b.size;
    reject(bad, Status::bad_offset);
    const auto last = w.routes.back();
    w.routes.back() = 65;
    reject(p, Status::bad_route);
    w.routes.back() = last;
    auto& slot = w.slots[last];
    slot.b_offset = UINT64_MAX;
    reject(p, Status::bad_offset);
    slot.b_offset = 0;
    slot.alpha_over_r = std::numeric_limits<float>::infinity();
    reject(p, Status::bad_scale);
}

void no_allocations() {
    for (unsigned rank : {16u, 32u, 64u}) {
        Workload w(8, rank, DType::fp16, DType::bf16);
        const auto p = w.problem();
        const auto before = allocation_count();
        for (Mask mask : masks) {
            w.set_mask(mask);
            require(accumulate(p) == Status::ok && oracle(p) == Status::ok, "hot path failed");
        }
        require(before == allocation_count(), "hot path allocated");
    }
}

void exact_oracle() {
    for (unsigned rank : {16u, 32u, 64u}) {
        auto w = exact_workload(rank);
        for (auto fn : {accumulate, oracle}) {
            w.out = w.base;
            require(fn(w.problem()) == Status::ok, "exact workload failed");
            check_exact(w);
        }
    }

    // Cancellation distinguishes the FP64 oracle from a second FP32 pass.
    Workload w(1, 16, DType::fp32, DType::fp32);
    std::fill(w.x.begin(), w.x.end(), 1.0f);
    std::fill(w.a.wide.begin(), w.a.wide.end(), 0.0f);
    w.a.wide[0] = 0x1p24f;
    w.a.wide[1] = 1.0f;
    w.a.wide[2] = -0x1p24f;
    w.b.wide[w.slots[0].b_offset] = 1.0f;
    w.out[0] = 1.0f;
    require(oracle(w.problem()) == Status::ok && w.out[0] == -0.25f, "oracle lost precision");
}

void routing() {
    unsigned m = 1;
    for (auto a : types) {
        for (auto b : types) {
            Workload w(m, 16, a, b);
            m = m % max_tokens + 1;
            auto p = w.problem();
            w.routes[1] = w.routes[0];
            w.routes.back() = ids[2];
            w.slots[ids[2]].a_offset += 1;
            w.slots[ids[2]].b_offset += 1;
            const auto ref = expected(w);
            require(accumulate(p) == Status::ok, "mixed adapter types");
            compare(w, ref);
            w.out = w.base;
            w.slots[ids[0]] = w.slots[ids[3]];
            w.set_mask(Mask::mixed);
            const auto after = expected(w);
            require(accumulate(p) == Status::ok, "table update failed");
            compare(w, after);
            require(w.out[0] != ref[0], "stale descriptor");
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name == "formats") formats();
    else if (name == "rank16") parity(16);
    else if (name == "rank32") parity(32);
    else if (name == "rank64") parity(64);
    else if (name == "masks") check_masks();
    else if (name == "slot_symmetry") slot_symmetry();
    else if (name == "bounds") bounds();
    else if (name == "no_allocations") no_allocations();
    else if (name == "oracle") exact_oracle();
    else if (name == "routing") routing();
    else throw std::runtime_error("unknown test");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

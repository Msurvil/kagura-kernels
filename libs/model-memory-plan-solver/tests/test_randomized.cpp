#include "support.hpp"

#include <random>

int main() {
    using namespace mem_plan;
    std::mt19937 gen(312877);
    Solver solver;
    unsigned valid = 0;
    for (unsigned i = 0; i < 1600; ++i) {
        auto pick = [&](unsigned n) { return static_cast<unsigned>(gen() % n); };
        Problem p;
        auto& r = p.request;
        r.page_tokens = 1u << (3 + pick(5));
        r.context_tokens = 4096 + pick(126977);
        r.concurrency = 1 + pick(8);
        r.min_ctx_pages = pick(8192);
        r.min_dyn_slots = pick(4);
        r.kl_penalty_us = pick(50000);
        p.model.fixed_vram = 1 + pick(101) * MiB;
        p.model.fixed_pinned = 1 + pick(121) * MiB;
        p.model.fixed_pageable = pick(100) * MiB;
        p.model.fixed_nvme = 1 + pick(100) * MiB;
        const auto pages = std::max(r.min_ctx_pages,
            Bytes{(r.context_tokens + r.page_tokens - 1) / r.page_tokens} * r.concurrency);
        Hardware& h = p.hardware;
        h.wddm_headroom = pick(2048) * MiB;
        h.os_reserve = pick(8192) * MiB;
        Bytes device = p.model.fixed_vram + h.wddm_headroom;
        Bytes slot = 0, disk = p.model.fixed_nvme;
        const unsigned count = 1 + pick(6);
        for (unsigned j = 0; j < count; ++j) {
            Layer l;
            l.kv_bytes_per_token = 256 * (1 + pick(32));
            l.weight_params = pick(96) * MiB + pick(32);
            l.sensitivity = {0.1 * pick(20), 0.1 * pick(20), 0.1 * (1 + pick(10))};
            device += pages * r.page_tokens * l.kv_bytes_per_token + (3 * l.weight_params + 15) / 16;
            if (pick(5)) {
                l.experts = 3 + pick(6);
                l.active_experts = 1 + pick(l.experts);
                l.expert_params = (1 + pick(32)) * MiB + pick(8);
                const auto minimum = (3 * l.expert_params + 15) / 16;
                slot = std::max(slot, minimum);
                disk += minimum * l.experts;
                device += minimum * r.min_dyn_slots;
            }
            p.model.layers.push_back(l);
        }
        device += slot;
        const Bytes pinned = p.model.fixed_pinned + slot;
        const Bytes host = pinned + p.model.fixed_pageable + h.os_reserve;
        if (i % 4 == 0) {
            h.vram_total = (16 + pick(81)) * GiB;
            h.ram_total = (1 + pick(128)) * GiB;
            h.pinned_limit = (1 + pick(20)) * GiB;
            h.nvme_total = (1 + pick(256)) * GiB;
        } else {
            h.vram_total = device + pick(620) * MiB;
            h.ram_total = host + pick(256) * MiB;
            h.pinned_limit = pinned + pick(150) * MiB;
            h.nvme_total = disk + pick(390) * MiB;
            if (i % 4 == 1) {
                h.vram_total = device - 1;
                if (pick(2)) h.ram_total = host - 1;
                if (pick(2)) h.pinned_limit = pinned - 1;
                if (pick(2)) h.nvme_total = disk - 1;
            }
        }
        const auto& answer = solver.solve(p);
        auto deficit = [](Bytes a, Bytes b) { return a - std::min(a, b); };
        CHECK(answer.shortfall.vram == deficit(device, h.vram_total));
        CHECK(answer.shortfall.ram == deficit(host, h.ram_total));
        CHECK(answer.shortfall.pinned == deficit(pinned, h.pinned_limit));
        CHECK(answer.shortfall.nvme == deficit(disk, h.nvme_total));
        if (answer.feasible()) {
            ++valid;
            test::verify(p, answer);
        } else {
            CHECK(answer.layers.empty());
        }
    }
    CHECK(valid >= 1000 && valid <= 1200);
    std::cout << valid << " feasible and " << 1600 - valid << " infeasible cases verified\n";
}

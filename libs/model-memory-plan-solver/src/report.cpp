#include "mem_plan/report.hpp"

#include <iomanip>
#include <locale>
#include <sstream>

namespace mem_plan {
namespace {

double mib(Bytes size) { return static_cast<double>(size) / MiB; }

// Every byte has a terminating decimal expansion in MiB, even for capacities
// above the range where a double can represent single-byte differences.
std::string exact_mib(Bytes size) {
    auto result = std::to_string(size / MiB);
    Bytes remainder = size % MiB;
    if (remainder) result += '.';
    while (remainder) {
        remainder *= 10;
        result += static_cast<char>('0' + remainder / MiB);
        remainder %= MiB;
    }
    return result;
}

void bar(std::ostream& out, const Plan& p) {
    constexpr std::size_t width = 52;
    const auto total = p.hardware.vram_total;
    std::size_t drawn = 0;
    Bytes cumulative = 0;
    out << "`[";
    auto segment = [&](Bytes size, char mark) {
        cumulative += size;
        const auto end = total ? static_cast<std::size_t>(
            0.5L + width * static_cast<long double>(cumulative) / total) : 0;
        out << std::string(end - drawn, mark);
        drawn = end;
    };
    segment(p.fixed_vram, 'F');
    segment(p.weight_bytes, 'W');
    segment(p.kv_bytes, 'K');
    segment(p.core_bytes, 'C');
    segment(p.dynamic_bytes, 'D');
    segment(p.staging_bytes, 'S');
    segment(p.hardware.wddm_headroom, 'H');
    out << std::string(width - drawn, '.') << "]`\n\n"
        << "F fixed, W weights, K KV, C FP8 core, D LRU, S staging, H headroom, . free\n\n";
}

} // namespace

std::string to_json(const Plan& p) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    const auto& hw = p.hardware;
    const auto& r = p.request;
    const auto& s = p.shortfall;
    out << "{\"feasible\":" << (p.feasible() ? "true" : "false")
        << ",\"context_tokens\":" << r.context_tokens << ",\"concurrency\":" << r.concurrency
        << ",\"page_tokens\":" << r.page_tokens << ",\"min_ctx_pages\":" << r.min_ctx_pages
        << ",\"min_dyn_slots\":" << r.min_dyn_slots << ",\"kl_penalty_us\":" << r.kl_penalty_us
        << ",\"kl\":[" << r.kl[0] << ',' << r.kl[1] << ',' << r.kl[2] << ',' << r.kl[3] << ']'
        << ",\"host_rank_exponent\":" << r.host_rank_exponent << ",\"base_decode_us\":" << r.base_decode_us
        << ",\"vram_gib_s\":" << hw.vram_gib_s << ",\"pinned_gib_s\":" << hw.pinned_gib_s
        << ",\"pageable_gib_s\":" << hw.pageable_gib_s << ",\"nvme_gib_s\":" << hw.nvme_gib_s
        << ",\"nvme_read_us\":" << hw.nvme_read_us
        << ",\"vram_total\":" << hw.vram_total << ",\"ram_total\":" << hw.ram_total
        << ",\"nvme_total\":" << hw.nvme_total << ",\"pinned_limit\":" << hw.pinned_limit
        << ",\"wddm_headroom\":" << hw.wddm_headroom << ",\"os_reserve\":" << hw.os_reserve
        << ",\"shortfall_bytes\":{\"vram\":" << s.vram << ",\"ram\":" << s.ram
        << ",\"pinned\":" << s.pinned << ",\"nvme\":" << s.nvme << '}';
    if (!p.feasible()) {
        out << ",\"shortfall_mib\":{\"vram\":" << exact_mib(s.vram)
            << ",\"ram\":" << exact_mib(s.ram) << ",\"pinned\":" << exact_mib(s.pinned)
            << ",\"nvme\":" << exact_mib(s.nvme) << "}}";
        return out.str();
    }
    out << ",\"vram_used\":" << p.vram_used << ",\"ram_pinned\":" << p.ram_pinned
        << ",\"ram_pageable\":" << p.ram_pageable << ",\"nvme_used\":" << p.nvme_used
        << ",\"fixed_vram\":" << p.fixed_vram << ",\"fixed_pinned\":" << p.fixed_pinned
        << ",\"fixed_pageable\":" << p.fixed_pageable << ",\"fixed_nvme\":" << p.fixed_nvme
        << ",\"weight_bytes\":" << p.weight_bytes << ",\"kv_pages\":" << p.kv_pages
        << ",\"kv_bytes\":" << p.kv_bytes << ",\"core_bytes\":" << p.core_bytes
        << ",\"dynamic_bytes\":" << p.dynamic_bytes << ",\"slot_bytes\":" << p.slot_bytes
        << ",\"staging_buffers\":" << p.staging.buffers
        << ",\"exposed_fraction\":" << p.staging.exposed_fraction
        << ",\"staging_bytes\":" << p.staging_bytes << ",\"pinned_slots\":" << p.pinned_slots
        << ",\"pageable_slots\":" << p.pageable_slots << ",\"pinned_hit\":" << p.pinned_hit
        << ",\"pageable_hit\":" << p.pageable_hit << ",\"latency_us\":" << p.latency_us
        << ",\"tokens_per_second\":" << p.tokens_per_second << ",\"weighted_kl\":" << p.weighted_kl
        << ",\"objective_us\":" << p.objective_us << ",\"layers\":[";
    for (std::size_t i = 0; i < p.layers.size(); ++i) {
        const auto& l = p.layers[i];
        if (i) out << ',';
        out << "{\"index\":" << i << ",\"weights\":\"" << name(l.weights)
            << "\",\"tail\":\"" << name(l.tail) << "\",\"static_core\":" << l.static_core
            << ",\"dyn_vram_slots\":" << l.dyn_vram_slots << ",\"weight_bytes\":" << l.weight_bytes
            << ",\"core_bytes\":" << l.core_bytes << ",\"dynamic_bytes\":" << l.dynamic_bytes
            << ",\"nvme_bytes\":" << l.nvme_bytes << ",\"vram_hit\":" << l.vram_hit
            << ",\"latency_us\":" << l.latency_us << ",\"weighted_kl\":" << l.weighted_kl << '}';
    }
    out << "]}";
    return out.str();
}

std::string to_markdown(const Plan& p) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "## " << p.request.context_tokens << " tokens, C = " << p.request.concurrency << "\n\n";
    if (!p.feasible()) {
        const auto& s = p.shortfall;
        out << "**Infeasible**\n\n| Additional MiB | VRAM | RAM | Pin limit | NVMe |\n"
            << "|---|---:|---:|---:|---:|\n| Required | " << exact_mib(s.vram) << " | "
            << exact_mib(s.ram) << " | " << exact_mib(s.pinned) << " | " << exact_mib(s.nvme)
            << " |\n\nThe pin limit applies within RAM.\n";
        return out.str();
    }
    const auto& hw = p.hardware;
    out << std::fixed << std::setprecision(3)
        << p.tokens_per_second << " tok/s, " << p.latency_us << " us/token, "
        << std::setprecision(6) << p.weighted_kl << " weighted KL, "
        << std::setprecision(3) << p.objective_us << " us objective\n\n";
    bar(out, p);
    out << "| Pool (MiB) | Used | Reserve | Free | Total |\n|---|---:|---:|---:|---:|\n";
    auto pool = [&](const char* label, Bytes used, Bytes reserve, Bytes total) {
        out << "| " << label << " | " << mib(used) << " | " << mib(reserve) << " | "
            << mib(total - used - reserve) << " | " << mib(total) << " |\n";
    };
    pool("VRAM", p.vram_used, hw.wddm_headroom, hw.vram_total);
    pool("RAM", p.ram_pinned + p.ram_pageable, hw.os_reserve, hw.ram_total);
    pool("NVMe", p.nvme_used, 0, hw.nvme_total);
    out << "\n| Allocation (MiB) | Count | VRAM | Pinned | Pageable | NVMe |\n"
        << "|---|---:|---:|---:|---:|---:|\n"
        << "| Fixed | - | " << mib(p.fixed_vram) << " | " << mib(p.fixed_pinned)
        << " | " << mib(p.fixed_pageable) << " | " << mib(p.fixed_nvme) << " |\n"
        << "| Weights | - | " << mib(p.weight_bytes) << " | - | - | - |\n"
        << "| KV pages | " << p.kv_pages << " | " << mib(p.kv_bytes) << " | - | - | - |\n"
        << "| FP8 core | - | " << mib(p.core_bytes) << " | - | - | - |\n"
        << "| Dynamic LRU | - | " << mib(p.dynamic_bytes) << " | - | - | - |\n"
        << "| Staging | " << p.staging.buffers << " | " << mib(p.staging_bytes) << " | "
        << mib(p.staging_bytes) << " | - | - |\n"
        << "| Tier 1 | " << p.pinned_slots << " | - | " << mib(p.slot_bytes * p.pinned_slots)
        << " | - | - |\n| Tier 2.5 | " << p.pageable_slots << " | - | - | "
        << mib(p.slot_bytes * p.pageable_slots) << " | - |\n| Expert image | - | - | - | - | "
        << mib(p.nvme_used - p.fixed_nvme) << " |\n\nHost slot " << mib(p.slot_bytes)
        << " MiB, conditional hits " << p.pinned_hit << " pinned, " << p.pageable_hit << " pageable\n\n"
        << "| Layer | Weights | MiB | Core | MiB | Tail | LRU | MiB | NVMe MiB | Hit | us | KL |\n"
        << "|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|\n";
    for (std::size_t i = 0; i < p.layers.size(); ++i) {
        const auto& l = p.layers[i];
        out << "| " << i << " | " << name(l.weights) << " | " << mib(l.weight_bytes)
            << " | " << l.static_core << " | " << mib(l.core_bytes) << " | " << name(l.tail)
            << " | " << l.dyn_vram_slots << " | " << mib(l.dynamic_bytes) << " | "
            << mib(l.nvme_bytes) << " | " << l.vram_hit << " | " << l.latency_us
            << " | " << std::setprecision(6) << l.weighted_kl << std::setprecision(3) << " |\n";
    }
    return out.str();
}

} // namespace mem_plan

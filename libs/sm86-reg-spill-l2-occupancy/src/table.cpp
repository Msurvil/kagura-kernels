// SPDX-License-Identifier: MIT
#include <smocc/table.hpp>

#include <charconv>
#include <ostream>
#include <type_traits>

namespace smocc {
namespace {
using View = std::string_view;

// Keep the column order, CSV header, and JSON keys in one place.
template<class Emit>
void columns(const Row& row, const Analysis& a, Emit emit) {
    const Kernel& k = row.kernel;
    emit("function", row.function);
    emit("arch", name(row.device.arch));
    emit("status", name(a.status));
    emit("registers_per_thread", k.registers_per_thread);
    emit("block_threads", k.block_threads);
    emit("smem_bytes", k.smem_bytes);
    emit("lmem_bytes", k.lmem_bytes);
    emit("read_bytes", k.read_bytes);
    emit("write_bytes", k.write_bytes);
    emit("flops", k.flops);
    emit("barriers", k.barriers);
    emit("stack_bytes", k.stack_bytes);
    emit("spill_store_bytes", k.spill_store_bytes);
    emit("spill_load_bytes", k.spill_load_bytes);
    emit("spill_violation", a.spill_violation);
    emit("warps_per_block", a.warps_per_block);
    emit("registers_per_warp", a.registers_per_warp);
    emit("registers_per_block", a.registers_per_block);
    emit("smem_allocated_per_block", a.smem_allocated_per_block);
    emit("block_slots", Limits::blocks_per_sm(row.device.arch));
    emit("block_limit_warps", a.block_limit_warps);
    emit("block_limit_registers", a.block_limit_registers);
    emit("block_limit_smem", a.block_limit_smem);
    emit("block_limit_barriers", a.block_limit_barriers);
    emit("active_blocks_per_sm", a.active_blocks_per_sm);
    emit("active_warps_per_sm", a.active_warps_per_sm);
    emit("occupancy_pct", a.occupancy_pct);
    emit("stride_words", k.stride_words);
    emit("banks_used", a.banking.banks_used);
    emit("conflict_degree", a.banking.conflict_degree);
    emit("broadcast", a.banking.broadcast);
    emit("traffic_bytes", a.traffic_bytes);
    emit("working_set_bytes", a.working_set_bytes);
    emit("l2_bytes", row.device.l2_bytes);
    emit("l2_fit", a.l2_fit);
    emit("l2_pressure", a.l2_pressure);
    emit("l2_excess_bytes", a.l2_excess_bytes);
    emit("bandwidth_bytes_per_s", row.device.bandwidth_bytes_per_s);
    emit("tensor_flops_per_s", row.device.tensor_flops_per_s);
    emit("flops_per_byte", a.flops_per_byte);
    emit("bound", name(a.bound));
    emit("min_seconds", a.min_seconds);
    emit("attainable_flops_per_s", a.attainable_flops_per_s);
    emit("sol_pct", a.sol_pct);
}

void json_string(std::ostream& out, View s) {
    constexpr View hex = "0123456789abcdef";
    out.put('"');
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c < 32) {
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else {
            if (c == '"' || c == '\\') out.put('\\');
            out.put(ch);
        }
    }
    out.put('"');
}

void csv_string(std::ostream& out, View s) {
    if (s.find_first_of("\",\r\n") == View::npos) {
        out << s;
        return;
    }
    out.put('"');
    for (const char c : s) {
        if (c == '"') out.put('"');
        out.put(c);
    }
    out.put('"');
}

// to_chars uses the shortest round-trippable representation, independent of locale.
template<class T>
void value(std::ostream& out, T x, bool json) {
    if constexpr (std::is_same_v<T, View>) {
        if (json) json_string(out, x);
        else csv_string(out, x);
    } else if constexpr (std::is_same_v<T, bool>) {
        out << (x ? "true" : "false");
    } else if constexpr (std::is_same_v<T, std::optional<double>>) {
        if (x) value(out, *x, json);
        else if (json) out << "null";
    } else {
        char buffer[64];
        const auto result = std::to_chars(buffer, buffer + sizeof buffer, x);
        out.write(buffer, static_cast<std::streamsize>(result.ptr - buffer));
    }
}
} // namespace

Summary write_table(std::ostream& out, std::span<const Row> rows, Format format) {
    const bool json = format == Format::json;
    Summary summary;
    if (json) {
        out.put('[');
    } else {
        bool first = true;
        columns({}, {}, [&](View key, auto) {
            if (!first) out.put(',');
            out << key;
            first = false;
        });
        out.put('\n');
    }
    for (const auto& row : rows) {
        const auto a = solve(row.kernel, row.device);
        summary.invalid |= a.status != Status::ok;
        summary.spill_violation |= a.spill_violation;
        if (json) {
            if (&row != rows.data()) out << ",\n";
            out.put('{');
        }
        bool first = true;
        columns(row, a, [&](View key, auto x) {
            if (!first) out.put(',');
            if (json) out << '"' << key << "\":";
            value(out, x, json);
            first = false;
        });
        out.put(json ? '}' : '\n');
    }
    if (json) out << "]\n";
    return summary;
}

} // namespace smocc

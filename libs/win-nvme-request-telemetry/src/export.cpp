#include "nvme_telemetry/export.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <system_error>

namespace nvme_telemetry {
namespace {

template<class Number>
std::string number(Number value) {
    char buffer[64];
    std::to_chars_result converted;
    if constexpr (std::is_floating_point_v<Number>) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("summary contains a non-finite value");
        }
        converted = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::general);
    } else {
        converted = std::to_chars(buffer, buffer + sizeof buffer, value);
    }
    if (converted.ec != std::errc{}) throw std::runtime_error("number formatting failed");
    return {buffer, converted.ptr};
}

template<class Emit>
void summary_fields(const Summary& summary, Emit emit) {
    emit("accepted", summary.accepted);
    emit("excluded", summary.excluded);
    emit("total_bytes", summary.total_bytes);
    emit("span_ns", summary.span_ns);
    emit("busy_ns", summary.busy_ns);
    emit("effective_gbps", summary.effective_gbps);
    emit("overlap_efficiency", summary.overlap_efficiency);
}

template<class Emit>
void stage_fields(const LatencyStats& stage, Emit emit) {
    emit("p50_ns", stage.p50_ns);
    emit("p90_ns", stage.p90_ns);
    emit("p99_ns", stage.p99_ns);
    emit("p999_ns", stage.p999_ns);
    emit("mean_ns", stage.mean_ns);
}

} // namespace

std::string summary_csv(const Summary& summary) {
    std::string out = "stage";
    const auto header = [&](const char* key, auto) {
        out += ',';
        out += key;
    };
    const auto field = [&](const char*, auto value) {
        out += ',';
        out += number(value);
    };
    stage_fields({}, header);
    summary_fields(summary, header);
    out += '\n';
    for (std::size_t i = 0; i < stage_names.size(); ++i) {
        out += stage_names[i];
        stage_fields(summary.stages[i], field);
        summary_fields(summary, field);
        out += '\n';
    }
    return out;
}

std::string summary_json(const Summary& summary) {
    std::string out = "{";
    const auto field = [&](const char* key, auto value) {
        if (out.back() != '{') out += ',';
        out += '"';
        out += key;
        out += "\":";
        out += number(value);
    };
    summary_fields(summary, field);
    out += ",\"stages\":{";
    for (std::size_t i = 0; i < stage_names.size(); ++i) {
        if (i != 0) out += ',';
        out += '"';
        out += stage_names[i];
        out += "\":{";
        stage_fields(summary.stages[i], field);
        out += '}';
    }
    out += "}}\n";
    return out;
}

} // namespace nvme_telemetry

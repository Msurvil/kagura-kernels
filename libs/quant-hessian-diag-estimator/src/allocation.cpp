#include "qhess/allocation.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace qhess {
namespace {

constexpr std::array<std::string_view, bitwidths.size()> keys{"1.5", "2.0", "4.0", "8.0"};

auto identity(const Expert& expert) {
    return std::pair{expert.layer, expert.expert_id};
}

void add(Sensitivity& total, const Sensitivity& value) {
    if (value.weight_count > std::numeric_limits<std::uint64_t>::max() - total.weight_count) {
        throw std::overflow_error("layer weight count overflow");
    }
    total.weight_count += value.weight_count;
    for (std::size_t i = 0; i < total.error.size(); ++i) {
        total.error[i] += value.error[i];
        if (!std::isfinite(total.error[i])) {
            throw std::overflow_error("layer sensitivity overflow");
        }
    }
}

template<class Number>
void append_number(std::string& out, Number value) {
    if (value == 0) {
        out += '0';
        return;
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("number conversion failed");
    }
    out.append(buffer, result.ptr);
}

void append_object(std::string& out, const ErrorCurve& values) {
    out += '{';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) {
            out += ',';
        }
        out += '"';
        out += keys[i];
        out += "\":";
        append_number(out, values[i]);
    }
    out += '}';
}

} // namespace

AllocationTable::AllocationTable(std::span<const Expert> experts)
    : experts_(experts.begin(), experts.end()) {
    // Fix the summation order independently of expert completion order.
    std::sort(experts_.begin(), experts_.end(), [](const Expert& a, const Expert& b) {
        return identity(a) < identity(b);
    });
    const Expert* previous = nullptr;
    for (const auto& expert : experts_) {
        if (previous && identity(*previous) == identity(expert)) {
            throw std::invalid_argument("duplicate layer and expert ID");
        }
        // Validate every field, including representability of the upgrade prices.
        (void)expert.sensitivity.delta_error_per_byte();
        if (!previous || previous->layer != expert.layer) {
            layers_.push_back({expert.layer, {}});
        }
        add(layers_.back().sensitivity, expert.sensitivity);
        previous = &expert;
    }

    std::sort(experts_.begin(), experts_.end(), [](const Expert& a, const Expert& b) {
        const double x = a.sensitivity.sensitivity_score();
        const double y = b.sensitivity.sensitivity_score();
        return x != y ? x > y : identity(a) < identity(b);
    });
    std::sort(layers_.begin(), layers_.end(), [](const Layer& a, const Layer& b) {
        const double x = a.sensitivity.sensitivity_score();
        const double y = b.sensitivity.sensitivity_score();
        return x != y ? x > y : a.layer < b.layer;
    });
}

std::string AllocationTable::json() const {
    std::string out = "[";
    for (const auto& expert : experts_) {
        if (out.size() > 1) {
            out += ',';
        }
        const auto& sensitivity = expert.sensitivity;
        out += "{\"layer\":";
        append_number(out, expert.layer);
        out += ",\"expert_id\":";
        append_number(out, expert.expert_id);
        out += ",\"sensitivity_score\":";
        append_number(out, sensitivity.sensitivity_score());
        out += ",\"weight_count\":";
        append_number(out, sensitivity.weight_count);
        out += ",\"error\":";
        append_object(out, sensitivity.error);
        out += ",\"delta_error_per_byte\":";
        append_object(out, sensitivity.delta_error_per_byte());
        out += '}';
    }
    out += "]\n";
    return out;
}

std::string AllocationTable::csv() const {
    std::string out = "layer,expert_id,sensitivity_score,weight_count";
    for (const auto prefix : {"error_", "delta_error_per_byte_"}) {
        for (const auto key : keys) {
            out += ',';
            out += prefix;
            out += key;
        }
    }
    out += '\n';
    for (const auto& expert : experts_) {
        const auto& sensitivity = expert.sensitivity;
        append_number(out, expert.layer);
        out += ',';
        append_number(out, expert.expert_id);
        out += ',';
        append_number(out, sensitivity.sensitivity_score());
        out += ',';
        append_number(out, sensitivity.weight_count);
        for (const auto& curve : {sensitivity.error, sensitivity.delta_error_per_byte()}) {
            for (const double value : curve) {
                out += ',';
                append_number(out, value);
            }
        }
        out += '\n';
    }
    return out;
}

} // namespace qhess

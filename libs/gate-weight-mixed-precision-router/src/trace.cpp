#include "mixed_router/trace.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace mixed_router {
namespace {

constexpr std::uint32_t magic = 0x524d5747; // GWMR, little-endian
constexpr std::uint32_t version = 1;
constexpr std::uint64_t header_bytes = 7 * 4;

std::size_t slot_count(TraceShape s) {
    const auto per_layer = std::uint64_t{s.tokens} * s.top_k;
    const auto slices = std::uint64_t{s.rounds} * s.layers;
    const auto overhead = header_bytes + std::uint64_t{s.layers} * 4;
    constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
    if (!per_layer || !slices || s.top_k > s.experts ||
        per_layer > std::numeric_limits<std::uint32_t>::max() ||
        slices > (max_bytes - overhead) / 8 / per_layer ||
        slices > std::numeric_limits<std::size_t>::max() / sizeof(float) / per_layer) {
        throw std::invalid_argument("Invalid or overflowing trace dimensions");
    }
    return static_cast<std::size_t>(per_layer * slices);
}

Trace allocate_trace(TraceShape shape) {
    const auto n = slot_count(shape);
    return {shape, std::vector<float>(shape.layers),
            std::vector<std::uint32_t>(n), std::vector<float>(n)};
}

void write_word(std::ostream& out, std::uint32_t word) {
    unsigned char bytes[4];
    for (unsigned i = 0; i < 4; ++i) {
        bytes[i] = static_cast<unsigned char>(word >> (8 * i));
    }
    out.write(reinterpret_cast<const char*>(bytes), 4);
}

std::uint32_t read_word(std::istream& in) {
    unsigned char bytes[4];
    if (!in.read(reinterpret_cast<char*>(bytes), 4)) {
        throw std::runtime_error("Cannot read GWMR trace");
    }
    std::uint32_t word = 0;
    for (unsigned i = 0; i < 4; ++i) {
        word |= std::uint32_t{bytes[i]} << (8 * i);
    }
    return word;
}

} // namespace

void Trace::validate() const {
    const auto count = slot_count(shape);
    if (layer_sensitivity.size() != shape.layers ||
        expert_ids.size() != count || gate_weights.size() != count) {
        throw std::invalid_argument("Trace sizes disagree with its shape");
    }
    for (float sensitivity : layer_sensitivity) {
        if (!std::isfinite(sensitivity) || sensitivity < 0) {
            throw std::invalid_argument("Invalid layer sensitivity");
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (expert_ids[i] >= shape.experts || !std::isfinite(gate_weights[i]) ||
            gate_weights[i] < 0) {
            throw std::invalid_argument("Invalid trace activation");
        }
    }
}

LayerView Trace::layer(std::size_t round, std::size_t layer_index) const {
    const auto count = slot_count(shape);
    if (round >= shape.rounds || layer_index >= shape.layers ||
        expert_ids.size() != count || gate_weights.size() != count) {
        throw std::out_of_range("Invalid trace slice");
    }
    const auto n = std::size_t{shape.tokens} * shape.top_k;
    const auto start = (round * shape.layers + layer_index) * n;
    return {shape.top_k, std::span{expert_ids}.subspan(start, n),
            std::span{gate_weights}.subspan(start, n)};
}

Trace make_synthetic_trace(const SyntheticConfig& config) {
    const auto s = config.shape;
    if (!std::isfinite(config.zipf_exponent) || config.zipf_exponent < 0 ||
        !(config.correlation >= 0 && config.correlation <= 1)) {
        throw std::invalid_argument("Invalid Zipf exponent or correlation");
    }
    auto trace = allocate_trace(s);
    std::mt19937_64 rng(config.seed);
    const auto uniform = [&rng] {
        return (static_cast<double>(rng() >> 12) + 0.5) * 0x1p-52;
    };
    for (auto& sensitivity : trace.layer_sensitivity) {
        sensitivity = static_cast<float>(0.25 + 1.5 * uniform());
    }

    // An exponential race samples Zipf ranks without replacement. Rotate
    // the ranks per layer so low expert IDs are not universally hot.
    std::vector<double> log_cost(s.experts);
    std::vector<std::pair<double, std::uint32_t>> race(s.experts);
    for (std::size_t rank = 0; rank < s.experts; ++rank) {
        log_cost[rank] = config.zipf_exponent * std::log(1.0 + static_cast<double>(rank));
    }
    const auto stride = trace.expert_ids.size() / s.rounds;
    for (std::size_t start = 0; start < trace.expert_ids.size(); start += s.top_k) {
        const auto layer = (start / s.top_k / s.tokens) % s.layers;
        if (start >= stride && uniform() < config.correlation) {
            std::copy_n(&trace.expert_ids[start - stride], s.top_k, &trace.expert_ids[start]);
        } else {
            for (std::size_t rank = 0; rank < s.experts; ++rank) {
                const double key = std::log(-std::log(uniform())) + log_cost[rank];
                const auto id = static_cast<std::uint32_t>((rank + 17ULL * layer) % s.experts);
                race[rank] = {key, id};
            }
            std::partial_sort(race.begin(), race.begin() + s.top_k, race.end());
            for (std::size_t j = 0; j < s.top_k; ++j) {
                trace.expert_ids[start + j] = race[j].second;
            }
        }

        // Normalized Pareto draws give the first sampled ranks more gate mass.
        auto row = std::span{trace.gate_weights}.subspan(start, s.top_k);
        double mass = 0;
        for (float& w : row) {
            w = static_cast<float>(std::pow(uniform(), -0.8));
            mass += w;
        }
        std::sort(row.begin(), row.end(), [](float a, float b) { return a > b; });
        for (float& w : row) {
            w = static_cast<float>(w / mass);
        }
    }
    return trace;
}

Trace load_binary_trace(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Cannot open trace for reading");
    }
    const std::streamoff length = in.tellg();
    in.seekg(0);
    if (read_word(in) != magic || read_word(in) != version) {
        throw std::runtime_error("Unknown GWMR trace format");
    }
    const TraceShape s{read_word(in), read_word(in), read_word(in), read_word(in), read_word(in)};
    const auto expected = header_bytes + std::uint64_t{s.layers} * 4 + 8ULL * slot_count(s);
    if (length < 0 || static_cast<std::uint64_t>(length) != expected) {
        throw std::runtime_error("GWMR trace length mismatch");
    }
    auto trace = allocate_trace(s);
    for (auto& sensitivity : trace.layer_sensitivity) {
        sensitivity = std::bit_cast<float>(read_word(in));
    }
    for (std::size_t i = 0; i < trace.expert_ids.size(); ++i) {
        trace.expert_ids[i] = read_word(in);
        trace.gate_weights[i] = std::bit_cast<float>(read_word(in));
    }
    trace.validate();
    return trace;
}

void save_binary_trace(const Trace& trace, const std::filesystem::path& path) {
    trace.validate();
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const auto s = trace.shape;
    for (auto word : {magic, version, s.rounds, s.layers, s.tokens, s.top_k, s.experts}) {
        write_word(out, word);
    }
    for (float sensitivity : trace.layer_sensitivity) {
        write_word(out, std::bit_cast<std::uint32_t>(sensitivity));
    }
    for (std::size_t i = 0; i < trace.expert_ids.size(); ++i) {
        write_word(out, trace.expert_ids[i]);
        write_word(out, std::bit_cast<std::uint32_t>(trace.gate_weights[i]));
    }
    out.close();
}

} // namespace mixed_router

#pragma once

#include "prompt_skip/salience.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace prompt_skip {

struct Config {
    std::size_t num_layers = 32;
    std::size_t skip_start_layer = 16;
    std::size_t min_skip_len = 1024;
    std::size_t sink_k = 4;
    std::size_t tail_w = 128; // A nonempty prompt always keeps its last row.
    double keep_ratio = 0.25; // Round up after multiplying by the middle count.
    Weights weights{};
    bool require_exact_logits = false; // Force dense execution at every layer.
};

enum class Reason { exact_logits, early_layer, short_prompt, protected_only, keep_all, routed };

struct Diagnostics {
    Reason reason;
    std::size_t sinks;
    std::size_t tail;
    std::size_t middle;
    std::size_t kept_middle;
    // One for a fully retained middle, zero for a fully dropped nonempty middle.
    // If all scores tie at zero, use the retained fraction of middle rows.
    double retained_salience;
};

// Views are borrowed from the gate until its next route() call or destruction.
struct Decision {
    std::span<const std::uint8_t> keep_mask;
    std::span<const std::size_t> indices;
    Diagnostics diagnostics;

    [[nodiscard]] std::size_t skipped() const noexcept {
        return keep_mask.size() - indices.size();
    }
};

class Gate {
public:
    // All scratch storage is allocated here. Use one gate per concurrent caller.
    Gate(Config config, std::size_t max_length, Backend backend = Backend::automatic);

    // Features are read only when selecting a proper nonempty subset of the middle.
    [[nodiscard]] Decision route(std::size_t length, std::size_t layer,
                                 const Features& features = {});

private:
    Config config_;
    Backend backend_;
    std::vector<double> scores_;
    std::vector<std::size_t> indices_;
    std::vector<std::uint8_t> mask_;
};

} // namespace prompt_skip

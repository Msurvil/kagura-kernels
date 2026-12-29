#include "lora_svd/lora_svd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace lora_svd {
namespace {

std::size_t rank_cost(const LayerSpectrum& layer, std::size_t rank) {
    if (rank == 0) return 0;
    if (layer.rows > std::numeric_limits<std::size_t>::max() - layer.cols) {
        throw std::overflow_error("LoRA dimension sum overflow");
    }
    const std::size_t dimensions = layer.rows + layer.cols;
    if (dimensions == 0 || rank > std::numeric_limits<std::size_t>::max() / dimensions) {
        throw std::overflow_error("LoRA parameter count overflow");
    }
    return rank * dimensions;
}

double reconstruction_error(const LayerSpectrum& layer, std::size_t rank) {
    const std::size_t retained = std::min(rank, layer.singular_values.size());
    double error = 0.0;
    for (std::size_t i = retained; i < layer.singular_values.size(); ++i) {
        error += layer.singular_values[i] * layer.singular_values[i];
    }
    return error;
}

struct State {
    std::size_t cost = 0;
    double error = 0.0;
    std::size_t previous = 0;
    std::size_t rank = 0;
};

AllocationResult make_result(const std::vector<LayerSpectrum>& layers, const std::vector<std::size_t>& ranks,
                             std::size_t budget, bool optimal) {
    AllocationResult result;
    result.ranks = ranks;
    result.budget = budget;
    result.optimal = optimal;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        result.total_parameters += rank_cost(layers[i], ranks[i]);
        result.total_error += reconstruction_error(layers[i], ranks[i]);
    }
    return result;
}

std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size() + 2);
    for (char c : value) {
        if (c == '\\') escaped += "\\\\";
        else if (c == '"') escaped += "\\\"";
        else if (c == '\n') escaped += "\\n";
        else if (c == '\r') escaped += "\\r";
        else if (c == '\t') escaped += "\\t";
        else escaped += c;
    }
    return escaped;
}

}  // namespace

AllocationResult optimize_rank_allocation(const std::vector<LayerSpectrum>& layers,
                                          std::size_t parameter_budget) {
    std::vector<std::vector<State>> stages;
    stages.reserve(layers.size() + 1);
    stages.push_back({State{0, 0.0, 0, 0}});
    for (std::size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
        std::map<std::size_t, State> candidates;
        const auto& previous = stages.back();
        for (std::size_t previous_index = 0; previous_index < previous.size(); ++previous_index) {
            for (std::size_t rank : kRankChoices) {
                const std::size_t cost = rank_cost(layers[layer_index], rank);
                if (cost > parameter_budget - previous[previous_index].cost) continue;
                const std::size_t total_cost = previous[previous_index].cost + cost;
                const double total_error = previous[previous_index].error + reconstruction_error(layers[layer_index], rank);
                auto found = candidates.find(total_cost);
                if (found == candidates.end() || total_error < found->second.error) {
                    candidates[total_cost] = State{total_cost, total_error, previous_index, rank};
                }
            }
        }
        std::vector<State> next;
        next.reserve(candidates.size());
        double best_error = std::numeric_limits<double>::infinity();
        for (auto& entry : candidates) {
            // A state using more parameters with no lower error can never become optimal later.
            if (entry.second.error < best_error) {
                best_error = entry.second.error;
                next.push_back(entry.second);
            }
        }
        if (next.empty()) next.push_back(State{0, 0.0, 0, 0});
        stages.push_back(std::move(next));
    }
    const auto& final_stage = stages.back();
    std::size_t best_index = 0;
    for (std::size_t i = 1; i < final_stage.size(); ++i) {
        if (final_stage[i].error < final_stage[best_index].error ||
            (final_stage[i].error == final_stage[best_index].error && final_stage[i].cost < final_stage[best_index].cost)) {
            best_index = i;
        }
    }
    std::vector<std::size_t> ranks(layers.size(), 0);
    std::size_t state_index = best_index;
    for (std::size_t layer_index = layers.size(); layer_index > 0; --layer_index) {
        const State& state = stages[layer_index][state_index];
        ranks[layer_index - 1] = state.rank;
        state_index = state.previous;
    }
    return make_result(layers, ranks, parameter_budget, true);
}

AllocationResult uniform_rank_allocation(const std::vector<LayerSpectrum>& layers,
                                         std::size_t parameter_budget) {
    AllocationResult best = make_result(layers, std::vector<std::size_t>(layers.size(), 0), parameter_budget, false);
    for (std::size_t rank : kRankChoices) {
        std::size_t cost = 0;
        bool fits = true;
        for (const auto& layer : layers) {
            const std::size_t layer_cost = rank_cost(layer, rank);
            if (layer_cost > parameter_budget - cost) {
                fits = false;
                break;
            }
            cost += layer_cost;
        }
        if (fits) {
            std::vector<std::size_t> ranks(layers.size(), rank);
            AllocationResult candidate = make_result(layers, ranks, parameter_budget, false);
            if (candidate.total_error < best.total_error ||
                (candidate.total_error == best.total_error && candidate.total_parameters > best.total_parameters)) {
                best = std::move(candidate);
            }
        }
    }
    return best;
}

AllocationResult greedy_rank_allocation(const std::vector<LayerSpectrum>& layers,
                                        std::size_t parameter_budget) {
    std::vector<std::size_t> ranks(layers.size(), 0);
    std::size_t used = 0;
    while (true) {
        std::size_t best_layer = layers.size();
        double best_ratio = 0.0;
        std::size_t best_next_rank = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            std::size_t next_rank = 0;
            for (std::size_t choice = 0; choice < kRankChoiceCount; ++choice) {
                if (kRankChoices[choice] == ranks[i] && choice + 1 < kRankChoiceCount) {
                    next_rank = kRankChoices[choice + 1];
                    break;
                }
            }
            if (next_rank == 0) continue;
            const std::size_t old_cost = rank_cost(layers[i], ranks[i]);
            const std::size_t new_cost = rank_cost(layers[i], next_rank);
            if (new_cost < old_cost || new_cost - old_cost > parameter_budget - used) continue;
            const double old_error = reconstruction_error(layers[i], ranks[i]);
            const double new_error = reconstruction_error(layers[i], next_rank);
            const double gain = old_error - new_error;
            const double ratio = (new_cost == old_cost) ? (gain > 0.0 ? std::numeric_limits<double>::infinity() : 0.0)
                                                        : gain / static_cast<double>(new_cost - old_cost);
            if (ratio > best_ratio) {
                best_ratio = ratio;
                best_layer = i;
                best_next_rank = next_rank;
            }
        }
        if (best_layer == layers.size() || best_ratio <= 0.0) break;
        used += rank_cost(layers[best_layer], best_next_rank) - rank_cost(layers[best_layer], ranks[best_layer]);
        ranks[best_layer] = best_next_rank;
    }
    return make_result(layers, ranks, parameter_budget, false);
}

BaselineResult compare_rank_allocators(const std::vector<LayerSpectrum>& layers,
                                       std::size_t parameter_budget) {
    return {uniform_rank_allocation(layers, parameter_budget), greedy_rank_allocation(layers, parameter_budget)};
}

std::string allocation_report_json(const std::vector<LayerSpectrum>& layers,
                                   const AllocationResult& optimal,
                                   const BaselineResult* baselines) {
    std::ostringstream output;
    output.precision(17);
    output << "{\n  \"budget\": " << optimal.budget << ",\n"
           << "  \"total_parameters\": " << optimal.total_parameters << ",\n"
           << "  \"total_error\": " << optimal.total_error << ",\n"
           << "  \"optimal\": " << (optimal.optimal ? "true" : "false") << ",\n"
           << "  \"layers\": [\n";
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const std::size_t rank = i < optimal.ranks.size() ? optimal.ranks[i] : 0;
        output << "    {\"name\": \"" << json_escape(layers[i].name) << "\", \"rows\": " << layers[i].rows
               << ", \"cols\": " << layers[i].cols << ", \"rank\": " << rank
               << ", \"parameters\": " << rank_cost(layers[i], rank)
               << ", \"error\": " << reconstruction_error(layers[i], rank) << "}";
        if (i + 1 != layers.size()) output << ',';
        output << '\n';
    }
    output << "  ]";
    if (baselines != nullptr) {
        output << ",\n  \"baselines\": {\n"
               << "    \"uniform\": {\"total_parameters\": " << baselines->uniform.total_parameters
               << ", \"total_error\": " << baselines->uniform.total_error << "},\n"
               << "    \"greedy\": {\"total_parameters\": " << baselines->greedy.total_parameters
               << ", \"total_error\": " << baselines->greedy.total_error << "}\n  }\n";
    } else {
        output << '\n';
    }
    output << "}\n";
    return output.str();
}

std::string allocation_report_csv(const std::vector<LayerSpectrum>& layers,
                                  const AllocationResult& optimal) {
    std::ostringstream output;
    output << "layer,rows,cols,rank,parameters,reconstruction_error\n";
    output.precision(17);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const std::size_t rank = i < optimal.ranks.size() ? optimal.ranks[i] : 0;
        output << '"';
        for (char c : layers[i].name) output << (c == '"' ? "\"\"" : std::string(1, c));
        output << "\"," << layers[i].rows << ',' << layers[i].cols << ',' << rank << ','
               << rank_cost(layers[i], rank) << ',' << reconstruction_error(layers[i], rank) << '\n';
    }
    return output.str();
}

}  // namespace lora_svd

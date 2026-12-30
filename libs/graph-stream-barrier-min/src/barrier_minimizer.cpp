#include "graph_stream_barrier_min/barrier_minimizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace graph_stream_barrier_min {
namespace {

std::size_t word_count(std::size_t operation_count) noexcept {
  return (operation_count + 63U) / 64U;
}

bool bit_is_set(const std::uint64_t* row, OperationId id) noexcept {
  return (row[id / 64U] & (std::uint64_t{1} << (id % 64U))) != 0;
}

std::uint64_t load_imbalance(const std::vector<std::uint64_t>& loads) noexcept {
  if (loads.empty()) {
    return 0;
  }
  const auto bounds = std::minmax_element(loads.begin(), loads.end());
  return *bounds.second - *bounds.first;
}

std::uint64_t projected_imbalance(const std::vector<std::uint64_t>& loads,
                                  StreamId source, StreamId target,
                                  std::uint64_t weight) noexcept {
  std::uint64_t minimum = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t maximum = 0;
  for (StreamId stream = 0; stream < loads.size(); ++stream) {
    std::uint64_t load = loads[stream];
    if (stream == source) {
      load -= weight;
    }
    if (stream == target) {
      load += weight;
    }
    minimum = std::min(minimum, load);
    maximum = std::max(maximum, load);
  }
  return maximum - minimum;
}

std::uint64_t projected_add_imbalance(const std::vector<std::uint64_t>& loads,
                                      StreamId target,
                                      std::uint64_t weight) noexcept {
  std::uint64_t minimum = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t maximum = 0;
  for (StreamId stream = 0; stream < loads.size(); ++stream) {
    const std::uint64_t load = loads[stream] + (stream == target ? weight : 0U);
    minimum = std::min(minimum, load);
    maximum = std::max(maximum, load);
  }
  return maximum - minimum;
}

}  // namespace

void Plan::reserve(std::size_t operation_capacity,
                   std::size_t dependency_capacity) {
  topological_order_.reserve(operation_capacity);
  stream_of_.reserve(operation_capacity);
  reduced_dependencies_.reserve(dependency_capacity);
  events_.reserve(dependency_capacity);
}

void Plan::clear() noexcept {
  topological_order_.clear();
  reduced_dependencies_.clear();
  stream_of_.clear();
  events_.clear();
  original_dependency_count_ = 0;
  original_cross_stream_event_count_ = 0;
  stream_count_ = 0;
}

bool Plan::has_capacity(std::size_t operation_count,
                        std::size_t dependency_count) const noexcept {
  return topological_order_.capacity() >= operation_count &&
         stream_of_.capacity() >= operation_count &&
         reduced_dependencies_.capacity() >= dependency_count &&
         events_.capacity() >= dependency_count;
}

double Plan::event_reduction_ratio() const noexcept {
  if (original_cross_stream_event_count_ == 0) {
    return 0.0;
  }
  const auto remaining = static_cast<double>(events_.size());
  const auto original = static_cast<double>(original_cross_stream_event_count_);
  return (original - remaining) / original;
}

void Workspace::reserve(std::size_t operation_capacity,
                        StreamId stream_capacity) {
  const std::size_t words = word_count(operation_capacity);
  indegree_.reserve(operation_capacity);
  ready_.reserve(operation_capacity);
  topological_order_.reserve(operation_capacity);
  reachability_.reserve(operation_capacity * words);
  stream_loads_.reserve(stream_capacity);
  stream_usage_.reserve(stream_capacity);
}

bool Workspace::has_capacity(std::size_t operation_count,
                             StreamId stream_count) const noexcept {
  const std::size_t words = word_count(operation_count);
  return indegree_.capacity() >= operation_count &&
         ready_.capacity() >= operation_count &&
         topological_order_.capacity() >= operation_count &&
         reachability_.capacity() >= operation_count * words &&
         stream_loads_.capacity() >= stream_count &&
         stream_usage_.capacity() >= stream_count;
}

PlanStatus BarrierMinimizer::plan(const Dag& graph, const PlanOptions& options,
                                  Workspace& workspace, Plan& output) const {
  if (options.stream_count == 0) {
    return PlanStatus::invalid_options;
  }
  const std::size_t operation_count = graph.operation_count();
  const std::size_t dependency_count = graph.dependency_count();
  if (!workspace.has_capacity(operation_count, options.stream_count) ||
      !output.has_capacity(operation_count, dependency_count)) {
    return PlanStatus::insufficient_workspace;
  }

  output.clear();
  output.original_dependency_count_ = dependency_count;
  output.stream_count_ = options.stream_count;

  workspace.indegree_.resize(operation_count);
  workspace.ready_.resize(operation_count);
  workspace.topological_order_.resize(operation_count);
  std::fill(workspace.indegree_.begin(), workspace.indegree_.end(), 0U);
  for (const auto& edge : graph.dependencies()) {
    ++workspace.indegree_[edge.to];
  }

  std::size_t ready_count = 0;
  for (OperationId id = 0; id < operation_count; ++id) {
    if (workspace.indegree_[id] == 0) {
      workspace.ready_[ready_count++] = id;
    }
  }
  std::size_t topo_count = 0;
  for (std::size_t cursor = 0; cursor < ready_count; ++cursor) {
    const OperationId id = workspace.ready_[cursor];
    workspace.topological_order_[topo_count++] = id;
    for (const OperationId child : graph.outgoing(id)) {
      if (--workspace.indegree_[child] == 0) {
        workspace.ready_[ready_count++] = child;
      }
    }
  }
  if (topo_count != operation_count) {
    return PlanStatus::invalid_graph;
  }
  output.topological_order_.resize(operation_count);
  std::copy_n(workspace.topological_order_.begin(), operation_count,
              output.topological_order_.begin());

  const std::size_t words = word_count(operation_count);
  workspace.reachability_.resize(operation_count * words);
  std::fill(workspace.reachability_.begin(), workspace.reachability_.end(), 0);
  for (std::size_t reverse = operation_count; reverse > 0; --reverse) {
    const OperationId id = workspace.topological_order_[reverse - 1];
    std::uint64_t* row = workspace.reachability_.data() +
                         static_cast<std::size_t>(id) * words;
    for (const OperationId child : graph.outgoing(id)) {
      row[child / 64U] |= std::uint64_t{1} << (child % 64U);
      const std::uint64_t* child_row = workspace.reachability_.data() +
                                       static_cast<std::size_t>(child) * words;
      for (std::size_t word = 0; word < words; ++word) {
        row[word] |= child_row[word];
      }
    }
  }

  output.reduced_dependencies_.clear();
  for (const auto& edge : graph.dependencies()) {
    bool redundant = false;
    for (const OperationId alternate : graph.outgoing(edge.from)) {
      if (alternate == edge.to) {
        continue;
      }
      const std::uint64_t* alternate_row = workspace.reachability_.data() +
                                           static_cast<std::size_t>(alternate) * words;
      if (bit_is_set(alternate_row, edge.to)) {
        redundant = true;
        break;
      }
    }
    if (!redundant) {
      output.reduced_dependencies_.push_back(edge);
    }
  }

  output.stream_of_.resize(operation_count);
  workspace.stream_loads_.resize(options.stream_count);
  workspace.stream_usage_.resize(options.stream_count);
  std::fill(workspace.stream_loads_.begin(), workspace.stream_loads_.end(), 0);
  std::fill(workspace.stream_usage_.begin(), workspace.stream_usage_.end(), 0U);

  const auto assign_operation = [&](OperationId id, StreamId stream) {
    output.stream_of_[id] = stream;
    workspace.stream_loads_[stream] += graph.operation(id).weight;
    ++workspace.stream_usage_[stream];
  };

  std::size_t topo_index = 0;
  if (options.use_all_streams) {
    const StreamId initial_count = static_cast<StreamId>(
        std::min<std::size_t>(operation_count, options.stream_count));
    for (; topo_index < initial_count; ++topo_index) {
      assign_operation(workspace.topological_order_[topo_index],
                       static_cast<StreamId>(topo_index));
    }
  }

  for (; topo_index < operation_count; ++topo_index) {
    const OperationId id = workspace.topological_order_[topo_index];
    StreamId best_stream = 0;
    std::size_t best_cross = std::numeric_limits<std::size_t>::max();
    std::uint64_t best_balance = std::numeric_limits<std::uint64_t>::max();
    for (StreamId candidate = 0; candidate < options.stream_count; ++candidate) {
      std::size_t cross = 0;
      for (const auto& edge : output.reduced_dependencies_) {
        if (edge.to == id && output.stream_of_[edge.from] != candidate) {
          ++cross;
        }
      }
      const auto balance = projected_add_imbalance(
          workspace.stream_loads_, candidate, graph.operation(id).weight);
      if (cross < best_cross ||
          (cross == best_cross &&
           (balance < best_balance ||
            (balance == best_balance && candidate < best_stream)))) {
        best_stream = candidate;
        best_cross = cross;
        best_balance = balance;
      }
    }
    assign_operation(id, best_stream);
  }

  auto count_cross_edges = [&]() {
    std::size_t count = 0;
    for (const auto& edge : output.reduced_dependencies_) {
      count += output.stream_of_[edge.from] != output.stream_of_[edge.to] ? 1U : 0U;
    }
    return count;
  };
  std::size_t event_count = count_cross_edges();
  for (std::uint32_t round = 0; round < options.refinement_rounds; ++round) {
    bool moved = false;
    for (const OperationId id : workspace.topological_order_) {
      const StreamId source = output.stream_of_[id];
      if (options.use_all_streams && workspace.stream_usage_[source] <= 1U) {
        continue;
      }
      const auto weight = static_cast<std::uint64_t>(graph.operation(id).weight);
      StreamId best_stream = source;
      std::size_t best_events = event_count;
      std::uint64_t best_balance = load_imbalance(workspace.stream_loads_);
      for (StreamId candidate = 0; candidate < options.stream_count; ++candidate) {
        if (candidate == source) {
          continue;
        }
        std::ptrdiff_t delta = 0;
        for (const auto& edge : output.reduced_dependencies_) {
          if (edge.from != id && edge.to != id) {
            continue;
          }
          const bool before = output.stream_of_[edge.from] != output.stream_of_[edge.to];
          const StreamId from_stream = edge.from == id ? candidate : output.stream_of_[edge.from];
          const StreamId to_stream = edge.to == id ? candidate : output.stream_of_[edge.to];
          const bool after = from_stream != to_stream;
          delta += static_cast<std::ptrdiff_t>(after) -
                   static_cast<std::ptrdiff_t>(before);
        }
        const auto candidate_events = static_cast<std::size_t>(
            static_cast<std::ptrdiff_t>(event_count) + delta);
        const auto balance = projected_imbalance(workspace.stream_loads_, source,
                                                 candidate, weight);
        if (candidate_events < best_events ||
            (candidate_events == best_events && balance < best_balance)) {
          best_stream = candidate;
          best_events = candidate_events;
          best_balance = balance;
        }
      }
      if (best_stream != source) {
        workspace.stream_loads_[source] -= weight;
        workspace.stream_loads_[best_stream] += weight;
        --workspace.stream_usage_[source];
        ++workspace.stream_usage_[best_stream];
        output.stream_of_[id] = best_stream;
        event_count = best_events;
        moved = true;
      }
    }
    if (!moved) {
      break;
    }
  }

  output.original_cross_stream_event_count_ = 0;
  for (const auto& edge : graph.dependencies()) {
    if (output.stream_of_[edge.from] != output.stream_of_[edge.to]) {
      ++output.original_cross_stream_event_count_;
    }
  }
  output.events_.clear();
  for (const auto& edge : output.reduced_dependencies_) {
    const StreamId from_stream = output.stream_of_[edge.from];
    const StreamId to_stream = output.stream_of_[edge.to];
    if (from_stream != to_stream) {
      output.events_.push_back(
          SyncEvent{edge.from, edge.to, from_stream, to_stream});
    }
  }
  return PlanStatus::ok;
}

}  // namespace graph_stream_barrier_min

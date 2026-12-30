#include "graph_stream_barrier_min/graph.hpp"

#include <limits>

namespace graph_stream_barrier_min {

OperationId Dag::add_operation(std::string_view name, std::uint32_t weight) {
  const auto next = operations_.size();
  if (next > std::numeric_limits<OperationId>::max()) {
    return std::numeric_limits<OperationId>::max();
  }
  operations_.push_back(Operation{std::string(name), weight == 0 ? 1U : weight});
  outgoing_.emplace_back();
  incoming_.emplace_back();
  return static_cast<OperationId>(next);
}

GraphStatus Dag::add_dependency(OperationId from, OperationId to) {
  if (from >= operations_.size() || to >= operations_.size()) {
    return GraphStatus::invalid_operation;
  }
  if (from == to) {
    return GraphStatus::self_dependency;
  }
  for (const auto candidate : outgoing_[from]) {
    if (candidate == to) {
      return GraphStatus::duplicate_dependency;
    }
  }
  dependencies_.push_back(Dependency{from, to});
  outgoing_[from].push_back(to);
  incoming_[to].push_back(from);
  return GraphStatus::ok;
}

GraphStatus Dag::validate() const {
  if (operations_.empty()) {
    return GraphStatus::ok;
  }
  std::vector<std::uint32_t> indegree(operations_.size(), 0);
  for (const auto& edge : dependencies_) {
    ++indegree[edge.to];
  }
  std::vector<OperationId> ready;
  ready.reserve(operations_.size());
  for (OperationId id = 0; id < operations_.size(); ++id) {
    if (indegree[id] == 0) {
      ready.push_back(id);
    }
  }
  std::size_t visited = 0;
  for (std::size_t cursor = 0; cursor < ready.size(); ++cursor) {
    const OperationId id = ready[cursor];
    ++visited;
    for (const OperationId child : outgoing_[id]) {
      if (--indegree[child] == 0) {
        ready.push_back(child);
      }
    }
  }
  return visited == operations_.size() ? GraphStatus::ok : GraphStatus::cycle;
}

const Operation& Dag::operation(OperationId id) const { return operations_.at(id); }

std::span<const OperationId> Dag::outgoing(OperationId id) const {
  return outgoing_.at(id);
}

std::span<const OperationId> Dag::incoming(OperationId id) const {
  return incoming_.at(id);
}

}  // namespace graph_stream_barrier_min

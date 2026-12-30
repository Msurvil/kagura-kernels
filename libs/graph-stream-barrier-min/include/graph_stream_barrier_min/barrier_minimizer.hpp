#pragma once

#include "graph_stream_barrier_min/graph.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace graph_stream_barrier_min {

using StreamId = std::uint32_t;

struct PlanOptions {
  StreamId stream_count = 1;
  bool use_all_streams = true;
  std::uint32_t refinement_rounds = 4;
};

struct SyncEvent {
  OperationId signal = 0;
  OperationId wait = 0;
  StreamId signal_stream = 0;
  StreamId wait_stream = 0;
};

enum class PlanStatus {
  ok,
  invalid_graph,
  invalid_options,
  insufficient_workspace,
};

class Plan {
 public:
  void reserve(std::size_t operation_capacity, std::size_t dependency_capacity);
  void clear() noexcept;

  [[nodiscard]] std::span<const OperationId> topological_order() const noexcept {
    return topological_order_;
  }
  [[nodiscard]] std::span<const Dependency> reduced_dependencies() const noexcept {
    return reduced_dependencies_;
  }
  [[nodiscard]] std::span<const StreamId> stream_of() const noexcept {
    return stream_of_;
  }
  [[nodiscard]] std::span<const SyncEvent> events() const noexcept {
    return events_;
  }
  [[nodiscard]] std::size_t original_dependency_count() const noexcept {
    return original_dependency_count_;
  }
  [[nodiscard]] std::size_t removed_dependency_count() const noexcept {
    return original_dependency_count_ - reduced_dependencies_.size();
  }
  [[nodiscard]] std::size_t cross_stream_event_count() const noexcept {
    return events_.size();
  }
  [[nodiscard]] std::size_t original_cross_stream_event_count() const noexcept {
    return original_cross_stream_event_count_;
  }
  [[nodiscard]] StreamId stream_count() const noexcept { return stream_count_; }
  [[nodiscard]] double event_reduction_ratio() const noexcept;

 private:
  friend class BarrierMinimizer;

  [[nodiscard]] bool has_capacity(std::size_t operation_count,
                                  std::size_t dependency_count) const noexcept;

  std::vector<OperationId> topological_order_;
  std::vector<Dependency> reduced_dependencies_;
  std::vector<StreamId> stream_of_;
  std::vector<SyncEvent> events_;
  std::size_t original_dependency_count_ = 0;
  std::size_t original_cross_stream_event_count_ = 0;
  StreamId stream_count_ = 0;
};

class Workspace {
 public:
  void reserve(std::size_t operation_capacity, StreamId stream_capacity);

 private:
  friend class BarrierMinimizer;

  [[nodiscard]] bool has_capacity(std::size_t operation_count,
                                  StreamId stream_count) const noexcept;

  std::vector<std::uint32_t> indegree_;
  std::vector<OperationId> ready_;
  std::vector<OperationId> topological_order_;
  std::vector<std::uint64_t> reachability_;
  std::vector<std::uint64_t> stream_loads_;
  std::vector<std::uint32_t> stream_usage_;
};

class BarrierMinimizer {
 public:
  [[nodiscard]] PlanStatus plan(const Dag& graph, const PlanOptions& options,
                                Workspace& workspace, Plan& output) const;
};

}  // namespace graph_stream_barrier_min

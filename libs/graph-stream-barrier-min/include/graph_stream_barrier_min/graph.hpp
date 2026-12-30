#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace graph_stream_barrier_min {

using OperationId = std::uint32_t;

struct Operation {
  std::string name;
  std::uint32_t weight = 1;
};

struct Dependency {
  OperationId from = 0;
  OperationId to = 0;

  friend constexpr bool operator==(const Dependency&, const Dependency&) = default;
};

enum class GraphStatus {
  ok,
  invalid_operation,
  duplicate_dependency,
  self_dependency,
  cycle,
};

class Dag {
 public:
  OperationId add_operation(std::string_view name = {}, std::uint32_t weight = 1);

  GraphStatus add_dependency(OperationId from, OperationId to);

  [[nodiscard]] GraphStatus validate() const;
  [[nodiscard]] bool empty() const noexcept { return operations_.empty(); }
  [[nodiscard]] std::size_t operation_count() const noexcept {
    return operations_.size();
  }
  [[nodiscard]] std::size_t dependency_count() const noexcept {
    return dependencies_.size();
  }

  [[nodiscard]] const Operation& operation(OperationId id) const;
  [[nodiscard]] std::span<const Operation> operations() const noexcept {
    return operations_;
  }
  [[nodiscard]] std::span<const Dependency> dependencies() const noexcept {
    return dependencies_;
  }
  [[nodiscard]] std::span<const OperationId> outgoing(OperationId id) const;
  [[nodiscard]] std::span<const OperationId> incoming(OperationId id) const;

 private:
  std::vector<Operation> operations_;
  std::vector<Dependency> dependencies_;
  std::vector<std::vector<OperationId>> outgoing_;
  std::vector<std::vector<OperationId>> incoming_;
};

}  // namespace graph_stream_barrier_min

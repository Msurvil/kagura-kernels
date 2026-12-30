#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::GraphStatus;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::PlanStatus;
  using graph_stream_barrier_min::Workspace;

  Dag graph;
  const auto root = graph.add_operation("root");
  const auto branch_a = graph.add_operation("branch-a");
  const auto branch_b = graph.add_operation("branch-b");
  const auto tail_a = graph.add_operation("tail-a");
  const auto tail_b = graph.add_operation("tail-b");
  test_support::expect_equal(graph.add_dependency(root, branch_a), GraphStatus::ok,
                             "root branch a");
  test_support::expect_equal(graph.add_dependency(root, branch_b), GraphStatus::ok,
                             "root branch b");
  test_support::expect_equal(graph.add_dependency(branch_a, tail_a), GraphStatus::ok,
                             "branch a tail");
  test_support::expect_equal(graph.add_dependency(branch_b, tail_b), GraphStatus::ok,
                             "branch b tail");

  Workspace workspace;
  workspace.reserve(graph.operation_count(), 2);
  Plan plan;
  plan.reserve(graph.operation_count(), graph.dependency_count());
  PlanOptions options;
  options.stream_count = 2;
  options.refinement_rounds = 8;
  const auto status = BarrierMinimizer{}.plan(graph, options, workspace, plan);
  test_support::expect_equal(status, PlanStatus::ok, "parallel plan succeeds");
  test_support::expect_equal(plan.stream_of().size(), graph.operation_count(),
                             "every operation has a stream");
  bool uses_first = false;
  bool uses_second = false;
  for (const auto stream : plan.stream_of()) {
    uses_first = uses_first || stream == 0;
    uses_second = uses_second || stream == 1;
  }
  test_support::expect(uses_first && uses_second, "both streams are used");
  test_support::expect_equal(plan.cross_stream_event_count(), plan.events().size(),
                             "event count matches event list");
  test_support::expect(plan.cross_stream_event_count() <= graph.dependency_count(),
                       "events do not exceed dependencies");
  return 0;
}

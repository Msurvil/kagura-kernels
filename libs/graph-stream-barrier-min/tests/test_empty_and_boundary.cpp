#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::PlanStatus;
  using graph_stream_barrier_min::Workspace;

  Dag empty;
  Workspace workspace;
  workspace.reserve(0, 4);
  Plan plan;
  plan.reserve(0, 0);
  PlanOptions four_streams;
  four_streams.stream_count = 4;
  test_support::expect_equal(BarrierMinimizer{}.plan(empty, four_streams, workspace,
                                                     plan),
                             PlanStatus::ok, "empty graph succeeds");
  test_support::expect(plan.topological_order().empty(), "empty topological order");
  test_support::expect(plan.events().empty(), "empty event list");
  test_support::expect_equal(plan.event_reduction_ratio(), 0.0,
                             "empty event ratio");

  Dag one;
  one.add_operation("only");
  Workspace insufficient_workspace;
  Plan insufficient_plan;
  test_support::expect_equal(BarrierMinimizer{}.plan(one, four_streams,
                                                     insufficient_workspace,
                                                     insufficient_plan),
                             PlanStatus::insufficient_workspace,
                             "missing capacity reported");
  PlanOptions invalid;
  invalid.stream_count = 0;
  workspace.reserve(1, 4);
  plan.reserve(1, 0);
  test_support::expect_equal(BarrierMinimizer{}.plan(one, invalid, workspace, plan),
                             PlanStatus::invalid_options, "zero streams rejected");
  return 0;
}

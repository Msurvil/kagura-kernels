#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

#include <functional>

namespace {
void expect_throw(const std::function<void()>& operation, const char* message) {
  bool threw = false;
  try {
    operation();
  } catch (const std::invalid_argument&) {
    threw = true;
  } catch (const std::out_of_range&) {
    threw = true;
  }
  require_true(threw, message);
}
}  // namespace

int main() {
  using report_engine::HardwareProfile;
  using report_engine::Node;
  using report_engine::Topology;
  expect_throw([] { (void)Topology::chain(0); }, "zero-length chain is rejected");
  expect_throw([] { (void)Topology::chain(17); }, "chain over sixteen nodes is rejected");
  expect_throw([] { (void)Topology::tree({2}, {0.8}); }, "mismatched level probabilities are rejected");
  expect_throw([] { (void)Topology::tree({0}, {0.8, 0.8}); }, "zero branching factor is rejected");
  expect_throw([] { (void)Topology::from_nodes({Node{report_engine::kNoParent, 1.0, 0.5},
                                                 Node{0, 0.3, 0.5}, Node{0, 0.3, 0.5}}); },
               "branch probabilities that do not sum to one are rejected");
  expect_throw([] { (void)Topology::chain(2).monte_carlo_expected(0); },
               "zero Monte Carlo samples are rejected");
  HardwareProfile invalid;
  invalid.gpu_gbps = 0.0;
  expect_throw([&] { (void)report_engine::RoundCostModel::round_time(Topology::chain(2), invalid); },
               "invalid hardware profile is rejected");
  return 0;
}

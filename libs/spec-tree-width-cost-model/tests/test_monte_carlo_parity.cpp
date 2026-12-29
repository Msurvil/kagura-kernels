#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

int main() {
  using report_engine::Topology;
  const Topology chain = Topology::chain(6, 0.73);
  const double analytical = chain.expected_accepted_tokens();
  const double sampled = chain.monte_carlo_expected(400000, 0x12345678ULL);
  require_near(sampled, analytical, 0.012, "chain Monte Carlo agrees with exact expectation");

  const Topology tree = Topology::tree({2, 3}, {0.61, 0.72, 0.68});
  const double tree_analytical = tree.expected_accepted_tokens();
  const double tree_sampled = tree.monte_carlo_expected(400000, 0xabcdefULL);
  require_near(tree_sampled, tree_analytical, 0.012,
               "tree Monte Carlo agrees with exact expectation");
  return 0;
}

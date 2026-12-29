#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

int main() {
  using report_engine::Topology;
  const Topology chain = Topology::chain(5, 0.8);
  require_near(chain.expected_accepted_tokens(), 2.68928, 1.0e-12,
               "chain expectation uses recursive acceptance products");
  require_true(chain.depth() == 5, "chain depth equals token count");
  require_true(chain.expected_accepted_tokens() <= static_cast<double>(chain.depth()),
               "expectation is bounded by depth");
  const Topology lower_acceptance = Topology::chain(5, 0.6);
  require_true(chain.expected_accepted_tokens() >= lower_acceptance.expected_accepted_tokens(),
               "expectation is monotone in acceptance probability");

  const Topology tree = Topology::tree({2, 2}, {0.8, 0.8, 0.8});
  require_near(tree.expected_accepted_tokens(), 1.952, 1.0e-12,
               "tree expectation averages conditional child branches");
  require_true(tree.node_count() == 7, "tree node count follows level products");
  require_true(tree.expected_accepted_tokens() <= static_cast<double>(tree.depth()),
               "tree expectation is bounded by depth");
  return 0;
}

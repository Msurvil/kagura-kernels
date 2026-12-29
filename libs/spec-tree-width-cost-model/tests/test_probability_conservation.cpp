#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

#include <vector>

int main() {
  using report_engine::Node;
  using report_engine::Topology;
  require_near(Topology::tree({2, 2, 2}, {0.7, 0.7, 0.7, 0.7}).path_probability_sum(), 1.0,
               1.0e-12, "balanced tree conserves path probability");

  const std::vector<Node> uneven{
      {report_engine::kNoParent, 1.0, 0.9},
      {0, 0.25, 0.8},
      {0, 0.75, 0.7},
      {1, 0.4, 0.6},
      {1, 0.6, 0.5},
      {2, 1.0, 0.4},
  };
  const Topology custom = Topology::from_nodes(uneven);
  require_near(custom.path_probability_sum(), 1.0, 1.0e-12,
               "uneven tree conserves path probability");
  require_true(custom.expected_accepted_tokens() >= 0.0 &&
                   custom.expected_accepted_tokens() <= static_cast<double>(custom.depth()),
               "custom expectation obeys monotonicity bounds");
  return 0;
}

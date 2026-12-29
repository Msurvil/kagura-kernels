#include "check.hpp"

#include <draft_tree/presets.hpp>

#include <limits>

int main() {
    using namespace draft_tree;
    using presets::Proposal;
    Tree tree;
    const Proposal pool[]{
        {-1, 40, 1}, {0, 41, 0.05}, {0, 42, 0.60}, {0, 43, 0.35},
        {2, 44, 0.2}, {1, 45, 0.9}, {2, 46, 0.7}, {3, 47, 0.8}, {6, 48, 0.5}
    };
    CHECK(presets::eagle(tree, pool, 6, 9) == Error::none);
    CHECK(test::matches(tree.tokens(), {40, 42, 43, 46, 47, 48}));
    CHECK(test::matches(tree.parents(), {-1, 0, 0, 1, 2, 3}));
    CHECK(test::matches(tree.position_ids(), {9, 10, 10, 11, 11, 12}));
    CHECK(test::matches(tree.parent_chain(5), {0, 1, 3, 5}));
    CHECK(presets::eagle(tree, pool, 1, std::numeric_limits<Position>::max()) == Error::none);
    CHECK(test::matches(tree.tokens(), {40}));
    CHECK(presets::eagle(tree, pool, 0) == Error::invalid_size);
    CHECK(presets::eagle(tree, pool, 10) == Error::invalid_size);
    CHECK(presets::eagle(tree, {}, 1) == Error::invalid_size);

    const Proposal ties[]{
        {-1, 0, 1}, {0, 1, 0.5}, {0, 2, 0.5}, {1, 3, 1}, {2, 4, 0}, {4, 5, 1}
    };
    CHECK(presets::eagle(tree, ties, 3) == Error::none);
    CHECK(test::matches(tree.tokens(), {0, 1, 2}));
    CHECK(presets::eagle(tree, ties, 5) == Error::none);
    CHECK(test::matches(tree.tokens(), {0, 1, 2, 3, 4}));
    CHECK(presets::eagle(tree, ties, 6) == Error::none);
    CHECK(test::matches(tree.parent_chain(5), {0, 2, 4, 5}));

    // Both products at depth two round to zero in double precision.
    const Proposal rare[]{
        {-1, 0, 1}, {0, 1, 1e-200}, {1, 2, 1e-250}, {1, 3, 1e-210}
    };
    CHECK(presets::eagle(tree, rare, 3) == Error::none);
    CHECK(test::matches(tree.tokens(), {0, 1, 3}));

    Proposal invalid[]{{-1, 0, 1}, {0, 1, 0}};
    for (double p : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
        invalid[1].probability = p;
        CHECK(presets::eagle(tree, invalid, 1) == Error::invalid_probability);
    }
    invalid[1] = {1, 1, 0.1};
    CHECK(presets::eagle(tree, invalid, 1) == Error::not_topological);
    invalid[0].probability = 0.5;
    CHECK(presets::eagle(tree, invalid, 1) == Error::invalid_probability);
    CHECK(test::matches(tree.tokens(), {0, 1, 3}));
}

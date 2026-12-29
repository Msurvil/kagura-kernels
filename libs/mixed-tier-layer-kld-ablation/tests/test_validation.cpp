#include "test_common.hpp"

using namespace mixed_tier_layer_kld;

int main() {
    const auto valid = validate_table(make_small_table());
    require(valid.ok, "small table should validate");
    auto invalid = make_small_table();
    auto records = invalid.layers();
    records[1].layer_index = 9;
    const auto result = validate_table(AblationTable{records});
    require(!result.ok, "non-contiguous layers should fail validation");
    return 0;
}

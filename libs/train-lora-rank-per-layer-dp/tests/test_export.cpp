#include "check.hpp"
#include "rank_dp/export.hpp"

#include <stdexcept>

using namespace rank_dp;

int main() {
    Allocator solver({{"a,\"b\"\\\n", 1, 2, {5, 1.25, 1, 0, 0, 0}},
                      {"layer.1.v", 1, 3, {3, 2, 1, 0, 0, 0}}});
    Allocation out;
    solver.exact({Unit::parameters, 12}, out);
    const auto json = to_json(solver.modules(), out.ranks);
    const auto csv = to_csv(solver.modules(), out.ranks);
    const std::string expected_json =
        R"([{"module":"a,\"b\"\\\u000a","rank":4,"parameters":12,"bytes":24,"error":1.25},)"
        R"({"module":"layer.1.v","rank":0,"parameters":0,"bytes":0,"error":3}])";
    const std::string expected_csv = "module,rank,parameters,bytes,error\r\n"
        "\"a,\"\"b\"\"\\\n\",4,12,24,1.25\r\n\"layer.1.v\",0,0,0,3\r\n";
    CHECK(json == expected_json);
    CHECK(csv == expected_csv);
    CHECK(to_json({}, {}) == "[]");
    CHECK(to_csv({}, {}) == "module,rank,parameters,bytes,error\r\n");
    CHECK(test::throws<std::invalid_argument>([&] { (void)to_json(solver.modules(), {}); }));
    out.ranks[0] = 12;
    CHECK(test::throws<std::invalid_argument>([&] { (void)to_csv(solver.modules(), out.ranks); }));
}

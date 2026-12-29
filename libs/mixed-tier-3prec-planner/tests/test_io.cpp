#include "moe/io.hpp"
#include "support.hpp"

#include <algorithm>

int main() {
    const auto p = fixture();
    const auto plan = example_plan();
    const std::string json = "{\"layers\":[[\"HF\",\"MH\"],[\"LH\",\"LH\",\"LH\"]]}";
    const std::string csv = "layer,expert,precision,tier\n0,0,P_high,FastTier\n0,1,P_mid,HostTier\n"
                            "1,0,P_low,HostTier\n1,1,P_low,HostTier\n1,2,P_low,HostTier\n";
    CHECK(to_json(p, plan) == json);
    CHECK(to_csv(p, plan) == csv);
    CHECK(from_json(p, " \n" + json + "\t") == plan);
    CHECK(from_csv(p, csv) == plan);
    std::string windows;
    for (char c : csv) {
        if (c == '\n') {
            windows += '\r';
        }
        windows += c;
    }
    CHECK(from_csv(p, windows) == plan);
    for (auto solution : {solve_exact(p), solve_greedy(p, 3), solve_uniform(p)}) {
        CHECK(from_csv(p, to_csv(p, solution)) == solution);
        CHECK(from_json(p, to_json(p, solution)) == solution);
    }
    auto changed = plan;
    std::swap(changed.assignments[0], changed.assignments[4]);
    const std::vector<Change> expected{{0, 0, {P_high, FastTier}, {P_low, HostTier}},
                                       {1, 2, {P_low, HostTier}, {P_high, FastTier}}};
    CHECK(diff(p, changed, changed).empty());
    CHECK(diff(p, plan, changed) == expected);
    for (std::size_t n = 0; n < json.size(); ++n) {
        throws<std::invalid_argument>([&] { from_json(p, json.substr(0, n)); });
    }
    for (std::size_t n = 0; n < csv.size(); ++n) {
        throws<std::invalid_argument>([&] { from_csv(p, csv.substr(0, n)); });
    }
    throws<std::invalid_argument>([&] { from_json(p, json + "[]"); });
    throws<std::invalid_argument>([&] { from_json(p, std::string(json).replace(13, 2, "XX")); });
    throws<std::invalid_argument>([&] { from_csv(p, csv + csv); });
    throws<std::invalid_argument>([&] { from_csv(p, std::string(csv).replace(csv.find("0,0"), 3, "0,1")); });
    auto tight = p;
    --tight.fast_budget;
    throws<std::domain_error>([&] { from_csv(tight, csv); });
    throws<std::domain_error>([&] { from_json(tight, json); });
    throws<std::domain_error>([&] { to_csv(tight, plan); });
}

#include "check.hpp"
#include "spec_sim/report.hpp"

#include <sstream>
#include <string>

int main() {
    const spec_sim::VerifyLatency verify[]{{100}, {100}};
    const spec_sim::DraftLatency draft[]{{100}, {25}, {25}, {0}, {0}};
    const spec_sim::Hardware hw{{100, 0, 0, 10, 10, 7}, verify, draft};
    const spec_sim::Tree grid[]{{1}};
    const spec_sim::Regime regimes[]{{"A,\"B\"", {1}}, {"C|D", {0}}};
    std::ostringstream csv;
    spec_sim::write_pareto(csv, spec_sim::Format::csv, hw, grid, regimes);
    CHECK(csv.str() ==
        "regime,draft_gpu_slots,target_slots,K,M,positions,fanouts,tok_s,speedup,pareto\n"
        "\"A,\"\"B\"\"\",0,10,0,1,1,AR,10000.000000,1.000000,yes\n"
        "\"A,\"\"B\"\"\",1,9,1,1,2,1,16000.000000,1.600000,yes\n"
        "\"A,\"\"B\"\"\",2,8,1,1,2,1,16000.000000,1.600000,no\n"
        "\"A,\"\"B\"\"\",3,7,1,1,2,1,20000.000000,2.000000,yes\n"
        "\"C|D\",0,10,0,1,1,AR,10000.000000,1.000000,yes\n"
        "\"C|D\",1,9,1,1,2,1,8000.000000,0.800000,no\n"
        "\"C|D\",2,8,1,1,2,1,8000.000000,0.800000,no\n"
        "\"C|D\",3,7,1,1,2,1,10000.000000,1.000000,no\n");

    std::ostringstream markdown;
    spec_sim::write_pareto(markdown, spec_sim::Format::markdown, hw, grid, regimes, true);
    CHECK(markdown.str().find("| C\\|D | 0 | 10 | 0 | 1 | 1 | AR | 10000.00 | 1.00 | yes |") != std::string::npos);
    CHECK(markdown.str().find("20000.00 | 2.00 | yes |") != std::string::npos);
    CHECK(markdown.str().find("| no |") == std::string::npos);
    CHECK(markdown.str().find("| 2 | 8 |") == std::string::npos);
}

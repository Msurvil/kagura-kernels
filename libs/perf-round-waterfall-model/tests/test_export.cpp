#include "check.hpp"
#include "waterfall/export.hpp"

#include <limits>
#include <locale>

using namespace waterfall;
using namespace test;

namespace {
struct Comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
} // namespace

int main() {
    const Row rows[]{
        {"Baseline", {3.0, 1000.0 / 3.0, 1.5, 50.0, Lane::CpuMoE}},
        {"IO, \"A\"|B\r\n<&>", {2.5, 400.0, 1.0, 40.0, Lane::PcieH2D}, 0.5, 200.0 / 3.0, -10.0}
    };
    const auto previous = std::locale::global(std::locale(std::locale::classic(), new Comma));
    const auto csv = to_csv(rows);
    const auto markdown = to_markdown(rows);
    std::locale::global(previous);
    check(csv == "wave,ms_per_round,saved_ms,tok_s,gained_tok_s,sol_percent,delta_sol_points,bottleneck\n"
                 "Baseline,3.000,0.000,333.333,0.000,50.000,0.000,CpuMoE\n"
                 "\"IO, \"\"A\"\"|B\r\n<&>\",2.500,0.500,400.000,66.667,40.000,-10.000,PcieH2D\n");
    check(markdown ==
          "| Wave | ms/round | Saved ms | tok/s | Gain tok/s | % SOL | SOL change (pp) | Bottleneck |\n"
          "|:---|---:|---:|---:|---:|---:|---:|:---|\n"
          "| Baseline | 3.000 | 0.000 | 333.333 | 0.000 | 50.000 | 0.000 | CpuMoE |\n"
          "| IO, \"A\"\\|B<br>&lt;&amp;&gt; | 2.500 | 0.500 | 400.000 | 66.667 | 40.000 | -10.000 | PcieH2D |\n");
    check(csv == to_csv(rows) && markdown == to_markdown(rows));
    check(csv.starts_with(to_csv({})) && markdown.starts_with(to_markdown({})));

    Row one = rows[0];
    one.delta_sol_points = -1e-6;
    check(to_csv({&one, 1}).find("-0.000") == std::string::npos);
    one.metrics.tok_s = std::numeric_limits<double>::infinity();
    throws([&] { to_markdown({&one, 1}); });
}

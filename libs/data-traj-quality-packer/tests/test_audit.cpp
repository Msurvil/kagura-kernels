#include "support.hpp"

#include <cmath>
#include <string>

namespace tp = traj_packer;

int main() {
    checks::Recorder sink;
    tp::Pipeline pipeline({{}, 4}, sink);
    for (int i = 0; i < 3; ++i) pipeline.push(checks::Record(1024).view());
    checks::Record bad(32);
    bad.outcomes.clear();
    bad.blocks.clear();
    pipeline.push(bad.view());
    bad.outcomes = {tp::Outcome::failed};
    pipeline.push(bad.view());
    const auto audit = pipeline.finish();
    CHECK(std::abs(audit.padding_savings_pct() - 800.0 / 9.0) < 1e-12);
    const std::string json = R"({
  "context": 4096,
  "input_count": 5,
  "accepted_count": 3,
  "rejected_count": 2,
  "accept_rate_pct": 60.00,
  "accepted_tokens": 3072,
  "bin_count": 1,
  "utilization_pct": 75.00,
  "padding_savings_pct": 88.89,
  "reject_histogram": {
    "bad_turns": 0,
    "missing_code": 2,
    "bad_code": 0,
    "no_tests": 1,
    "bad_outcome": 0,
    "low_pass_rate": 1,
    "repetition": 0,
    "too_short": 0,
    "too_long": 0
  }
}
)";
    const std::string markdown = R"(# Curation audit

| Metric | Value |
|---|---:|
| Context | 4096 |
| Input | 5 |
| Accepted | 3 |
| Rejected | 2 |
| Accept rate | 60.00% |
| Accepted tokens | 3072 |
| Bins | 1 |
| Utilization | 75.00% |
| Padding saved | 88.89% |

| Rejection reason | Records |
|---|---:|
| `bad_turns` | 0 |
| `missing_code` | 2 |
| `bad_code` | 0 |
| `no_tests` | 1 |
| `bad_outcome` | 0 |
| `low_pass_rate` | 1 |
| `repetition` | 0 |
| `too_short` | 0 |
| `too_long` | 0 |
)";
    CHECK(audit.json() == json);
    CHECK(audit.markdown() == markdown);

    checks::Recorder none;
    tp::Pipeline empty({{}, 1}, none);
    const auto zero = empty.finish();
    CHECK(zero.input_count == 0 && zero.bin_count == 0);
    CHECK(zero.accept_rate_pct() == 0 && zero.padding_savings_pct() == 0);
    CHECK(zero.utilization_pct() == 0 && zero.json().find("0.00") != std::string::npos);
    tp::Pipeline rejected({{}, 1}, none);
    rejected.push(bad.view());
    const auto all_bad = rejected.finish();
    CHECK(all_bad.accept_rate_pct() == 0 && all_bad.bin_count == 0 && none.bins.empty());
    tp::Pipeline full({{}, 1}, none);
    full.push(checks::Record(4096).view());
    const auto no_padding = full.finish();
    CHECK(no_padding.padding_savings_pct() == 0 && no_padding.utilization_pct() == 100);
    return 0;
}

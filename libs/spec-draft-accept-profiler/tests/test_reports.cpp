#include "spec_draft/report.hpp"
#include "check.hpp"

#include <locale>

using namespace spec_draft;

namespace {

struct Comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

} // namespace

int main() {
    RoundProfiler p({100, 1, 0.25});
    const auto empty = to_json(p);
    CHECK(empty.find("\"phases\":[]") != std::string::npos);
    CHECK(empty.find("\"positions\":[]") != std::string::npos);

    CHECK(p.ingest({1, 0, 10, 40, 5, 5, "a,\"b\\c"}) == Status::ok);
    CHECK(p.ingest({1, 1, 10, 30}) == Status::ok);
    const auto json = to_json(p);
    const auto csv = to_csv(p);

    CHECK(json.starts_with("{\"config\":{\"baseline_us\":100,\"window_rounds\":1,\"drift_threshold\":0.25}"));
    CHECK(json.find("\"phase_tag\":\"a,\\\"b\\\\c\"") != std::string::npos);
    CHECK(json.find("\"tokens_per_second\":30000,\"speedup\":3") != std::string::npos);
    CHECK(json.find("\"direction\":\"rise\"") != std::string::npos);
    CHECK(json.ends_with("\"positions\":[{\"position\":1,\"offered\":2,\"reached\":2,\"accepted\":1,"
                         "\"alpha\":0.5,\"survival\":0.5,\"geometric_survival\":0.5}]}\n"));

    CHECK(csv.starts_with("section,bucket,metric,value\nconfig,,baseline_us,100\n"));
    CHECK(csv.find("phases,\"a,\"\"b\\c\",rollback_us,5\n") != std::string::npos);
    CHECK(csv.find("totals,,verify_share,0.7\n") != std::string::npos);
    CHECK(csv.find("by_accepted,0,rounds,1\n") != std::string::npos);
    CHECK(csv.find("by_depth,1,committed,3\n") != std::string::npos);
    CHECK(csv.ends_with("positions,1,geometric_survival,0.5\n"));

    auto old = std::locale::global(std::locale(std::locale::classic(), new Comma));
    CHECK(to_json(p) == json && to_csv(p) == csv);
    std::locale::global(old);
}

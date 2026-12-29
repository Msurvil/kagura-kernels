#include "check.hpp"
#include "rdtscp_prof/profiler.hpp"

#include <locale>
#include <sstream>
#include <string>

namespace {
struct DecimalComma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
} // namespace

int main() {
    rdtscp_prof::CycleProfiler<3> p;
    std::ostringstream empty;
    p.write_json(empty);
    CHECK(empty.str() == "[]\n");
    const auto root = p.add_bucket("work");
    const auto child = p.add_bucket("a,\"b\\c", root);
    const auto leaf = p.add_bucket("read", child);
    CHECK(p.record_ticks(root, 3000));
    CHECK(p.record_ticks(child, 1000));
    CHECK(p.row(leaf).count == 0);

    std::ostringstream json, csv, ascii;
    json.imbue(std::locale(std::locale::classic(), new DecimalComma));
    json << std::hex;
    p.write_json(json);
    p.write_csv(csv);
    p.write_ascii(ascii);

    const auto json_text = json.str();
    CHECK(json_text.starts_with("[\n  {\"bucket_name\":\"work\",\"count\":1,\"total_ms\":"));
    CHECK(json_text.find("\"pct_of_parent\":33.333,") != std::string::npos);
    const std::string last =
        "{\"bucket_name\":\"work/a,\\\"b\\\\c/read\",\"count\":0,\"total_ms\":0,"
        "\"pct_of_parent\":0,\"mean_us\":0,\"p50_us\":0,\"p95_us\":0,\"p99_us\":0,\"max_us\":0}\n]\n";
    CHECK(json_text.ends_with(last));

    const std::string header =
        "bucket_name,count,total_ms,pct_of_parent,mean_us,p50_us,p95_us,p99_us,max_us\n";
    CHECK(csv.str().starts_with(header));
    CHECK(csv.str().ends_with("\"work/a,\"\"b\\c/read\",0,0,0,0,0,0,0,0\n"));

    std::istringstream table(ascii.str());
    std::string line;
    CHECK(std::getline(table, line) && line.starts_with("bucket_name"));
    const auto width = line.size();
    for (int i = 0; i < 3; ++i) {
        CHECK(std::getline(table, line) && line.size() == width);
    }
    CHECK(line.starts_with("work/a,\"b\\c/read"));
}

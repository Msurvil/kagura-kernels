#include "check.hpp"
#include "route_drift/report.hpp"

#include <algorithm>
#include <array>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

using namespace route_drift;
using namespace test;

namespace {

struct DecimalComma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    if (line.ends_with(',')) {
        fields.emplace_back();
    }
    return fields;
}

} // namespace

int main() {
    const std::array base{route({1, 2}, {2, 1}, 0.0), route({1, 2}, {2, 1}, 1.0)};
    const std::array changed{route({1, 3}, {2, 1}), base[1]};
    DriftTracker tracker(2);
    std::ostringstream empty;
    write_csv(empty, tracker.layers());
    check(empty.str().starts_with("layer,tokens,jaccard,recall_at_k,top1,weighted_jaccard,rbo,"));
    check(std::ranges::count(empty.str(), '\n') == 1);
    tracker.push_layer(base, base);
    tracker.push_layer(base, changed);
    tracker.push_layer(base, changed);

    std::ostringstream csv;
    csv.imbue(std::locale(std::locale::classic(), new DecimalComma));
    csv << std::setprecision(2) << std::fixed;
    write_csv(csv, tracker.layers());
    check(csv.precision() == 2 && std::use_facet<std::numpunct<char>>(csv.getloc()).decimal_point() == ',');
    std::istringstream rows(csv.str());
    std::string row;
    std::getline(rows, row);
    check(row + "\n" == empty.str());
    const auto names = split(row);
    check(names.size() == 21 && names[11] == "margin_flip_r" && names.back() == "cascade_gap");
    for (const auto& layer : tracker.layers()) {
        check(static_cast<bool>(std::getline(rows, row)));
        const auto fields = split(row);
        check(fields.size() == names.size());
        check(fields[0] == std::to_string(layer.layer) && fields[1] == "2");
        near(std::stod(fields[2]), layer.mean.jaccard, 0.0);
        check(fields[9] == "0.5" && fields[16].empty());
        check(fields[15] == (layer.layer == 1 ? "1" : "0"));
        if (layer.layer == 0) {
            check(fields[11].empty() && fields.back().empty());
        } else {
            near(std::stod(fields[11]), -1.0);
        }
        if (layer.layer == 2) {
            check(fields.back() == "1");
        }
    }
    check(!std::getline(rows, row));

    std::ostringstream markdown;
    write_markdown(markdown, tracker.layers());
    const auto table = markdown.str();
    check(table.starts_with("| layer | tokens | jaccard |"));
    check(table.find("| 1 | 2 | 0.666667 | 0.750000 |") != std::string::npos);
    check(table.find("| n/a |") != std::string::npos);
    check(std::ranges::count(table, '\n') == 5);
    check(std::ranges::count(table, '|') == 5 * 22);
}

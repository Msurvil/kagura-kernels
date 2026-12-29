#include "check.hpp"
#include "draft_overlap/report.hpp"

#include <algorithm>
#include <sstream>
#include <string>

int main() {
    using draft_overlap::TableFormat;
    std::ostringstream csv;
    csv.precision(2);
    draft_overlap::write_tradeoffs(csv, TableFormat::csv);
    test::require(csv.precision() == 2);
    const std::string data = csv.str();
    test::require(std::count(data.begin(), data.end(), '\n') == 78);
    test::require(data.starts_with("k_active,h,threads,wddm_launch_us,wddm_sync_us,"));
    test::require(data.find("\n2,0,8,0,0,0,9.5,9.5,9.5,9.5,1,1\n") != std::string::npos);
    test::require(data.ends_with("8,1,8,0,0,19,0,19,19,0,0,1\n"));

    std::ostringstream md;
    draft_overlap::write_tradeoffs(md, TableFormat::markdown);
    const std::string table = md.str();
    test::require(std::count(table.begin(), table.end(), '\n') == 79);
    test::require(table.starts_with("| k_active | h | threads |"));
    test::require(table.find("\n| ---: | ---: |") != std::string::npos);
    test::require(table.ends_with("| 8 | 1 | 8 | 0 | 0 | 19 | 0 | 19 | 19 | 0 | 0 | 1 |\n"));

    std::ostringstream full;
    draft_overlap::write_tradeoffs(full, TableFormat::csv, draft_overlap::Sweep::full);
    const std::string grid = full.str();
    test::require(std::count(grid.begin(), grid.end(), '\n') == 14'141);
    test::require(grid.find("\n5,0.47,4,8,0,") != std::string::npos);
    test::require(grid.ends_with("8,1,16,8,4,31,0,31,31,0,0,1\n"));
    csv.setstate(std::ios::badbit);
    test::throws<std::ios_base::failure>([&] { draft_overlap::write_tradeoffs(csv, TableFormat::csv); });
}

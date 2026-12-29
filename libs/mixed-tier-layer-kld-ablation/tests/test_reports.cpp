#include "test_common.hpp"

#include <filesystem>
#include <fstream>

using namespace mixed_tier_layer_kld;

int main() {
    auto table = make_small_table();
    auto records = table.layers();
    records[0].options[0].name = "High, \"reference\"";
    table = AblationTable{std::move(records)};
    const auto csv = csv_report(table);
    const auto json = json_report(table);
    require(csv.rfind("layer,precision,precision_index", 0) == 0, "CSV header is deterministic");
    require(csv.find("\"High, \"\"reference\"\"\"") != std::string::npos,
            "CSV option names should be escaped");
    require(json.rfind("{\"layers\":[", 0) == 0, "JSON root is deterministic");
    require(json.find("High, \\\"reference\\\"") != std::string::npos,
            "JSON option names should be escaped");
    const std::filesystem::path path = "report_test.csv";
    write_csv_report(table, path);
    std::ifstream input(path);
    require(input.good(), "CSV report should be written");
    input.close();
    std::filesystem::remove(path);
    return 0;
}
